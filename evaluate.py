import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
import torch

from faq.config import DATA_DIR, RESULTS_DIR
from faq.feedback import adjusted_scores, update_margin
from faq.search import FAQEngine, Thresholds, clean, read_json


KINDS = ("clear", "ambiguous", "out")
METHODS = ("tfidf", "bge", "reranker")


def load_examples(catalog_ids):
    dev = read_json(DATA_DIR / "dev.json")
    test = read_json(DATA_DIR / "test.json")
    feedback = read_json(DATA_DIR / "feedback.json")
    queries = [clean(row["query"]) for row in dev + test + feedback["stream"] + feedback["probe"]]
    if len(queries) != len(set(queries)):
        raise ValueError("Queries must be distinct across all splits after normalization.")
    for row in dev + test:
        count = {"clear": 1, "ambiguous": 2, "out": 0}[row["kind"]]
        if len(set(row["expected"])) != count or set(row["expected"]) - catalog_ids:
            raise ValueError(f"Invalid FAQ targets: {row}")
    for row in feedback["stream"] + feedback["probe"]:
        if len({row["chosen"], row["other"]}) != 2 or {row["chosen"], row["other"]} - catalog_ids:
            raise ValueError(f"Invalid preference pair: {row}")
    return dev, test, feedback


def infer(engine, examples):
    records = []
    for row in examples:
        start = perf_counter()
        lexical = engine.lexical(row["query"])
        lexical_ms = 1000 * (perf_counter() - start)
        trace = engine.search(row["query"])
        records.append({
            **row,
            "orders": {"tfidf": lexical, "bge": trace.dense_order,
                       "reranker": [candidate.id for candidate in trace.candidates]},
            "latency_ms": {"tfidf": lexical_ms, "bge": trace.dense_ms, "reranker": trace.total_ms},
            "candidates": trace.candidates,
        })
    return records


def tally(flags):
    hits = sum(flags)
    total = len(flags)
    return {"hits": hits, "total": total, "rate": hits / total if total else None}


def retrieval(records):
    clear = [row for row in records if row["kind"] == "clear"]
    ambiguous = [row for row in records if row["kind"] == "ambiguous"]
    return {
        method: {
            "top1": tally([row["orders"][method][0] in row["expected"] for row in clear]),
            "recall_at5": tally([row["expected"][0] in row["orders"][method][:5] for row in clear]),
            "ambiguous_top2_both": tally([set(row["orders"][method][:2]) == set(row["expected"])
                                          for row in ambiguous]),
            "latency_p50_ms": median(row["latency_ms"][method] for row in records),
            "latency_p95_ms": float(np.percentile([row["latency_ms"][method] for row in records], 95)),
        }
        for method in METHODS
    }


def route_result(row, thresholds):
    candidates = row["candidates"]
    route = thresholds.route(candidates)
    expected = set(row["expected"])
    success = route == row["kind"]
    if route == "clear":
        success = success and candidates[0].id in expected
    if route == "ambiguous":
        success = success and {item.id for item in candidates[:2]} == expected
    return route, success


def routing(records, thresholds):
    by_kind = defaultdict(list)
    for row in records:
        by_kind[row["kind"]].append(route_result(row, thresholds))

    per_kind = {}
    confusion = {}
    for kind in KINDS:
        decisions = by_kind[kind]
        per_kind[kind] = tally([passed for _, passed in decisions])
        confusion[kind] = dict(Counter(route for route, _ in decisions))

    macro_success = sum(entry["rate"] for entry in per_kind.values()) / len(KINDS)
    return {"per_kind": per_kind, "confusion": confusion, "macro_success": macro_success}


def calibrate(records, use_dense_confirmation, min_direct_success=0.0):
    reject_grid = (0, .01, .025, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9)
    gap_grid = (0, .01, .025, .05, .075, .1, .15, .2, .3, .4, .5)
    dense_grid = (.65, .675, .70, .725, .75, .775, .80, .825, .85) if use_dense_confirmation else (1.01,)
    choices = (Thresholds(reject, gap, dense) for reject in reject_grid for gap in gap_grid for dense in dense_grid)

    def score(thresholds):
        result = routing(records, thresholds)
        direct_success = result["per_kind"]["clear"]["rate"]
        return (
            direct_success >= min_direct_success,
            result["macro_success"],
            direct_success,
            -thresholds.clarify_within,
        )

    return max(choices, key=score)


def replay(engine, examples, thresholds):
    margins = {}
    turns = []
    for row in examples["stream"]:
        key = tuple(sorted((row["chosen"], row["other"])))
        candidates = engine.rerank(row["query"], key)
        before = margins.get(key, 0.0)
        after = update_margin(candidates, row["chosen"], before)
        margins[key] = after
        actual = engine.search(row["query"])
        turns.append({**row, "before": adjusted_scores(candidates, before),
                      "after": adjusted_scores(candidates, after),
                      "eligible_in_web": thresholds.route(actual.candidates) == "ambiguous"
                      and {item.id for item in actual.candidates[:2]} == set(key)})

    probe_results = []
    for row in examples["probe"]:
        key = tuple(sorted((row["chosen"], row["other"])))
        candidates = engine.rerank(row["query"], key)
        before = adjusted_scores(candidates, 0.0)
        after = adjusted_scores(candidates, margins.get(key, 0.0))
        probe_results.append({**row, "before": before, "after": after,
                              "fixed_top": max(before, key=before.get), "updated_top": max(after, key=after.get)})

    return {"events": turns, "probe": probe_results,
            "web_eligible": tally([turn["eligible_in_web"] for turn in turns]),
            "fixed_top1": tally([row["fixed_top"] == row["chosen"] for row in probe_results]),
            "updated_top1": tally([row["updated_top"] == row["chosen"] for row in probe_results])}


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval, routing, and feedback replay.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    engine = FAQEngine(args.device)
    dev, test, feedback = load_examples(set(engine.by_id))
    warmup = "订单已经付款，还能申请开电子票吗"
    for _ in range(3):
        engine.search(warmup)
        engine.lexical(warmup)
    print(f"Evaluating on {engine.device}: {len(dev)} dev, {len(test)} test, "
          f"{len(feedback['stream'])} feedback, {len(feedback['probe'])} feedback probes", flush=True)
    dev_records = infer(engine, dev)
    single_thresholds = calibrate(dev_records, use_dense_confirmation=False)
    joint_thresholds = calibrate(dev_records, use_dense_confirmation=True)
    thresholds = calibrate(dev_records, use_dense_confirmation=True, min_direct_success=.70)
    alternatives = {"reranker_only": single_thresholds, "joint_gate": joint_thresholds,
                    "demo_coverage_gate": thresholds}
    test_records = infer(engine, test)
    feedback_results = replay(engine, feedback, thresholds)
    results = {
        "environment": {"os": platform.platform(), "python": platform.python_version(), "device": engine.device,
                        "gpu": torch.cuda.get_device_name() if engine.device == "cuda" else None,
                        **{package: version(package) for package in ("torch", "transformers", "scikit-learn", "streamlit")}},
        "data": {"faq": len(engine.catalog), "dev": dict(Counter(row["kind"] for row in dev)),
                 "test": dict(Counter(row["kind"] for row in test))},
        "thresholds": asdict(thresholds),
        "routing_gate": "demo_coverage_gate",
        "routing_comparison": {name: {"thresholds": asdict(option), "dev": routing(dev_records, option),
                                      "test": routing(test_records, option)}
                               for name, option in alternatives.items()},
        "retrieval": retrieval(test_records),
        "routing_dev": routing(dev_records, thresholds),
        "routing_test": routing(test_records, thresholds),
        "online_feedback": feedback_results,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as output:
        for split, records in (("dev", dev_records), ("test", test_records)):
            for row in records:
                route, correct = route_result(row, thresholds)
                record = {**row, "split": split, "route": route, "route_correct": correct,
                          "candidates": [asdict(item) for item in row["candidates"]]}
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({key: results[key] for key in ("thresholds", "retrieval", "routing_test")}, indent=2))
    print(f"Saved results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
