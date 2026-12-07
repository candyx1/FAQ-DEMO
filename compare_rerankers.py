import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from evaluate import calibrate, route_result, routing, tally
from faq.config import DATA_DIR, RESULTS_DIR, TOP_K
from faq.search import Candidate, FAQEngine, clean, read_json


def collect(engine, rows):
    measured = []
    for row in rows:
        trace = engine.search(row["query"])
        cosine = {candidate.id: candidate.cosine for candidate in trace.candidates}
        measured.append({
            **row,
            "dense_order": trace.dense_order,
            "runs": {
                "tfidf": engine.lexical_candidates(row["query"]),
                "bge": tuple(Candidate(faq_id, cosine[faq_id], cosine[faq_id]) for faq_id in trace.dense_order),
                "bge_reranker": trace.candidates,
            },
        })
    return measured


def with_run(rows, method):
    return [{"id": row["id"], "kind": row["kind"], "expected": row["expected"],
             "candidates": row["runs"][method]} for row in rows]


def ranked_metrics(records):
    clear = [row for row in records if row["kind"] == "clear"]
    ambiguous = [row for row in records if row["kind"] == "ambiguous"]
    return {
        "clear_top1": tally([row["candidates"][0].id in row["expected"] for row in clear]),
        "clear_in_top5": tally([row["expected"][0] in {item.id for item in row["candidates"]} for row in clear]),
        "ambiguous_both_in_top2": tally([set(row["expected"]) == {item.id for item in row["candidates"][:2]}
                                        for row in ambiguous]),
        "ambiguous_both_in_top5": tally([set(row["expected"]) <= {item.id for item in row["candidates"]}
                                        for row in ambiguous]),
    }


def analyze(groups):
    summary = {}
    predictions = []
    for dataset, (dev, test) in groups.items():
        suite = {"dev_size": dict(Counter(row["kind"] for row in dev)),
                 "test_size": dict(Counter(row["kind"] for row in test)), "methods": {}}
        methods = dev[0]["runs"]
        for method in methods:
            dev_records = with_run(dev, method)
            test_records = with_run(test, method)
            thresholds = calibrate(dev_records, use_dense_confirmation=False)
            suite["methods"][method] = {"thresholds": asdict(thresholds), "ranking_test": ranked_metrics(test_records),
                                        "route_dev": routing(dev_records, thresholds), "route_test": routing(test_records, thresholds)}
            for split, rows, source in (("dev", dev_records, dev), ("test", test_records, test)):
                for original, row in zip(source, rows):
                    route, correct = route_result(row, thresholds)
                    predictions.append({**row, "dataset": dataset, "split": split, "method": method,
                                        "route": route, "route_correct": correct,
                                        "dense_candidate_ids": original["dense_order"],
                                        "candidates": [asdict(item) for item in row["candidates"]]})
        summary[dataset] = suite
    return summary, predictions


def read_local_queries(path, engine):
    if path is None:
        splits = [read_json(DATA_DIR / file) for file in ("dev.json", "test.json")]
        return "self_authored", [[{**row, "id": f"local-{split}-{i:02d}"} for i, row in enumerate(rows, 1)]
                                 for split, rows in zip(("dev", "test"), splits)]

    data = read_json(path)
    sizes = {"clear": 1, "ambiguous": 2, "out": 0}
    canonical = {clean(entry.question).rstrip("。?!") for entry in engine.catalog}
    seen_ids = set()
    seen_queries = set()
    splits = [data["dev"], data["test"]]
    for rows in splits:
        if {row["kind"] for row in rows} != set(sizes):
            raise ValueError("Each evaluation split must cover clear, ambiguous, and out-of-scope questions.")
        for row in rows:
            query = clean(row["query"]).rstrip("。?!")
            expected = set(row["expected"])
            if not query or query in seen_queries or query in canonical or row["id"] in seen_ids:
                raise ValueError(f"Empty, repeated, or verbatim FAQ query: {row['id']}")
            if len(row["expected"]) != len(expected) or len(expected) != sizes[row["kind"]] or expected - engine.by_id.keys():
                raise ValueError(f"Invalid FAQ targets: {row['id']}")
            seen_ids.add(row["id"])
            seen_queries.add(query)
    return path.stem, splits


def main():
    parser = argparse.ArgumentParser(description="Compare TF-IDF, BGE retrieval and reranking on labeled FAQ queries.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--faq", type=Path, default=DATA_DIR / "faq.json", help="FAQ catalog to search")
    parser.add_argument("--queries", type=Path, help="Labeled dev/test questions for the selected FAQ catalog")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "faq_comparison")
    args = parser.parse_args()
    if args.queries is None and args.faq.resolve() != DATA_DIR / "faq.json":
        parser.error("--queries is required when evaluating a custom FAQ catalog.")
    engine = FAQEngine(args.device, faq_path=args.faq)
    name, local_splits = read_local_queries(args.queries, engine)
    groups = {name: tuple(collect(engine, rows) for rows in local_splits)}
    summary, predictions = analyze(groups)
    experiment = {"faq_count": len(engine.catalog), "faq_sha256": sha256(args.faq.read_bytes()).hexdigest(),
                  "top_k": TOP_K, "device": engine.device,
                  "routing_selection": "per-method validation only, same score-and-gap grid and strict macro criterion",
                  "datasets": summary}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    for name, suite in summary.items():
        print(name, suite["test_size"])
        for method, result in suite["methods"].items():
            print(method, "top1", result["ranking_test"]["clear_top1"], "strict routes", result["route_test"]["per_kind"])
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
