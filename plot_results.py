import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from faq.config import RESULTS_DIR


def main():
    parser = argparse.ArgumentParser(description="Plot the saved evaluation metrics.")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    metrics = json.loads((args.output / "metrics.json").read_text(encoding="utf-8"))
    fig, (retrieval, routing, feedback) = plt.subplots(
        1, 3, figsize=(13.2, 3.9), width_ratios=(1.4, 1, .9), layout="constrained",
    )
    navy, teal = "#315C89", "#19967F"
    methods = ("tfidf", "bge", "reranker")
    positions = np.arange(len(methods))
    for offset, key, label, color in ((-.19, "top1", "Top-1", navy), (.19, "recall_at5", "Recall@5", teal)):
        values = [metrics["retrieval"][method][key] for method in methods]
        bars = retrieval.bar(positions + offset, [100 * value["rate"] for value in values],
                             width=.33, label=label, color=color)
        retrieval.bar_label(bars, [f"{value['hits']}/{value['total']}" for value in values], padding=3)
    retrieval.set(title="FAQ retrieval", ylabel="Hit rate (%)", ylim=(0, 128), yticks=range(0, 101, 20),
                  xticks=positions, xticklabels=("TF-IDF", "BGE", "BGE + rerank"))
    retrieval.legend(loc="upper center", ncols=2, frameon=False)

    kinds = ("clear", "ambiguous", "out")
    labels = ("Answer", "Clarify", "Decline")
    confusion = metrics["routing_test"]["confusion"]
    counts = np.array([[confusion[truth].get(predicted, 0) for predicted in kinds] for truth in kinds])
    routing.imshow(counts, cmap="Blues", vmin=0, vmax=max(counts.max(), 1))
    for (row, column), count in np.ndenumerate(counts):
        routing.text(column, row, str(count), ha="center", va="center",
                     color="white" if count > counts.max() * .55 else "#24394F")
    routing.set(title="Routing on test set", xlabel="System decision", ylabel="Expected action",
                xticks=range(3), xticklabels=labels, yticks=range(3), yticklabels=labels)

    replay = metrics["online_feedback"]
    values = [replay[key] for key in ("fixed_top1", "updated_top1")]
    bars = feedback.bar((0, 1), [100 * value["rate"] for value in values], width=.56, color=(navy, teal))
    feedback.bar_label(bars, [f"{value['hits']}/{value['total']}" for value in values], padding=3)
    feedback.set(title="Simulated feedback replay", ylabel="Preferred answer first (%)",
                 ylim=(0, 105), xticks=(0, 1), xticklabels=("Fixed", "Updated"))

    for axis in (retrieval, feedback):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#DCE5ED", linewidth=.7)
        axis.spines[["top", "right"]].set_visible(False)
    chart = args.output / "experiment.png"
    fig.savefig(chart, dpi=175, facecolor="white")
    print(chart)


if __name__ == "__main__":
    main()
