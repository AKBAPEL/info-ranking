"""Create report figures from cached dev metrics."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from solution import feature_table
from vkmarco.dataset import load_dataset, make_split, ndcg_per_query


def main():
    root = Path(".")
    figures = root / "report" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    queries, pairs = load_dataset(root / "ir-project-data")
    split = make_split(queries, pairs)
    parts = pairs["qid"].map(split)
    dev = parts.eq("dev").to_numpy()
    lexical = feature_table(root / "ir-project-data", queries, pairs, root / "artifacts")
    baseline = ndcg_per_query(pairs.loc[dev], lexical.loc[dev, "bm25f_title"])

    per_query = pd.read_csv(root / "artifacts" / "dev_per_query.csv", index_col=0)
    variants = {
        "BM25F": baseline,
        "LTR + stems/URL": per_query["ltr-31-500"],
        "Local-window LTR": per_query["local-31-500"],
    }
    names = list(variants)
    values = [variants[name].mean() for name in names]
    figure, axis = plt.subplots(figsize=(7, 4))
    bars = axis.bar(names, values, color=["#9aa7b4", "#4f7cac", "#1f4e79"])
    axis.set_ylim(0.56, 0.63)
    axis.set_ylabel("nDCG@10 on dev")
    axis.set_title("Dev comparison")
    axis.bar_label(bars, fmt="%.4f", padding=2)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(figures / "variants.png", dpi=160)
    plt.close(figure)

    delta = variants["LTR + stems/URL"] - baseline
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.hist(delta, bins=40, color="#4f7cac", alpha=0.85)
    axis.axvline(0, color="black", linewidth=1)
    axis.axvline(delta.mean(), color="#b23a48", linewidth=1.5,
                 label=f"mean {delta.mean():+.4f}")
    axis.set_xlabel("Per-query nDCG delta vs BM25F")
    axis.set_ylabel("Queries")
    axis.set_title("Where the model gains and loses")
    axis.legend()
    figure.tight_layout()
    figure.savefig(figures / "delta_hist.png", dpi=160)
    plt.close(figure)

    long = np.array([len(queries[qid].split()) >= 5 for qid in variants["BM25F"].index])
    short_values = [variants[name][~long].mean() for name in names]
    long_values = [variants[name][long].mean() for name in names]
    positions = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar(positions - 0.2, short_values, width=0.4, label="<5 words", color="#9aa7b4")
    axis.bar(positions + 0.2, long_values, width=0.4, label=">=5 words", color="#1f4e79")
    axis.set_xticks(positions, names)
    axis.set_ylabel("nDCG@10 on dev")
    axis.set_title("Short and long queries")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(figures / "query_length.png", dpi=160)
    plt.close(figure)

    blend_path = root / "artifacts" / "blend_dev.csv"
    if blend_path.exists():
        blend = pd.read_csv(blend_path)
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.plot(blend["weight_ce"], blend["z_blend"], marker="o", label="z blend")
        axis.plot(blend["weight_ce"], blend["rank_blend"], marker="s", label="rank blend")
        axis.set_xlabel("Weight of cross-encoder")
        axis.set_ylabel("dev nDCG@10")
        axis.set_title("Cross-encoder blending")
        axis.legend()
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(figures / "blend_curve.png", dpi=160)
        plt.close(figure)

    summary = pd.DataFrame({"variant": names, "dev_ndcg": values,
                            "short_ndcg": short_values, "long_ndcg": long_values})
    summary.to_csv(root / "artifacts" / "analysis_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
