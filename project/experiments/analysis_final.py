"""Per-query analysis and figures for the final blend.

Trains the lexical LTR on train, loads whatever reranker score caches exist,
rebuilds the chosen blend on dev and compares components by query type.
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vkmarco.dataset import load_dataset, make_split, ndcg_per_query
from solution import feature_sets, fit, feature_table, linguistic_table, per_query_z


LATIN = re.compile(r"[a-zA-Z]")


def load_scores(path):
    with np.load(path) as stored:
        return stored["scores"].astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("ir-project-data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--config", type=Path, default=Path("configs/final_blend_bge.json"))
    parser.add_argument("--methods", type=Path, default=Path("report/methods.csv"))
    args = parser.parse_args()

    queries, pairs = load_dataset(args.data_dir)
    split = make_split(queries, pairs)
    parts = pairs["qid"].map(split)
    dev = parts.eq("dev").to_numpy()
    dev_pairs = pairs.loc[dev]
    qids = pairs["qid"].to_numpy()

    raw = feature_table(args.data_dir, queries, pairs, args.artifacts)
    raw = pd.concat([raw, linguistic_table(args.data_dir, queries, pairs, args.artifacts)], axis=1)
    variants = feature_sets(raw, pairs, queries)
    model = fit(variants["ltr"], pairs, parts.eq("train").to_numpy(), 500, 31)
    ltr = model.predict(variants["ltr"], num_threads=6).astype(np.float64)

    config = json.loads(args.config.read_text()) if args.config.exists() else None
    paths = {"mmarco": args.artifacts / "mmarco_scores.npz",
             "bge": args.artifacts / "bge_scores.npz",
             "ce": args.artifacts / "ce_ft_scores.npz"}
    signals = {"ltr": ltr}
    for name, path in paths.items():
        if path.exists():
            scores = load_scores(path)
            if scores.shape == (len(pairs),) and np.isfinite(scores[dev]).all():
                signals[name] = scores

    per_query = {}
    for name, score in signals.items():
        per_query[name] = ndcg_per_query(dev_pairs, score[dev])
    # BM25F control
    per_query["bm25f"] = ndcg_per_query(dev_pairs, raw.loc[dev, "bm25f_title"].to_numpy())

    if config is not None:
        combined = np.zeros(len(pairs), dtype=np.float64)
        for name, weight in config["weights"].items():
            combined += float(weight) * per_query_z(signals[name], qids)
        per_query["blend"] = ndcg_per_query(dev_pairs, combined[dev])

    table = pd.DataFrame(per_query)
    table.index.name = "qid"
    table.to_csv(args.artifacts / "per_query_final.csv")
    summary = table.mean().rename("dev_ndcg").to_frame()
    summary.to_csv(args.artifacts / "per_query_final_summary.csv")
    print(summary.to_string())

    qid_index = table.index
    lengths = np.array([len(queries[q].split()) for q in qid_index])
    latin = np.array([bool(LATIN.search(queries[q])) for q in qid_index])
    groups = {
        "short (<5 слов)": lengths < 5,
        "long (>=5 слов)": lengths >= 5,
        "только кириллица": ~latin,
        "есть латиница": latin,
    }
    rows = []
    focus = [c for c in ("bm25f", "ltr", "mmarco", "bge", "ce", "blend") if c in table]
    for group, mask in groups.items():
        for column in focus:
            rows.append({"group": group, "method": column,
                         "queries": int(mask.sum()), "ndcg": table.loc[mask, column].mean()})
    breakdown = pd.DataFrame(rows)
    breakdown.to_csv(args.artifacts / "query_type_breakdown.csv", index=False)

    figures = Path("report") / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    if {"ltr", "bge"} <= set(table):
        delta = table["bge"] - table["ltr"]
        fig, axis = plt.subplots(figsize=(7, 4))
        axis.hist(delta, bins=45, color="#4f7cac", alpha=0.85)
        axis.axvline(0, color="black", linewidth=1)
        axis.axvline(delta.mean(), color="#b23a48", linewidth=1.5,
                     label=f"среднее {delta.mean():+.4f}")
        axis.set_xlabel("Δ nDCG@10 на запрос (bge − LTR)")
        axis.set_ylabel("Запросов")
        axis.set_title("Где нейросетевой реранкер выигрывает у лексики")
        axis.legend()
        axis.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(figures / "delta_bge_ltr.png", dpi=170)
        plt.close(fig)

    pivot = breakdown.pivot(index="group", columns="method", values="ndcg")
    fig, axis = plt.subplots(figsize=(9, 4.5))
    pivot.plot(kind="bar", ax=axis,
               color={"bm25f": "#9aa7b4", "ltr": "#6f8faf", "mmarco": "#4f7cac",
                      "bge": "#2f6491", "ce": "#1f4e79", "blend": "#b23a48"})
    axis.set_ylabel("dev nDCG@10")
    axis.set_title("Качество по типам запросов")
    axis.grid(axis="y", alpha=0.25)
    axis.tick_params(axis="x", rotation=0)
    axis.legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "query_types.png", dpi=170)
    plt.close(fig)

    if args.methods.exists():
        methods = pd.read_csv(args.methods, sep=";")
        costs = {"1": 8, "2": 1, "3": 14, "4": 60, "5": 75, "6": 14,
                 "7": 15, "8": 72, "9": 73, "10": 25, "11": 210, "12": 215}
        methods = methods.dropna(subset=["dev_ndcg"]).copy()
        methods["minutes"] = methods["stage"].astype(str).map(costs)
        methods = methods.dropna(subset=["minutes"])
        fig, axis = plt.subplots(figsize=(8, 4.5))
        axis.scatter(methods["minutes"], methods["dev_ndcg"], s=45, color="#1f4e79")
        for _, row in methods.iterrows():
            axis.annotate(f"{int(row.stage)}", (row["minutes"], row["dev_ndcg"]),
                          textcoords="offset points", xytext=(4, 3), fontsize=8)
        axis.set_xlabel("Оценка стоимости, минуты")
        axis.set_ylabel("dev nDCG@10")
        axis.set_title("Качество против стоимости")
        axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(figures / "efficiency.png", dpi=170)
        plt.close(fig)

    print(breakdown.to_string(index=False))


if __name__ == "__main__":
    main()
