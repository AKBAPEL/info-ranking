"""Analyze rank and score blends of lexical LTR and cross-encoder signals."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from vkmarco.dataset import load_dataset, make_split, ndcg_per_query
from solution import feature_sets, fit, feature_table, linguistic_table


def rank_percentile(scores, qids):
    frame = pd.DataFrame({"qid": qids, "score": scores})
    return frame.groupby("qid", sort=False)["score"].rank(pct=True).to_numpy()


def zscore(scores, qids):
    frame = pd.DataFrame({"qid": qids, "score": scores})
    grouped = frame.groupby("qid", sort=False)["score"]
    return ((scores - grouped.transform("mean")) / grouped.transform("std").clip(lower=1e-8)).to_numpy()


def evaluate(name, scores, pairs, mask, queries):
    metric = ndcg_per_query(pairs.loc[mask], scores[mask])
    long_queries = metric.index.map(lambda qid: len(queries[qid].split()) >= 5)
    print(f"{name:28s} {metric.mean():.6f}  long {metric[long_queries].mean():.6f}")
    return metric.mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("ir-project-data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--ce-scores", type=Path, default=Path("artifacts/ce_scores.npz"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    queries, pairs = load_dataset(args.data_dir)
    split = make_split(queries, pairs)
    parts = pairs["qid"].map(split)
    masks = {name: parts.eq(name).to_numpy() for name in ("train", "dev", "holdout")}
    raw = feature_table(args.data_dir, queries, pairs, args.artifacts)
    raw = pd.concat([raw, linguistic_table(args.data_dir, queries, pairs, args.artifacts)], axis=1)
    variants = feature_sets(raw, pairs, queries)
    logging.info("Training lexical LTR")
    model = fit(variants["ltr"], pairs, masks["train"], 500, 31)
    ltr = model.predict(variants["ltr"], num_threads=6)
    with np.load(args.ce_scores) as stored:
        ce = stored["scores"]
    if ce.shape != (len(pairs),):
        raise ValueError("Cross-encoder scores are not aligned with pairs")
    qids = pairs["qid"].to_numpy()
    dev = masks["dev"]
    evaluate("ltr", ltr, pairs, dev, queries)
    evaluate("cross-encoder", ce, pairs, dev, queries)
    ltr_rank = rank_percentile(ltr, qids)
    ce_rank = rank_percentile(ce, qids)
    ltr_z = zscore(ltr, qids)
    ce_z = zscore(ce, qids)
    rows = []
    for weight in np.linspace(0, 1, 21):
        rank_score = weight * ce_rank + (1 - weight) * ltr_rank
        z_score = weight * ce_z + (1 - weight) * ltr_z
        rows.append({"weight_ce": float(weight),
                     "rank_blend": evaluate(f"rank {weight:.2f}", rank_score, pairs, dev, queries),
                     "z_blend": evaluate(f"z {weight:.2f}", z_score, pairs, dev, queries)})
    table = pd.DataFrame(rows)
    table.to_csv(args.artifacts / "blend_dev.csv", index=False)
    best = table.loc[table["rank_blend"].idxmax()]
    logging.info("Best rank blend: %s", best.to_dict())
    (args.artifacts / "blend_best.json").write_text(
        json.dumps({"weight_ce": float(best["weight_ce"]),
                    "rank_ndcg": float(best["rank_blend"]),
                    "z_ndcg": float(best["z_blend"])}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
