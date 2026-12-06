"""Blend several per-query normalized reranker signals on dev and write a submission.

Each ``--signal`` is ``name=path.npz``; the archive must contain a ``scores``
array aligned with the rows returned by :func:`dataset.load_dataset`.  Signals
are z-normalized inside each query, so only their relative weights matter.

Example::

    python3 -m experiments.blend_multi \
        --signal ce=artifacts/mmarco_scores.npz \
        --signal bge=artifacts/bge_scores.npz \
        --step 0.05
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from vkmarco.dataset import load_dataset, make_split, ndcg_per_query
from solution import attach_reranker, feature_sets, fit, feature_table, linguistic_table


def zscore(scores, qids):
    frame = pd.DataFrame({"qid": qids, "score": scores})
    grouped = frame.groupby("qid", sort=False)["score"]
    return ((scores - grouped.transform("mean"))
            / grouped.transform("std").clip(lower=1e-8)).to_numpy()


def load_signal(path):
    with np.load(path) as stored:
        return stored["scores"].astype(np.float64)


def compositions(total, parts):
    """Yield integer tuples of length ``parts`` summing to ``total``."""
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in compositions(total - first, parts - 1):
            yield (first,) + rest


def fold_ids(qids, n_folds, seed):
    """Stable query-level folds independent of row order."""
    unique = np.array(sorted(set(qids)))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique))
    assignment = {qid: int(pos % n_folds) for pos, qid in enumerate(unique[order])}
    return np.array([assignment[q] for q in qids])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("ir-project-data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--signal", action="append", required=True,
                        help="name=path.npz, repeatable; LTR is always the base")
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument("--leaves", type=int, default=31)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--ltr-reranker", type=Path,
                        help="Attach these scores as rr_* features of the base LTR")
    parser.add_argument("--train-all", action="store_true",
                        help="Train LTR on all labeled rows for the submission")
    parser.add_argument("--report-holdout", action="store_true",
                        help="Also report holdout nDCG for the dev-selected weights (use once)")
    parser.add_argument("--cross-fit", action="store_true",
                        help="Estimate blend honestly by picking weights on 4/5 dev folds")
    parser.add_argument("--output-weights", type=Path,
                        default=Path("artifacts/blend_multi.json"))
    parser.add_argument("--submission", type=Path, default=Path("submission_blend.csv"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.step <= 0 or args.step > 0.5:
        raise ValueError("--step must be in (0, 0.5]")
    resolution = int(round(1.0 / args.step))

    queries, pairs = load_dataset(args.data_dir)
    split = make_split(queries, pairs, seed=args.seed)
    parts = pairs["qid"].map(split)
    dev_index = np.flatnonzero(parts.eq("dev").to_numpy())
    test = pairs["label"].lt(0).to_numpy()
    qids = pairs["qid"].to_numpy()
    dev_pairs = pairs.iloc[dev_index]
    dev_folds = fold_ids(dev_pairs["qid"].to_numpy(), args.folds, args.seed)

    logging.info("Loading lexical features and training LTR")
    raw = feature_table(args.data_dir, queries, pairs, args.artifacts)
    raw = pd.concat([raw, linguistic_table(args.data_dir, queries, pairs, args.artifacts)], axis=1)
    if args.ltr_reranker is not None:
        raw = attach_reranker(raw, pairs, args.ltr_reranker)
        logging.info("Attached reranker scores as LTR features: %s", args.ltr_reranker)
    variants = feature_sets(raw, pairs, queries)
    train_mask = ~test if args.train_all else parts.eq("train").to_numpy()
    model = fit(variants["ltr"], pairs, train_mask, args.rounds, args.leaves)
    ltr = model.predict(variants["ltr"], num_threads=6).astype(np.float64)
    logging.info("LTR trained on %d rows", int(train_mask.sum()))

    names = ["ltr"]
    paths = {"ltr": None}
    zmat = [zscore(ltr, qids)]
    for spec in args.signal:
        name, raw_path = spec.split("=", 1)
        scores = load_signal(raw_path)
        if scores.shape != (len(pairs),):
            raise ValueError(f"{name}: expected {len(pairs)} scores, got {scores.shape}")
        if not np.isfinite(scores[dev_index]).all():
            raise ValueError(f"{name}: non-finite dev scores")
        names.append(name)
        paths[name] = raw_path
        zmat.append(zscore(scores, qids))
    zmat = np.stack(zmat, axis=1)
    logging.info("Signals: %s", ", ".join(names))

    for i, name in enumerate(names):
        value = ndcg_per_query(dev_pairs, zmat[dev_index, i]).mean()
        logging.info("%-8s dev nDCG@10 %.6f", name, value)

    dev_z = zmat[dev_index]
    best = None
    for weights in compositions(resolution, len(names)):
        weights = np.asarray(weights, dtype=np.float64) / resolution
        value = float(ndcg_per_query(dev_pairs, dev_z @ weights).mean())
        if best is None or value > best[0]:
            per_fold = []
            for fold in range(args.folds):
                mask = dev_folds == fold
                per_fold.append(float(ndcg_per_query(
                    dev_pairs.loc[mask], (dev_z[mask] @ weights)).mean()))
            best = (value, tuple(float(w) for w in weights),
                    float(np.std(per_fold)), per_fold)
            logging.info("best %.6f weights %s", value, np.round(weights, 3))
    value, weights, fold_std, per_fold = best
    result = {"signals": names, "weights": dict(zip(names, weights)),
              "signal_paths": paths, "variant": "ltr", "linguistic": True,
              "ltr_reranker": str(args.ltr_reranker) if args.ltr_reranker else None,
              "dev_ndcg": value, "fold_std": fold_std, "per_fold": per_fold,
              "step": args.step, "leaves": args.leaves, "rounds": args.rounds,
              "train_all": args.train_all}
    if args.cross_fit:
        fold_scores = np.zeros(len(dev_index))
        fold_weights = []
        for fold in range(args.folds):
            fit_mask = dev_folds != fold
            held = ~fit_mask
            fold_best = None
            for candidate in compositions(resolution, len(names)):
                candidate = np.asarray(candidate, dtype=np.float64) / resolution
                score = float(ndcg_per_query(dev_pairs.loc[fit_mask],
                                             dev_z[fit_mask] @ candidate).mean())
                if fold_best is None or score > fold_best[0]:
                    fold_best = (score, candidate)
            fold_weights.append(fold_best[1])
            fold_scores[held] = dev_z[held] @ fold_best[1]
        cross_fit = float(ndcg_per_query(dev_pairs, fold_scores).mean())
        result["cross_fit_dev_ndcg"] = cross_fit
        result["fold_weights"] = [list(map(float, w)) for w in fold_weights]
        logging.info("Cross-fitted dev nDCG@10 %.6f", cross_fit)
    if args.report_holdout:
        holdout_index = np.flatnonzero(parts.eq("holdout").to_numpy())
        holdout_pairs = pairs.iloc[holdout_index]
        holdout_value = float(ndcg_per_query(
            holdout_pairs, zmat[holdout_index] @ np.asarray(weights)).mean())
        result["holdout_ndcg"] = holdout_value
        logging.info("Holdout nDCG@10 for dev-selected weights %.6f", holdout_value)
    args.output_weights.parent.mkdir(parents=True, exist_ok=True)
    args.output_weights.write_text(json.dumps(result, indent=2) + "\n")
    logging.info("Best blend dev nDCG@10 %.6f (fold std %.6f)", value, fold_std)
    logging.info("Weights: %s", result["weights"])

    if args.train_all:
        test_index = np.flatnonzero(test)
        test_score = zmat[test_index] @ np.asarray(weights)
        submission = pd.DataFrame({"ObjectId": pairs["oid"].to_numpy()[test_index],
                                   "Score": test_score})
        submission.sort_values("ObjectId").to_csv(args.submission, index=False)
        logging.info("Wrote %s with %d rows", args.submission, len(submission))


if __name__ == "__main__":
    main()
