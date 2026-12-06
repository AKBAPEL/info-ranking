"""Reproduce the VK MARCO candidate reranking submission from course data."""

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from vkmarco.dataset import load_dataset, make_split, ndcg_per_query
from vkmarco.documents import build_document_cache
from vkmarco.features import build_features
from vkmarco.linguistic import build_linguistic


ROOT = Path(__file__).resolve().parent
SEED = 2026
THREADS = 6
ROUNDS = (100, 250, 500)
PUBLISHED_CONFIG = ROOT / "configs" / "final_blend_bge.json"


def split_manifest(queries, pairs):
    split = make_split(queries, pairs, seed=SEED)
    return pd.DataFrame(sorted(split.items()), columns=["qid", "split"])


def feature_table(data, queries, pairs, cache):
    corpus = data / "vkmarco-docs.tsv"
    stat = corpus.stat()
    key = hashlib.sha256((ROOT / "vkmarco" / "features.py").read_bytes())
    key.update(f"{corpus.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    key.update(pd.util.hash_pandas_object(pairs[["qid", "did"]], index=False).to_numpy().tobytes())
    key.update(json.dumps(queries, ensure_ascii=False, sort_keys=True).encode())
    path = cache / f"lexical-{key.hexdigest()[:20]}.npz" if cache else None
    if path and path.is_file():
        with np.load(path, allow_pickle=False) as stored:
            return pd.DataFrame(stored["values"], columns=stored["columns"], index=pairs.index)
    result = build_features(corpus, queries, pairs)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, values=result.to_numpy(), columns=np.asarray(result.columns, dtype=str))
        temporary.replace(path)
    return result


def linguistic_table(data, queries, pairs, cache):
    corpus = data / "vkmarco-docs.tsv"
    stat = corpus.stat()
    key = hashlib.sha256((ROOT / "vkmarco" / "linguistic.py").read_bytes())
    key.update(f"{corpus.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    key.update(pd.util.hash_pandas_object(pairs[["qid", "did"]], index=False).to_numpy().tobytes())
    key.update(json.dumps(queries, ensure_ascii=False, sort_keys=True).encode())
    path = cache / f"linguistic-{key.hexdigest()[:20]}.npz" if cache else None
    if path and path.is_file():
        with np.load(path, allow_pickle=False) as stored:
            return pd.DataFrame(stored["values"], columns=stored["columns"], index=pairs.index)
    result = build_linguistic(corpus, queries, pairs)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, values=result.to_numpy(), columns=np.asarray(result.columns, dtype=str))
        temporary.replace(path)
    return result


def attach_reranker(raw, pairs, path):
    with np.load(path, allow_pickle=False) as stored:
        scores = stored["scores"].astype(np.float32)
    if scores.shape != (len(pairs),):
        raise ValueError("Reranker scores are not aligned with pairs")
    table = raw.copy()
    table["rr_score"] = scores
    grouped = table.groupby(pairs["qid"], sort=False)["rr_score"]
    table["rr_z"] = ((scores - grouped.transform("mean"))
                     / grouped.transform("std").clip(lower=1e-6))
    table["rr_rank"] = grouped.rank(pct=True).to_numpy(dtype=np.float32)
    return table


def per_query_z(scores, qids):
    scores = np.asarray(scores, dtype=np.float64)
    frame = pd.DataFrame({"qid": np.asarray(qids), "score": scores})
    grouped = frame.groupby("qid", sort=False)["score"]
    return ((scores - grouped.transform("mean").to_numpy())
            / grouped.transform("std").clip(lower=1e-8).to_numpy())


def feature_sets(raw, pairs, queries):
    groups = raw.groupby(pairs["qid"], sort=False)
    extra = {"query_words": pairs["qid"].map({k: len(v.split()) for k, v in queries.items()})}
    for column in raw.columns:
        if column.startswith("bm25f_") or column in ("body_coverage", "title_coverage"):
            extra[f"relative_{column}"] = raw[column] / groups[column].transform("max").clip(lower=1e-8)
    table = pd.concat([raw, pd.DataFrame(extra, dtype=np.float32)], axis=1)
    base = [c for c in table if not c.startswith(("global_", "local_"))]
    global_only = [c for c in table if not c.startswith("local_")]
    return {"ltr": table[base], "global": table[global_only], "local": table}


def fit(features, pairs, mask, rounds, leaves):
    selected = pairs.loc[mask]
    groups = selected.groupby("qid", sort=False).size().to_numpy()
    train = lgb.Dataset(features.loc[mask], label=selected["label"], group=groups)
    params = {
        "objective": "lambdarank", "label_gain": [0, 1, 3, 7],
        "lambdarank_truncation_level": 13, "learning_rate": 0.045,
        "num_leaves": leaves, "min_data_in_leaf": 80, "lambda_l2": 2.0,
        "num_threads": THREADS, "deterministic": True, "force_col_wise": True,
        "seed": SEED, "verbosity": -1,
    }
    return lgb.train(params, train, num_boost_round=rounds)


def evaluate(raw, variants, pairs, masks, queries, output, frozen=None):
    partition = "holdout" if frozen else "dev"
    target = masks[partition]
    per_query = {}
    rows = []

    def record(name, score, elapsed):
        metric = ndcg_per_query(pairs.loc[target], score)
        per_query[name] = metric
        # Most VK MARCO queries contain several words. Use an explicit long-query
        # slice rather than a nearly universal "more than one word" slice.
        multi = metric.index.map(lambda qid: len(queries[qid].split()) >= 5)
        row = dict(name=name, ndcg=metric.mean(), multi_ndcg=metric[multi].mean(), seconds=elapsed)
        rows.append(row)
        logging.info("%s %s %.6f (multi %.6f)", partition, name, row["ndcg"], row["multi_ndcg"])
        return row["ndcg"]

    baseline = frozen["baseline"] if frozen else max(
        (c for c in raw if c.startswith("bm25f_")),
        key=lambda c: record(c, raw.loc[target, c], 0),
    )
    if frozen:
        record(baseline, raw.loc[target, baseline], 0)
    best = None
    ablations = {}
    # Tune capacity only on the full feature set; the 31-leaf comparisons
    # give matched ablations across all three nested feature sets.
    plans = ([(variant, 31, ROUNDS) for variant in variants] + [("local", 63, ROUNDS)]
             if not frozen else [tuple(plan) for plan in frozen["holdout_plans"]])
    for variant, leaves, rounds_list in plans:
        logging.info("Training %s, %d leaves, %d rounds", variant, leaves, max(rounds_list))
        started = perf_counter()
        model = fit(variants[variant], pairs, masks["train"], max(rounds_list), leaves)
        elapsed = perf_counter() - started
        for rounds in rounds_list:
            name = f"{variant}-{leaves}-{rounds}"
            prediction = model.predict(variants[variant].loc[target], num_iteration=rounds, num_threads=THREADS)
            value = record(name, prediction, elapsed)
            if best is None or value > best[0]:
                best = (value, variant, leaves, rounds)
            if leaves == 31 and (variant not in ablations or value > ablations[variant][0]):
                ablations[variant] = (value, variant, leaves, rounds)

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / f"{partition}_metrics.csv", index=False)
    pd.DataFrame(per_query).to_csv(output / f"{partition}_per_query.csv")
    if not frozen:
        _, variant, leaves, rounds = best
        selected = [(v, l, [rounds]) for _, v, l, _ in ablations.values()]
        if (variant, leaves, [rounds]) not in selected:
            selected.append((variant, leaves, [rounds]))
        config = {"baseline": baseline, "variant": variant, "leaves": leaves, "rounds": rounds,
                  "linguistic": bool(raw.columns.str.startswith("ling_").any()),
                  "reranker": bool(raw.columns.str.startswith("rr_").any()),
                  "holdout_plans": selected}
        (output / "selected.json").write_text(json.dumps(config, indent=2) + "\n")


def write_submission(pairs, scores, output):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(pairs),) or not np.isfinite(scores).all():
        raise ValueError("Submission requires one finite score per ObjectId")
    object_ids = pairs["oid"].to_numpy()
    result = pd.DataFrame({"ObjectId": object_ids, "Score": scores})
    if (object_ids < 0).any() or len(np.unique(object_ids)) != len(object_ids):
        raise ValueError("Invalid submission ObjectId")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.sort_values("ObjectId").to_csv(output, index=False)


def ensure_bge_scores(args, pairs, config):
    settings = config["bge"]
    path = args.artifacts / settings["scores"]
    if not path.is_file():
        documents = args.artifacts / "documents.pkl"
        if not documents.is_file():
            build_document_cache(args.data_dir / "vkmarco-docs.tsv", pairs["did"].unique(), documents)
        logging.info("Computing %s scores on %s", settings["model"], settings["splits"])
        subprocess.run([
            sys.executable, "-m", "vkmarco.cross_encoder", "--mode", "predict",
            "--data-dir", str(args.data_dir.resolve()), "--documents", str(documents.resolve()),
            "--model", settings["model"], "--revision", settings["revision"],
            "--splits", settings["splits"], "--batch-size", str(settings["batch_size"]),
            "--max-length", str(settings["max_length"]), "--encode-batch", str(settings["encode_batch"]),
            "--output-scores", str(path.resolve()),
            "--submission", str((args.artifacts / "submission_bge.csv").resolve()),
        ], cwd=ROOT, check=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "ir-project-data")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--output", type=Path, help="Default: <artifacts>/submission.csv")
    parser.add_argument("--config", type=Path, help="Default: published config for blend, selected.json otherwise")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--linguistic", dest="linguistic", action="store_true", default=None)
    parser.add_argument("--no-linguistic", dest="linguistic", action="store_false")
    parser.add_argument("--reranker-scores", type=Path)
    parser.add_argument("--mode", choices=("split", "dev", "holdout", "submit", "blend", "bm25f"),
                         default="blend")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    started = perf_counter()
    queries, pairs = load_dataset(args.data_dir)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    manifest = split_manifest(queries, pairs)
    manifest.to_csv(args.artifacts / "split.csv", index=False)
    if args.mode == "split":
        print(manifest["split"].value_counts().to_string())
        return
    output = args.output or args.artifacts / "submission.csv"
    config_path = args.config or (PUBLISHED_CONFIG if args.mode == "blend" else args.artifacts / "selected.json")
    config = json.loads(config_path.read_text()) if args.mode != "dev" else None
    use_linguistic = False if args.mode == "bm25f" else (args.linguistic if args.linguistic is not None
                      else config.get("linguistic", True) if config else True)
    raw = feature_table(args.data_dir, queries, pairs, None if args.no_cache else args.artifacts)
    if use_linguistic:
        raw = pd.concat([raw, linguistic_table(
            args.data_dir, queries, pairs, None if args.no_cache else args.artifacts
        )], axis=1)
    reranker_path = args.reranker_scores
    if reranker_path is None and config and config.get("reranker"):
        reranker_path = args.artifacts / "mmarco_scores.npz"
    if reranker_path is not None and args.mode != "bm25f":
        raw = attach_reranker(raw, pairs, reranker_path)
    if args.mode == "blend" and config.get("ltr_reranker"):
        ltr_reranker = Path(config["ltr_reranker"])
        raw = attach_reranker(raw, pairs, ltr_reranker if ltr_reranker.is_absolute()
                              else ROOT / ltr_reranker)
    parts = pairs["qid"].map(manifest.set_index("qid")["split"])
    masks = {s: parts.eq(s) for s in ("train", "dev", "holdout")}
    test = pairs["label"].lt(0)
    if args.mode == "bm25f":
        write_submission(pairs.loc[test], raw.loc[test, config["baseline"]].to_numpy(), output)
    else:
        variants = feature_sets(raw, pairs, queries)
        if args.mode in ("dev", "holdout"):
            evaluate(raw, variants, pairs, masks, queries, args.artifacts, config)
        elif args.mode == "blend":
            train_mask = (pairs["label"] >= 0).to_numpy() if config.get("train_all", True) \
                else masks["train"]
            selected = variants[config.get("variant", "ltr")]
            model = fit(selected, pairs, train_mask, config["rounds"], config["leaves"])
            ltr = model.predict(selected, num_threads=THREADS).astype(np.float64)
            qids = pairs["qid"].to_numpy()
            combined = np.zeros(len(pairs), dtype=np.float64)
            for name, weight in config["weights"].items():
                if name == "ltr":
                    signal = ltr
                else:
                    if name == "bge" and "bge" in config:
                        path = ensure_bge_scores(args, pairs, config)
                    else:
                        path = config["signal_paths"].get(name)
                        if path is None:
                            raise ValueError(f"No score path for signal {name}")
                        path = ROOT / path
                    with np.load(path, allow_pickle=False) as stored:
                        signal = stored["scores"].astype(np.float64)
                    if signal.shape != (len(pairs),) or not np.isfinite(signal[test]).all():
                        raise ValueError(f"Invalid or misaligned test scores for {name}: {path}")
                combined += float(weight) * per_query_z(signal, qids)
            write_submission(pairs.loc[test], combined[test], output)
        else:
            selected = variants[config["variant"]]
            model = fit(selected, pairs, ~test, config["rounds"], config["leaves"])
            prediction = model.predict(selected.loc[test], num_threads=THREADS)
            write_submission(pairs.loc[test], prediction, output)
    logging.info("Finished in %.1f seconds", perf_counter() - started)


if __name__ == "__main__":
    main()
