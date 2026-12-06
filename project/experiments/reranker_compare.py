"""Compare zero-shot cross-encoder rerankers on a fixed dev-query subset."""

import argparse
import json
import logging
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from vkmarco.dataset import load_dataset, make_split, ndcg_per_query
from vkmarco.documents import load_document_cache


def select_rows(pairs, split, n_queries, seed):
    dev_qids = sorted(qid for qid, part in split.items() if part == "dev")
    chosen = set(random.Random(seed).sample(dev_qids, min(n_queries, len(dev_qids))))
    mask = pairs["qid"].isin(chosen).to_numpy()
    return pairs.loc[mask].reset_index(drop=True)


def doc_text(documents, did, body_words):
    title, body = documents.get(str(did), ("", ""))
    return " ".join((title + " " + body).split()[:body_words])


def score_model(name, rows, queries, documents, max_length, body_words, batch_size, device,
                trust_remote_code=False):
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=1, problem_type="regression",
        trust_remote_code=trust_remote_code,
    ).to(device).eval()
    queries_text = [queries[int(q)] for q in rows["qid"]]
    docs_text = [doc_text(documents, d, body_words) for d in rows["did"]]
    scores = np.zeros(len(rows), dtype=np.float32)
    started = perf_counter()
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        for start in range(0, len(rows), batch_size):
            stop = min(start + batch_size, len(rows))
            encoded = tokenizer(
                queries_text[start:stop], docs_text[start:stop],
                padding="max_length", truncation=True, max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            logits = model(**encoded).logits.squeeze(-1)
            scores[start:stop] = logits.float().cpu().numpy()
    elapsed = perf_counter() - started
    metric = ndcg_per_query(rows, scores)
    return float(metric.mean()), elapsed, metric


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("ir-project-data"))
    parser.add_argument("--documents", type=Path, default=Path("artifacts/documents.pkl"))
    parser.add_argument("--queries", type=int, default=120)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--body-words", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--models", nargs="+", default=[
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "DiTy/cross-encoder-russian-msmarco",
        "BAAI/bge-reranker-v2-m3",
    ])
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("artifacts/reranker_compare.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    queries, pairs = load_dataset(args.data_dir)
    split = make_split(queries, pairs, seed=args.seed)
    rows = select_rows(pairs, split, args.queries, args.seed)
    documents = load_document_cache(args.documents)
    logging.info("Evaluating %d models on %d queries (%d pairs)",
                 len(args.models), len(set(rows["qid"])), len(rows))
    results = {}
    for name in args.models:
        logging.info("Scoring %s", name)
        metric, elapsed, per_query = score_model(
            name, rows, queries, documents, args.max_length, args.body_words,
            args.batch_size, device, args.trust_remote_code,
        )
        results[name] = {"ndcg": metric, "seconds": elapsed,
                         "queries": int(len(set(rows["qid"]))), "pairs": int(len(rows))}
        logging.info("ZERO-SHOT %-55s nDCG@10 %.6f in %.1fs", name, metric, elapsed)
        per_query.rename("ndcg").to_csv(
            args.output.with_name(f"{args.output.stem}_{name.replace('/', '_')}.csv")
        )
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    for name, result in sorted(results.items(), key=lambda item: -item[1]["ndcg"]):
        print(f"{result['ndcg']:.6f}  {name}")


if __name__ == "__main__":
    main()
