"""Load VK MARCO candidates and evaluate local ranking experiments."""

import csv
import random
import unicodedata
from collections import defaultdict
from itertools import accumulate
from pathlib import Path

import numpy as np
import pandas as pd


def _read_queries(path: Path) -> dict[int, str]:
    queries = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            raw_qid, text = line.rstrip("\r\n").split("\t", 1)
            qid = int(raw_qid)
            if qid in queries:
                raise ValueError(f"{path.name}: duplicate QueryId {qid}")
            queries[qid] = text
    return queries


def load_dataset(data_dir: str | Path) -> tuple[dict[int, str], pd.DataFrame]:
    """Return query text and candidates sorted by qid, then train did or test oid.

    Candidate columns are qid (int), did (str), label (int; -1 for test),
    and oid (int; -1 for labeled rows). The document corpus is not read.
    """
    root = Path(data_dir)
    train = _read_queries(root / "vkmarco-doctrain-queries.tsv")
    test = _read_queries(root / "vkmarco-doceval-queries.tsv")
    overlap = train.keys() & test.keys()
    if overlap:
        raise ValueError(f"Train/test QueryId overlap (e.g. {min(overlap)})")

    rows = []
    with (root / "vkmarco-doctrain-qrels.tsv").open(encoding="utf-8") as source:
        for line in source:
            raw_qid, _, did, raw_label = line.split()
            qid, label = int(raw_qid), int(raw_label)
            if qid not in train:
                raise ValueError(f"Qrels reference non-training QueryId {qid}")
            if not 0 <= label <= 3:
                raise ValueError(f"Invalid qrels label {label} for QueryId {qid}")
            rows.append((qid, did, label, -1))

    object_ids = set()
    with (root / "objects.csv").open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        if next(reader, None) != ["ObjectId", "QueryId", "DocumentId"]:
            raise ValueError("Unexpected objects.csv header")
        for raw_oid, raw_qid, did in reader:
            oid, qid = int(raw_oid), int(raw_qid)
            if qid not in test:
                raise ValueError(f"Objects reference non-test QueryId {qid}")
            if oid < 0 or oid in object_ids:
                raise ValueError(f"Invalid or duplicate ObjectId {oid}")
            object_ids.add(oid)
            rows.append((qid, did, -1, oid))

    rows.sort(key=lambda row: (row[0], row[3], row[1]))
    pairs = pd.DataFrame(rows, columns=["qid", "did", "label", "oid"]).astype(
        {"qid": "int64", "label": "int64", "oid": "int64"}
    )
    if pairs.duplicated(["qid", "did"]).any():
        raise ValueError("Duplicate (QueryId, DocumentId) candidate pair")
    return dict(sorted((train | test).items())), pairs


def make_split(
    queries: dict[int, str], pairs: pd.DataFrame, seed: int = 2026
) -> dict[int, str]:
    """Split labeled qids about 80/10/10 without breaking normalized text groups."""
    qids = sorted(set(pairs.loc[pairs["label"] >= 0, "qid"]))
    by_text = defaultdict(list)
    for qid in qids:
        text = unicodedata.normalize("NFKC", queries[qid]).casefold()
        by_text[" ".join(text.split())].append(qid)

    groups = list(by_text.values())
    random.Random(seed).shuffle(groups)
    counts = list(accumulate((len(group) for group in groups), initial=0))
    # Use the group boundary nearest each target query count.
    train_end, dev_end = (
        min(range(len(counts)), key=lambda i: abs(10 * counts[i] - target * len(qids)))
        for target in (8, 9)
    )
    return {
        qid: "train" if i < train_end else "dev" if i < dev_end else "holdout"
        for i, group in enumerate(groups)
        for qid in group
    }


def ndcg_per_query(pairs: pd.DataFrame, scores) -> pd.Series:
    """Return nDCG@10 indexed by labeled qid, in ascending qid order.

    Scores are positional (including for a pandas Series): supply one per row
    of pairs. Unlabeled rows are ignored, and zero ideal DCG yields zero nDCG.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(pairs),):
        raise ValueError("Expected one score per candidate row")

    labeled = pairs["label"].to_numpy() >= 0
    ranked = pairs.loc[labeled, ["qid", "did", "label", "oid"]].copy()
    ranked["score"] = scores[labeled]
    if not np.isfinite(ranked["score"]).all():
        raise ValueError("Scores for labeled rows must be finite")

    def dcg(order: pd.DataFrame) -> pd.Series:
        rank = order.groupby("qid", sort=False).cumcount().to_numpy()
        top = rank < 10
        gains = np.exp2(order.loc[top, "label"].to_numpy(dtype=float)) - 1.0
        discounted = pd.Series(gains / np.log2(rank[top] + 2.0))
        return discounted.groupby(order.loc[top, "qid"].to_numpy()).sum()

    # Labeled rows loaded from qrels all have oid=-1, so their ties use did.
    actual = dcg(ranked.sort_values(["qid", "score", "oid", "did"],
                                    ascending=[True, False, True, True]))
    ideal = dcg(ranked.sort_values(["qid", "label"], ascending=[True, False]))
    return actual.div(ideal.where(ideal > 0)).fillna(0.0).rename_axis("qid")
