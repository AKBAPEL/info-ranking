"""Semantic query-document features from a small open-weight encoder."""

import logging
import re
from os import PathLike
from time import perf_counter
from unicodedata import normalize

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


_LOG = logging.getLogger(__name__)
_WORD = re.compile(r"[^\W_]+")
_DOC_ID = re.compile(rb"\S+")
MODEL_NAME = "cointegrated/rubert-tiny2"
_COLUMNS = (
    "sem_title_cos",
    "sem_body_first_cos",
    "sem_body_second_cos",
    "sem_body_max_cos",
    "sem_body_mean_cos",
    "sem_title_body_max_cos",
)


def _tokens(text):
    return _WORD.findall(normalize("NFC", text.casefold()).replace("\u0451", "\u0435"))


def _encode(texts, tokenizer, model, max_length, batch_size, device):
    if not texts:
        return np.zeros((0, model.config.hidden_size), dtype=np.float32)
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        encoded = tokenizer(
            batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        vectors.append(pooled.cpu().numpy().astype(np.float32))
    return np.vstack(vectors)


def _candidate_index(pairs):
    heads = {}
    next_row = np.empty(len(pairs), dtype=np.intp)
    for row, did in enumerate(pairs["did"]):
        if isinstance(did, str):
            key = did.strip().encode("utf-8")
        elif not pd.isna(did) and did == int(did):
            key = str(int(did)).encode("ascii")
        else:
            raise ValueError(f"Invalid did at row {row}: {did!r}")
        if not _DOC_ID.fullmatch(key):
            raise ValueError(f"Invalid did at row {row}: {did!r}")
        next_row[row] = heads.get(key, -1)
        heads[key] = row
    return heads, next_row


def build_semantic(
    corpus_path: str | PathLike[str],
    queries: dict[int, str],
    pairs: pd.DataFrame,
    model_name: str = MODEL_NAME,
    batch_size: int = 256,
    body_words: int = 128,
    device: str | None = None,
    torch_threads: int = 6,
) -> pd.DataFrame:
    """Return semantic cosine features in input row order using unlabeled text only."""
    n = len(pairs)
    values = np.zeros((n, len(_COLUMNS)), dtype=np.float32)
    if not n:
        return pd.DataFrame(values, index=pairs.index, columns=_COLUMNS)

    codes, qids = pd.factorize(pairs["qid"], sort=False)
    if (codes < 0).any():
        raise ValueError("pairs contains a missing qid")
    for qid in qids:
        if qid not in queries:
            raise ValueError(f"No query text for qid {qid!r}")

    torch.set_num_threads(torch_threads)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    _LOG.info("Semantic: loading %s on %s", model_name, device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    started = perf_counter()
    query_vectors = _encode([queries[qid] for qid in qids], tokenizer, model, 64,
                            batch_size, device)
    _LOG.info("Semantic: encoded %d queries in %.1fs", len(qids), perf_counter() - started)

    heads, next_row = _candidate_index(pairs)
    title_texts, title_rows = [], []
    body_texts, body_rows, body_slots = [], [], []
    body_max = np.full(n, -np.inf, dtype=np.float32)
    body_sum = np.zeros(n, dtype=np.float32)
    body_count = np.zeros(n, dtype=np.int32)
    found = 0

    def flush():
        if title_texts:
            encoded = _encode(title_texts, tokenizer, model, 48, batch_size, device)
            for rows, vector in zip(title_rows, encoded):
                values[rows, 0] = query_vectors[codes[rows]] @ vector
            title_texts.clear()
            title_rows.clear()
        if body_texts:
            encoded = _encode(body_texts, tokenizer, model, body_words + 16,
                              batch_size, device)
            for rows, slot, vector in zip(body_rows, body_slots, encoded):
                cosine = query_vectors[codes[rows]] @ vector
                values[rows, 1 + slot] = cosine
                body_max[rows] = np.maximum(body_max[rows], cosine)
                body_sum[rows] += cosine
                body_count[rows] += 1
            body_texts.clear()
            body_rows.clear()
            body_slots.clear()

    with open(corpus_path, "rb", buffering=1024 * 1024) as corpus:
        for line, raw in enumerate(corpus, 1):
            if line % 200_000 == 0:
                _LOG.info("Semantic: scanned %d rows, found %d documents in %.1fs",
                          line, found, perf_counter() - started)
            sep = raw.find(b"\t")
            if sep < 0:
                continue
            did = raw[:sep].strip()
            if line == 1:
                did = did.removeprefix(b"\xef\xbb\xbf").strip()
                if did.lower() in (b"documentid", b"did", b"docid", b"id"):
                    continue
            row = heads.get(did)
            if row is None:
                continue
            fields = raw.split(b"\t", 3)
            if len(fields) != 4:
                continue
            del heads[did]
            title, body = (field.decode("utf-8", errors="replace") for field in fields[2:])
            title = title.strip()
            words = _tokens(body)[:2 * body_words]

            rows = []
            while row >= 0:
                rows.append(row)
                row = int(next_row[row])
            rows = np.asarray(rows, dtype=np.intp)
            if title:
                title_texts.append(title)
                title_rows.append(rows)
            for slot in range(2):
                chunk = " ".join(words[slot * body_words:(slot + 1) * body_words])
                if chunk:
                    body_texts.append(chunk)
                    body_rows.append(rows)
                    body_slots.append(slot)
            found += 1
            if len(title_texts) >= batch_size or len(body_texts) >= 2 * batch_size:
                flush()
            if not heads:
                break
    flush()

    if heads:
        _LOG.warning("Semantic: %d/%d candidate documents missing; features are zero",
                     len(heads), len(heads) + found)
    values[:, 3] = np.where(body_count > 0, body_max, 0.0)
    values[:, 4] = np.where(body_count > 0, body_sum / np.maximum(body_count, 1), 0.0)
    values[:, 5] = np.maximum(values[:, 0], values[:, 3])
    _LOG.info("Semantic: built %d features for %d pairs in %.1fs",
              len(_COLUMNS), n, perf_counter() - started)
    return pd.DataFrame(values, index=pairs.index, columns=_COLUMNS)
