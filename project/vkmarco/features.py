"""Streaming lexical features for the VK MARCO candidate reranker.

Only numpy and pandas are required. IDF and mean field lengths are estimated
over the unique, successfully read candidate documents in the supplied pairs,
not the entire corpus or each query's individual pool. Use one call for the
desired statistics pool (e.g. stacked train/test pairs for a shared unlabeled
estimate). Dropping local_* and then global_* gives the nested ablations.
"""

import logging
import re
from collections import Counter, defaultdict, deque
from os import PathLike
from time import perf_counter
from unicodedata import normalize
from urllib.parse import unquote

import numpy as np
import pandas as pd


_LOG = logging.getLogger(__name__)
_WORD = re.compile(r"[^\W_]+")
_DOC_ID = re.compile(rb"[^\s]+")
_FIELDS = ("url", "title", "body")
# Field order is URL, title, body; k1 and b are fixed rather than label-tuned.
_BM25F = {
    "bm25f_balanced": (1.0, 3.0, 1.0),
    "bm25f_title": (0.5, 6.0, 0.6),
    "bm25f_body": (0.0, 0.0, 1.0),
    "bm25f_url": (4.0, 2.0, 0.7),
}
_COLUMNS = (
    *[f"{field}_{suffix}" for field in _FIELDS
      for suffix in ("log_len", "coverage", "log_match_tf")],
    "title_ordered_bigram_coverage",
    "body_ordered_bigram_coverage",
    "body_inv_min_gap",
    *_BM25F,
    "global_url_idf_coverage",
    "global_title_idf_coverage",
    "global_body_idf_coverage",
    "global_idf_coverage",
    "global_body_rare_idf_coverage",
    "local_body_idf_coverage_16",
    "local_body_idf_coverage_64",
    "local_body_rare_idf_coverage_64",
)
_COL = {name: i for i, name in enumerate(_COLUMNS)}


def _tokens(text):
    # Keep digits and Unicode letters; fold Russian yo to ye. No stemming.
    return _WORD.findall(normalize("NFC", text.casefold()).replace("\u0451", "\u0435"))


def _positions(tokens, wanted):
    positions = {term: [] for term in wanted}
    get = positions.get
    for pos, term in enumerate(tokens):
        hits = get(term)
        if hits is not None:
            hits.append(pos)
    return positions


def _window_masks(events, full_mask, width):
    """Represent windows by their distinct-term masks, independent of IDF.

    A best window can always end on a hit. Return early if some window covers
    every term present, since all the later IDF weights are positive.
    """
    if full_mask.bit_count() < 2:
        return full_mask
    queue = deque()
    counts = {}
    masks = set()
    active = 0
    for pos, bit in events:
        while queue and pos - queue[0][0] >= width:
            _, expired = queue.popleft()
            counts[expired] -= 1
            if not counts[expired]:
                active ^= expired
        queue.append((pos, bit))
        counts[bit] = counts.get(bit, 0) + 1
        active |= bit
        if active == full_mask:
            return full_mask
        masks.add(active)
    return tuple(masks)


def _event_features(events, bigrams):
    """Fraction of distinct ordered query bigrams and inverse closest gap."""
    found = set()
    previous_pos, previous_bit = -1, 0
    min_gap = float("inf")
    for pos, bit in events:
        gap = pos - previous_pos
        if previous_bit and previous_bit != bit:
            min_gap = min(min_gap, gap)
        if gap == 1 and (previous_bit, bit) in bigrams:
            found.add((previous_bit, bit))
        previous_pos, previous_bit = pos, bit
    return len(found) / max(1, len(bigrams)), 1.0 / min_gap


def _mask_weight(mask, weights, cache):
    total = cache.get(mask)
    if total is None:
        total = 0.0
        remaining = mask
        while remaining:
            bit = remaining & -remaining
            total += weights[bit.bit_length() - 1]
            remaining ^= bit
        cache[mask] = total
    return total


def _best_weight(masks, weights, cache):
    if isinstance(masks, int):
        return _mask_weight(masks, weights, cache)
    return max(_mask_weight(mask, weights, cache) for mask in masks)


def build_features(
    corpus_path: str | PathLike[str], queries: dict[int, str], pairs: pd.DataFrame
) -> pd.DataFrame:
    """Return float32 features in exactly the input row order and index.

    Input pairs need qid and did; use the original VK MARCO DID strings
    (e.g. D000000094). Integer IDs also work with numeric-ID corpora.
    Label, oid and any other columns are ignored.
    Unknown queries are input errors. Missing documents are logged and receive
    all-zero features. Valid records use DocumentId, URL, Title, Body; extra
    tabs belong to Body. For duplicate document IDs the first valid row wins.

    No document text is retained between records. The scan stores compact
    per-pair TFs and body window masks, then applies the final IDF in memory.
    Local windows are exact over the normalized body token stream; the rare
    subset uses terms at or above the upper median query IDF, including ties.
    """
    n = len(pairs)
    values = np.zeros((n, len(_COLUMNS)), dtype=np.float32)
    if not n:
        return pd.DataFrame(values, index=pairs.index, columns=_COLUMNS)

    q_codes, qids = pd.factorize(pairs["qid"], sort=False)
    if (q_codes < 0).any():
        raise ValueError("pairs contains a missing qid")
    query_specs = []
    vocab = set()
    for qid in qids:
        if qid not in queries:
            raise ValueError(f"No query text for qid {qid!r}")
        words = _tokens(queries[qid])
        terms = tuple(dict.fromkeys(words))
        bits = {term: 1 << i for i, term in enumerate(terms)}
        bigrams = frozenset((bits[a], bits[b]) for a, b in zip(words, words[1:]))
        query_specs.append((terms, bits, bigrams))
        vocab.update(terms)

    offsets = np.empty(n + 1, dtype=np.intp)
    offsets[0] = 0
    sizes = np.array([len(spec[0]) for spec in query_specs], dtype=np.intp)
    np.cumsum(sizes[q_codes], out=offsets[1:])
    tf = np.zeros((offsets[-1], 3), dtype=np.int32)
    lengths = np.zeros((n, 3), dtype=np.int32)
    local16 = [0] * n
    local64 = [0] * n

    # An index chain avoids allocating a Python list for each singleton DID.
    heads = {}
    next_row = np.empty(n, dtype=np.intp)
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

    target_docs = len(heads)
    found_docs = malformed = scanned = 0
    df = Counter()
    sum_lengths = [0, 0, 0]
    title_bigram = _COL["title_ordered_bigram_coverage"]
    body_bigram = _COL["body_ordered_bigram_coverage"]
    body_gap = _COL["body_inv_min_gap"]
    started = perf_counter()
    _LOG.info("Lexical features: %d pairs, %d candidate documents", n, target_docs)
    with open(corpus_path, "rb", buffering=1024 * 1024) as corpus:
        for scanned, raw in enumerate(corpus, 1):
            if scanned % 50_000 == 0:
                _LOG.info("Scanned %d corpus rows; found %d/%d candidates (%.1fs)",
                          scanned, found_docs, target_docs, perf_counter() - started)
            sep = raw.find(b"\t")
            if sep < 0:
                malformed += bool(raw.strip())
                continue
            ident = raw[:sep].strip()
            if scanned == 1:
                ident = ident.removeprefix(b"\xef\xbb\xbf")
                if ident.strip().lower() in (b"documentid", b"did", b"docid", b"id"):
                    continue
            row = heads.get(ident)
            if row is None:
                malformed += _DOC_ID.fullmatch(ident) is None
                continue
            fields = raw.split(b"\t", 3)
            if len(fields) != 4:
                malformed += 1
                continue
            del heads[ident]

            # Group rows for this document by query, including repeated pairs.
            by_query = defaultdict(list)
            while row >= 0:
                by_query[q_codes[row]].append(row)
                row = int(next_row[row])
            url = unquote(fields[1].decode("utf-8", errors="replace"))
            if url.lower().startswith(("https://", "http://")):
                url = url.split("://", 1)[1]
            title = fields[2].decode("utf-8", errors="replace")
            body = fields[3].decode("utf-8", errors="replace")
            tokens = (_tokens(url), _tokens(title), _tokens(body))
            counts = tuple(Counter(field) for field in tokens)
            lens = tuple(map(len, tokens))
            for f, length in enumerate(lens):
                sum_lengths[f] += length
            df.update((counts[0].keys() & vocab) | (counts[1].keys() & vocab)
                      | (counts[2].keys() & vocab))

            # Positions are needed only where proximity or a query bigram is
            # possible. Share each positional scan across queries of this DID.
            positional = []
            for f in (1, 2):
                wanted = set()
                for code in by_query:
                    terms, _, bigrams = query_specs[code]
                    hits = [term for term in terms if term in counts[f]]
                    if len(hits) > 1 or (hits and bigrams):
                        wanted.update(hits)
                positional.append(_positions(tokens[f], wanted) if wanted else {})

            for code, rows in by_query.items():
                terms, bits, bigrams = query_specs[code]
                first = rows[0]
                start = offsets[first]
                for i, term in enumerate(terms, start=start):
                    tf[i] = (counts[0][term], counts[1][term], counts[2][term])
                for row in rows:
                    lengths[row] = lens
                    if row != first:
                        tf[offsets[row]:offsets[row + 1]] = tf[start:start + len(terms)]

                masks16 = masks64 = 0
                for f, positions in enumerate(positional, 1):
                    hits = [(bits[term], positions[term]) for term in terms if term in positions]
                    all_hits = 0
                    if f == 2:
                        all_hits = sum(bits[term] for term in terms if term in counts[f])
                        masks16 = masks64 = all_hits
                    if len(hits) < 2 and not bigrams:
                        continue
                    events = sorted((pos, bit) for bit, positions in hits for pos in positions)
                    bigram_coverage, inv_gap = _event_features(events, bigrams)
                    if f == 1:
                        values[rows, title_bigram] = bigram_coverage
                    else:
                        values[rows, body_bigram] = bigram_coverage
                        values[rows, body_gap] = inv_gap
                        masks16 = _window_masks(events, all_hits, 16)
                        masks64 = _window_masks(events, all_hits, 64)
                for row in rows:
                    local16[row], local64[row] = masks16, masks64

            found_docs += 1
            if not heads:
                break

    if malformed:
        _LOG.warning("Skipped %d malformed corpus rows", malformed)
    if heads:
        _LOG.warning("%d/%d candidate documents missing; their features are zero",
                     len(heads), target_docs)
    _LOG.info("Scanned %d rows in %.1fs; scoring %d pairs with IDF from %d documents",
              scanned, perf_counter() - started, n, found_docs)

    # Score one query at a time: its rows have the same term dimension, so
    # BM25F and whole-field coverage can use small dense vectorized batches.
    order = np.argsort(q_codes, kind="stable")
    boundaries = np.r_[0, np.cumsum(np.bincount(q_codes))]
    avg = np.asarray(sum_lengths, dtype=np.float32) / max(1, found_docs)
    avg[avg == 0] = 1.0
    b = np.array([0.30, 0.45, 0.75], dtype=np.float32)
    for code, (terms, _, _) in enumerate(query_specs):
        rows = order[boundaries[code]:boundaries[code + 1]]
        lens = lengths[rows]
        for f, field in enumerate(_FIELDS):
            values[rows, _COL[f"{field}_log_len"]] = np.log1p(lens[:, f])
        if not terms:
            continue

        freqs = np.array([df[term] for term in terms], dtype=np.float64)
        idf = np.log1p((found_docs - freqs + 0.5) / (freqs + 0.5)).astype(np.float32)
        rare = idf >= np.sort(idf)[len(idf) // 2]
        rare_idf = idf * rare
        idf_sum = float(idf.sum(dtype=np.float64))
        rare_sum = float(rare_idf.sum(dtype=np.float64))
        counts = tf[offsets[rows, None] + np.arange(len(terms))]
        hit = counts > 0
        for f, field in enumerate(_FIELDS):
            values[rows, _COL[f"{field}_coverage"]] = hit[:, :, f].mean(axis=1)
            values[rows, _COL[f"{field}_log_match_tf"]] = np.log1p(counts[:, :, f].sum(axis=1))
            values[rows, _COL[f"global_{field}_idf_coverage"]] = (hit[:, :, f] @ idf) / idf_sum
        values[rows, _COL["global_idf_coverage"]] = (hit.any(axis=2) @ idf) / idf_sum
        values[rows, _COL["global_body_rare_idf_coverage"]] = (hit[:, :, 2] @ rare_idf) / rare_sum

        normalized_tf = counts.astype(np.float32) / (1 - b + b * (lens / avg))[:, None, :]
        for name, weights in _BM25F.items():
            weighted = normalized_tf @ np.asarray(weights, dtype=np.float32)
            values[rows, _COL[name]] = (2.2 * weighted / (1.2 + weighted)) @ idf

        weights = idf.tolist()
        rare_weights = rare_idf.tolist()
        cache, rare_cache = {0: 0.0}, {0: 0.0}
        for row in rows:
            values[row, _COL["local_body_idf_coverage_16"]] = (
                _best_weight(local16[row], weights, cache) / idf_sum
            )
            values[row, _COL["local_body_idf_coverage_64"]] = (
                _best_weight(local64[row], weights, cache) / idf_sum
            )
            values[row, _COL["local_body_rare_idf_coverage_64"]] = (
                _best_weight(local64[row], rare_weights, rare_cache) / rare_sum
            )

    _LOG.info("Built %d lexical features for %d pairs in %.1fs",
              len(_COLUMNS), n, perf_counter() - started)
    return pd.DataFrame(values, index=pairs.index, columns=_COLUMNS)
