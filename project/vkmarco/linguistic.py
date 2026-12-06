"""Complementary Russian lexical features for the VK MARCO reranker.

Dependencies: numpy, pandas, and Snowball (PyStemmer or system libstemmer).
No models, downloads, or NLTK data are used. For a shared unlabeled IDF
estimate, pass the same combined candidate pool for all splits in one call.
"""

import ctypes
import ctypes.util
import logging
import re
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from os import PathLike
from time import perf_counter
from unicodedata import normalize
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd


_LOG = logging.getLogger(__name__)
_WORD = re.compile(r"[^\W_]+")
_RUSSIAN = re.compile(r"[\u0430-\u044f]+\Z")
_DOC_ID = re.compile(rb"\S+")
_URL_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*://", re.IGNORECASE)
_FIELDS = ("url", "title", "body")
_LEAD = 128
_BODY_PROXIMITY = 512
_COLUMNS = tuple(
    f"ling_{field}_{suffix}" for suffix in ("stem_bm25", "stem_coverage", "stem_idf_coverage")
    for field in _FIELDS
) + tuple("ling_" + name for name in (
    "title_stem_inv_span", "body512_stem_inv_span", "body128_stem_coverage",
    "body128_exact_coverage", "body512_stem_first_hit", "title_exact_equal",
    "title_exact_phrase", "title_stem_phrase", "url_exact_coverage",
    "url_path_exact_phrase", "host_exact_coverage", "host_translit_coverage",
    "path_translit_coverage", "domain_compact_match", "url_exact_address",
    "url_is_root", "url_log_path_depth",
))

# Two common renderings for Russian names in Latin-script URLs. Transliteration
# is used only for matching whole URL tokens or a compact domain label.
_CYRILLIC = "\u0430\u0431\u0432\u0433\u0434\u0435\u0436\u0437\u0438\u0439\u043a\u043b\u043c\u043d\u043e\u043f\u0440\u0441\u0442\u0443\u0444\u0445\u0446\u0447\u0448\u0449\u044a\u044b\u044c\u044d\u044e\u044f"
_TRANSLIT = str.maketrans(dict(zip(_CYRILLIC, (
    "a", "b", "v", "g", "d", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p",
    "r", "s", "t", "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya",
))))
_TRANSLIT_ALT = _TRANSLIT | str.maketrans({"\u0439": "i", "\u0445": "h", "\u0446": "c"})
_COMMON_SUFFIXES = {"co.uk", "org.uk", "com.ua", "net.ua", "com.ru", "net.ru", "org.ru",
                    "com.by", "com.kz", "com.au", "com.tr"}


def _tokens(text):
    return _WORD.findall(normalize("NFC", text.casefold()).replace("\u0451", "\u0435"))


@contextmanager
def _russian_stemmer():
    try:
        from Stemmer import Stemmer  # PyStemmer
    except ModuleNotFoundError as exc:
        if exc.name != "Stemmer":
            raise
    else:
        engine = Stemmer("russian")
        yield engine.stemWord
        return

    soname = ctypes.util.find_library("stemmer")
    if not soname:
        raise ImportError("Russian Snowball needs PyStemmer (pip install PyStemmer) "
                          "or system libstemmer (e.g. apt install libstemmer0d)")
    lib = ctypes.CDLL(soname)
    lib.sb_stemmer_new.argtypes = (ctypes.c_char_p, ctypes.c_char_p)
    lib.sb_stemmer_new.restype = ctypes.c_void_p
    lib.sb_stemmer_stem.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int)
    lib.sb_stemmer_stem.restype = ctypes.c_char_p
    lib.sb_stemmer_delete.argtypes = (ctypes.c_void_p,)
    lib.sb_stemmer_delete.restype = None
    handle = lib.sb_stemmer_new(b"russian", b"UTF_8")
    if not handle:
        raise RuntimeError("Could not initialize Russian Snowball")

    def stem(word):
        encoded = word.encode("utf-8")
        result = lib.sb_stemmer_stem(handle, encoded, len(encoded))
        if result is None:
            raise MemoryError("Russian Snowball stemming failed")
        return result.decode("utf-8")

    try:
        yield stem
    finally:
        lib.sb_stemmer_delete(handle)


def _latin_forms(word):
    return {word.translate(_TRANSLIT), word.translate(_TRANSLIT_ALT)} - {""}


def _latin_vocabulary(words):
    forms = set(words)
    for word in words:
        if not word.isascii():
            forms.update(_latin_forms(word))
    return forms


def _address(text):
    """Canonical host and decoded path; ignore query keys, fragments and ports."""
    text = text.strip()
    try:
        url = urlsplit(text if text.startswith("//") or _URL_SCHEME.match(text) else "//" + text)
        host = url.hostname or ""
    except ValueError:
        return "", ""
    host = host.rstrip(".").removeprefix("www.")
    if "xn--" in host:
        try:
            host = host.encode("ascii").decode("idna")
        except UnicodeError:
            pass
    return normalize("NFC", host), normalize("NFC", unquote(url.path)).rstrip("/")


def _url_spec(text):
    host, path = _address(text)
    labels = host.split(".") if host else []
    # This is deliberately not a public-suffix lookup; unknown suffixes are
    # treated as one label. Do not feed any literal host or suffix to the model.
    suffix = 2 if ".".join(labels[-2:]) in _COMMON_SUFFIXES else 1
    content = labels[:-suffix] if len(labels) > suffix else labels
    domain = "".join(_tokens(content[-1])) if content else ""
    host_words = set(_tokens(".".join(content)))
    path_words = _tokens(path)
    return (host, path, host_words, path_words, _latin_vocabulary(host_words),
            _latin_vocabulary(set(path_words)), _latin_vocabulary({domain}) if domain else set(),
            sum(bool(segment) for segment in path.split("/")))


def _phrase(words):
    # Padding makes substring tests token-boundary aware.
    return " " + " ".join(words) + " "


def _proximity(words, terms):
    """Inverse shortest span covering all present query stems, plus first hit."""
    events = [(pos, word) for pos, word in enumerate(words) if word in terms]
    if not events:
        return 0.0, 0.0
    first_hit = 1.0 / (1 + events[0][0])
    wanted = len({word for _, word in events})
    if wanted < 2:
        return 0.0, first_hit
    counts = {}
    left = 0
    best = len(words)
    for end, word in events:
        counts[word] = counts.get(word, 0) + 1
        while len(counts) == wanted:
            start, oldest = events[left]
            best = min(best, end - start + 1)
            if best == wanted:
                return 1.0 / best, first_hit
            counts[oldest] -= 1
            if not counts[oldest]:
                del counts[oldest]
            left += 1
    return 1.0 / best, first_hit


def _query_spec(text, stem):
    words = _tokens(text)
    stems = list(map(stem, words))
    unique = tuple(dict.fromkeys(stems))
    exact = set(words)
    address = ("", "")
    text = text.strip()
    if "." in text and not any(map(str.isspace, text)):
        address = _address(text)
    compact = "".join(words)
    return (unique, set(unique), exact, _phrase(words), _phrase(stems),
            tuple(_latin_vocabulary({word}) for word in exact),
            _latin_vocabulary({compact}) if compact else set(), address)


def _structure(spec, url, title, title_stems, body_lead, body_stems):
    _, terms, exact, phrase, stem_phrase, latin, compact, address = spec
    host, path, host_words, path_words, host_latin, path_latin, domain, depth = url
    title_span, _ = _proximity(title_stems, terms) if len(terms) > 1 else (0.0, 0.0)
    body_span, first = _proximity(body_stems, terms)
    title_text = _phrase(title)
    n_exact = len(exact)
    return (
        title_span, body_span, len(terms.intersection(body_stems[:_LEAD])) / len(terms),
        len(exact.intersection(body_lead)) / n_exact, first, phrase == title_text,
        phrase in title_text, stem_phrase in _phrase(stem or "_" for stem in title_stems),
        len(exact & (host_words | set(path_words))) / n_exact, phrase in _phrase(path_words),
        len(exact & host_words) / n_exact, sum(not forms.isdisjoint(host_latin) for forms in latin) / n_exact,
        sum(not forms.isdisjoint(path_latin) for forms in latin) / n_exact, bool(compact & domain),
        bool(host) and address == (host, path), bool(host) and depth == 0, np.log1p(depth),
    )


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


def _scan(corpus_path, heads, next_row, codes, specs, stem, vocab, offsets, tf, lengths, values):
    dfs = tuple(Counter() for _ in _FIELDS)
    sums = [0, 0, 0]
    found = 0
    started = perf_counter()
    with open(corpus_path, "rb", buffering=1024 * 1024) as corpus:
        for line, raw in enumerate(corpus, 1):
            if line % 200_000 == 0:
                _LOG.info("Linguistic: scanned %d rows, found %d documents in %.1fs",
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
            url, title, body = (field.decode("utf-8", errors="replace") for field in fields[1:])
            url = _url_spec(url)
            url_words = _tokens(url[0]) + url[3]
            title, body = _tokens(title), _tokens(body)
            title_stems = list(map(stem, title))
            body_stems = list(map(stem, body[:_BODY_PROXIMITY]))
            # Keep only stems that can ever match a query term. Otherwise the
            # document-frequency maps retain the full corpus vocabulary.
            counts = (Counter(filter(vocab.__contains__, map(stem, url_words))),
                      Counter(filter(vocab.__contains__, title_stems)),
                      Counter(filter(vocab.__contains__, body_stems)))
            counts[2].update(filter(vocab.__contains__, map(stem, body[_BODY_PROXIMITY:])))
            lens = (len(url_words), len(title), len(body))
            for f, (df, count) in enumerate(zip(dfs, counts)):
                df.update(count.keys())
                sums[f] += lens[f]

            lead = body[:_LEAD]
            by_query = {}
            while row >= 0:
                code = codes[row]
                start, stop = offsets[row:row + 2]
                if stop > start:
                    origin = by_query.get(code)
                    if origin is None:
                        terms = specs[code][0]
                        tf[start:stop] = list(zip(*(map(count.get, terms, (0,) * len(terms))
                                                    for count in counts)))
                        values[row, 9:] = _structure(specs[code], url, title, title_stems,
                                                     lead, body_stems)
                        by_query[code] = row
                    else:
                        tf[start:stop] = tf[offsets[origin]:offsets[origin + 1]]
                        values[row, 9:] = values[origin, 9:]
                    lengths[row] = lens
                row = int(next_row[row])
            found += 1
            if not heads:
                break
    if heads:
        _LOG.warning("Linguistic: %d candidate documents missing; their features are zero", len(heads))
    return found, dfs, sums


def build_linguistic(
    corpus_path: str | PathLike[str], queries: dict[int, str], pairs: pd.DataFrame,
) -> pd.DataFrame:
    """Return 26 float32 features in exactly the input row order and index.

    Only qid and did are read from pairs. Unknown queries are errors. Missing
    docs and tokenless queries get zeros; the first valid duplicate TSV row
    wins. Use the same candidate pool, corpus and Snowball version to reproduce
    values. Whole-field BM25 (k1=1.2) and IDF use unique found candidate docs,
    with separate DF and average length per field. Proximity is over the full
    title and first 512 body tokens; the early-coverage window is 128 tokens.
    """
    n = len(pairs)
    values = np.zeros((n, len(_COLUMNS)), dtype=np.float32)
    if not n:
        return pd.DataFrame(values, index=pairs.index, columns=_COLUMNS)

    started = perf_counter()
    codes, qids = pd.factorize(pairs["qid"], sort=False)
    if (codes < 0).any():
        raise ValueError("pairs contains a missing qid")
    for qid in qids:
        if qid not in queries:
            raise ValueError(f"No query text for qid {qid!r}")
    heads, next_row = _candidate_index(pairs)
    _LOG.info("Linguistic: %d pairs, %d unique candidate documents", n, len(heads))

    with _russian_stemmer() as russian:
        @lru_cache(maxsize=65_536)
        def stem(word):
            return russian(word) if _RUSSIAN.fullmatch(word) else word

        specs = [_query_spec(queries[qid], stem) for qid in qids]
        vocab = {term for spec in specs for term in spec[0]}

        @lru_cache(maxsize=262_144)
        def candidate_stem(word):
            term = stem(word)
            return term if term in vocab else None

        sizes = np.array([len(spec[0]) for spec in specs], dtype=np.intp)
        offsets = np.empty(n + 1, dtype=np.intp)
        offsets[0] = 0
        np.cumsum(sizes[codes], out=offsets[1:])
        tf = np.zeros((offsets[-1], 3), dtype=np.int32)
        lengths = np.zeros((n, 3), dtype=np.int32)
        found, dfs, sums = _scan(corpus_path, heads, next_row, codes, specs, candidate_stem,
                                vocab, offsets, tf, lengths, values)

    avg = np.asarray(sums, dtype=np.float64) / max(found, 1)
    avg[avg == 0] = 1.0
    b = np.array([0.30, 0.45, 0.75])
    order = np.argsort(codes, kind="stable")
    ends = np.r_[0, np.cumsum(np.bincount(codes))]
    for code, spec in enumerate(specs):
        terms = spec[0]
        if not terms:
            continue
        rows = order[ends[code]:ends[code + 1]]
        df = np.array([[freq[term] for freq in dfs] for term in terms], dtype=np.float64)
        idf = np.log1p((found - df + 0.5) / (df + 0.5))
        counts = tf[offsets[rows, None] + np.arange(len(terms))]
        norm = 1.2 * (1 - b + b * lengths[rows] / avg)
        hits = counts > 0
        values[rows, :3] = (idf * (2.2 * counts / (counts + norm[:, None, :]))).sum(axis=1)
        values[rows, 3:6] = hits.mean(axis=1)
        values[rows, 6:9] = (hits * idf).sum(axis=1) / idf.sum(axis=0)

    _LOG.info("Linguistic: built %d features for %d pairs in %.1fs",
              len(_COLUMNS), n, perf_counter() - started)
    return pd.DataFrame(values, index=pairs.index, columns=_COLUMNS)
