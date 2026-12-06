"""Cache title and a short body snippet for every candidate document."""

import logging
import pickle
import re
from os import PathLike
from pathlib import Path
from time import perf_counter

import pandas as pd


_LOG = logging.getLogger(__name__)
_DOC_ID = re.compile(rb"\S+")


def build_document_cache(
    corpus_path: str | PathLike[str],
    dids,
    output_path: str | PathLike[str],
    body_words: int = 256,
) -> dict[str, tuple[str, str]]:
    """Scan the corpus once and return/persist candidate title and body snippets."""
    wanted = {}
    for did in dids:
        key = str(did).strip().encode("utf-8")
        if not _DOC_ID.fullmatch(key):
            raise ValueError(f"Invalid DocumentId {did!r}")
        wanted[key] = None

    found = {}
    started = perf_counter()
    with open(corpus_path, "rb", buffering=1024 * 1024) as corpus:
        for line, raw in enumerate(corpus, 1):
            if line % 200_000 == 0:
                _LOG.info("Documents: scanned %d rows, found %d/%d in %.1fs",
                          line, len(found), len(wanted), perf_counter() - started)
            sep = raw.find(b"\t")
            if sep < 0:
                continue
            did = raw[:sep].strip()
            if line == 1:
                did = did.removeprefix(b"\xef\xbb\xbf").strip()
                if did.lower() in (b"documentid", b"did", b"docid", b"id"):
                    continue
            if did not in wanted:
                continue
            fields = raw.split(b"\t", 3)
            if len(fields) != 4:
                continue
            title = fields[2].decode("utf-8", errors="replace").strip()
            body = fields[3].decode("utf-8", errors="replace")
            snippet = " ".join(body.split()[:body_words])
            found[did.decode("utf-8", errors="replace")] = (title, snippet)
            del wanted[did]
            if not wanted:
                break

    if wanted:
        _LOG.warning("Documents: %d candidates missing", len(wanted))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as target:
        pickle.dump(found, target, protocol=5)
    temporary.replace(output)
    _LOG.info("Documents: cached %d documents in %.1fs at %s",
              len(found), perf_counter() - started, output)
    return found


def load_document_cache(path: str | PathLike[str]) -> dict[str, tuple[str, str]]:
    with Path(path).open("rb") as source:
        return pickle.load(source)


if __name__ == "__main__":
    import argparse

    from .dataset import load_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("ir-project-data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/documents.pkl"))
    parser.add_argument("--body-words", type=int, default=256)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    _, pairs = load_dataset(args.data_dir)
    build_document_cache(args.data_dir / "vkmarco-docs.tsv", pairs["did"].unique(),
                         args.output, args.body_words)
