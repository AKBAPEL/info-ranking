import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from vkmarco.linguistic import build_linguistic


class BuildLinguisticTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.corpus = root / "corpus.tsv"
        rows = [
            ("D1", "https://example.ru/moskva", "Москва сегодня", "Новости Москвы и области"),
            ("D2", "https://example.ru/sport", "Спорт", "Футбол и хоккей в Москве"),
            ("D3", "https://other.ru/moskva", "Погода", "Прогноз погоды в столице"),
        ]
        self.corpus.write_text(
            "".join("\t".join(row) + "\n" for row in rows), encoding="utf-8"
        )
        self.queries = {1: "москва погода", 2: "новости"}
        self.pairs = pd.DataFrame(
            {
                "qid": [1, 1, 1, 2],
                "did": ["D1", "D2", "D3", "D1"],
                "label": [2, 0, 1, 3],
                "oid": [-1, -1, -1, -1],
            }
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_shape_order_and_metadata_invariance(self):
        result = build_linguistic(self.corpus, self.queries, self.pairs)
        self.assertEqual(result.shape, (4, 26))
        self.assertEqual(result.index.tolist(), [0, 1, 2, 3])
        self.assertTrue(np.isfinite(result.to_numpy()).all())
        changed = self.pairs.assign(label=[3, 3, 3, 0], oid=[7, 8, 9, 10])
        again = build_linguistic(self.corpus, self.queries, changed)
        np.testing.assert_array_equal(result.to_numpy(), again.to_numpy())

    def test_stemming_matches_inflected_query_and_ranks_document(self):
        result = build_linguistic(self.corpus, self.queries, self.pairs)
        # The query uses "москва"; D1 and D3 have an exact match while D2 has
        # the inflected form "Москве". The stemmed BM25 signal must be nonzero
        # for all three, which plain token matching would not guarantee.
        self.assertGreater(result.loc[0, "ling_body_stem_bm25"], 0)
        self.assertGreater(result.loc[1, "ling_body_stem_bm25"], 0)
        self.assertGreater(result.loc[2, "ling_body_stem_bm25"], 0)
        self.assertGreater(result.loc[0, "ling_body_stem_idf_coverage"], 0)
        self.assertGreater(
            result.loc[2, "ling_body_stem_idf_coverage"],
            result.loc[0, "ling_body_stem_idf_coverage"],
        )
        self.assertEqual(result.loc[3, "ling_body_stem_coverage"], 1.0)

    def test_missing_document_and_empty_pairs(self):
        pairs = pd.DataFrame({"qid": [1, 2], "did": ["D1", "missing"]})
        result = build_linguistic(self.corpus, self.queries, pairs)
        self.assertTrue(np.isfinite(result.to_numpy()).all())
        self.assertTrue((result.iloc[1] == 0).all())
        empty = build_linguistic(self.corpus, self.queries, pairs.iloc[:0])
        self.assertEqual(empty.shape, (0, 26))
        self.assertEqual(empty.columns.tolist(), result.columns.tolist())


if __name__ == "__main__":
    unittest.main()
