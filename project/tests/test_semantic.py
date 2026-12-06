import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.semantic import build_semantic


class BuildSemanticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.corpus = root / "corpus.tsv"
        rows = [
            ("D1", "https://example.ru/a", "Москва сегодня", "Новости Москвы и области"),
            ("D2", "https://example.ru/b", "Спорт", "Футбол и хоккей в Москве"),
            ("D3", "https://example.ru/c", "Погода", "Прогноз погоды в столице"),
        ]
        cls.corpus.write_text("".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")
        cls.queries = {1: "москва погода", 2: "новости"}
        cls.pairs = pd.DataFrame(
            {"qid": [1, 1, 1, 2], "did": ["D1", "D2", "D3", "D1"]}
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_shape_finite_and_metadata_invariance(self):
        result = build_semantic(self.corpus, self.queries, self.pairs, batch_size=4)
        self.assertEqual(result.shape, (4, 6))
        self.assertEqual(result.index.tolist(), [0, 1, 2, 3])
        self.assertTrue(np.isfinite(result.to_numpy()).all())
        self.assertTrue((result["sem_title_body_max_cos"] >= result["sem_title_cos"]).all())

    def test_empty_pairs_returns_schema_without_loading_model(self):
        empty = build_semantic(self.corpus, self.queries, self.pairs.iloc[:0])
        self.assertEqual(empty.shape, (0, 6))
        self.assertEqual(empty.index.tolist(), [])


if __name__ == "__main__":
    unittest.main()
