import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import pandas as pd

from vkmarco.dataset import load_dataset, make_split, ndcg_per_query


def candidates(rows):
    return pd.DataFrame(rows, columns=["qid", "did", "label", "oid"])


class LoadDatasetTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.write("vkmarco-doctrain-queries.tsv", "10\tquery\twith tab\n1\ttext \n")
        self.write("vkmarco-doceval-queries.tsv", "2\t\u043f\u043e\u0438\u0441\u043a\n")
        self.write("vkmarco-doctrain-qrels.tsv", "10 0 D1 3\n1  0 D2 0\n1\t0\t001\t2\n")
        self.write("objects.csv", "ObjectId,QueryId,DocumentId\n12,2,D0\n3,2,D2\n")

    def write(self, name, content):
        (self.root / name).write_text(content, encoding="utf-8")

    def test_schema_sorting_and_sentinels(self):
        queries, pairs = load_dataset(self.root)
        self.assertEqual(queries, {1: "text ", 2: "\u043f\u043e\u0438\u0441\u043a", 10: "query\twith tab"})
        expected = candidates([
            (1, "001", 2, -1), (1, "D2", 0, -1),
            (2, "D2", -1, 3), (2, "D0", -1, 12), (10, "D1", 3, -1),
        ])
        pd.testing.assert_frame_equal(pairs, expected)

    def test_query_id_overlap_is_rejected(self):
        self.write("vkmarco-doceval-queries.tsv", "1\tdifferent text\n2\ttest\n")
        with self.assertRaisesRegex(ValueError, "Train/test QueryId overlap"):
            load_dataset(self.root)

    def test_candidate_cannot_reference_the_other_query_file(self):
        self.write("objects.csv", "ObjectId,QueryId,DocumentId\n3,1,D2\n")
        with self.assertRaisesRegex(ValueError, "non-test QueryId 1"):
            load_dataset(self.root)

    def test_duplicate_candidate_pair_is_rejected(self):
        self.write("objects.csv", "ObjectId,QueryId,DocumentId\n12,2,D0\n3,2,D0\n")
        with self.assertRaisesRegex(ValueError, "Duplicate .* candidate pair"):
            load_dataset(self.root)


class SplitTest(unittest.TestCase):
    def test_reproducibility_and_normalized_groups(self):
        queries = {qid: f"query {qid}" for qid in range(102)}
        queries.update({0: "  \uff26OO\tBar ", 1: "foo bar", 100: "FOO BAR"})
        pairs = candidates([(qid, "D0", 0, -1) for qid in range(100)] + [(100, "D0", -1, 1)])
        split = make_split(queries, pairs)
        self.assertEqual(split, make_split(dict(reversed(list(queries.items()))), pairs.iloc[::-1]))
        self.assertNotEqual(split, make_split(queries, pairs, seed=7))
        self.assertEqual(set(split), set(range(100)))
        self.assertEqual(split[0], split[1])
        for name, target in {"train": 80, "dev": 10, "holdout": 10}.items():
            self.assertLessEqual(abs(Counter(split.values())[name] - target), 1)

    def test_no_labeled_queries(self):
        self.assertEqual(make_split({7: "test"}, candidates([(7, "D0", -1, 4)])), {})


class NdcgTest(unittest.TestCase):
    def test_ties_exponential_gain_and_zero_idcg(self):
        pairs = candidates([
            (5, "A", 3, 10), (5, "Z", 1, 2),  # Numeric ObjectId, not DocumentId.
            (2, "Z", 3, -1), (2, "A", 1, -1),  # DocumentId fallback.
            (9, "D0", 0, -1), (7, "D0", -1, 3),
        ])
        discount = math.log2(3)
        tied = (1 + 7 / discount) / (7 + 1 / discount)
        actual = ndcg_per_query(pairs, [1, 1, 1, 1, 1, float("nan")])
        expected = pd.Series([tied, tied, 0.0], index=pd.Index([2, 5, 9], name="qid"))
        pd.testing.assert_series_equal(actual, expected)

    def test_cutoff_descending_order_and_positional_scores(self):
        pairs = candidates([(1, f"D{i:02}", int(i == 0), -1) for i in range(11)]).iloc[::-1]
        # Opposite index order: the metric uses the supplied row order, not Series index.
        scores = pd.Series(range(11))
        self.assertAlmostEqual(ndcg_per_query(pairs, scores).loc[1], 1.0)
        self.assertEqual(ndcg_per_query(pairs, -scores).loc[1], 0.0)

    def test_empty_result_and_invalid_scores(self):
        actual = ndcg_per_query(candidates([(7, "D0", -1, 4)]), [0])
        self.assertTrue(actual.empty)
        self.assertEqual(actual.index.name, "qid")
        labeled = candidates([(1, "D0", 0, -1)])
        with self.assertRaisesRegex(ValueError, "one score"):
            ndcg_per_query(labeled, [])
        with self.assertRaisesRegex(ValueError, "finite"):
            ndcg_per_query(labeled, [float("inf")])
