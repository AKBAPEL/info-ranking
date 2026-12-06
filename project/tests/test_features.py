import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from vkmarco.features import build_features
from solution import write_submission


class BuildFeaturesTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.corpus = Path(directory.name) / "corpus.tsv"

    def test_preserves_pair_order_and_index(self):
        self.corpus.write_text("D1\t\t\talpha\nD2\t\t\tbeta beta\n", encoding="utf-8")
        pairs = pd.DataFrame(
            [(2, "D2"), (1, "D1"), (1, "D2"), (1, "D2"), (2, "D1")],
            columns=["qid", "did"],
            index=pd.Index([8, 3, 8, 1, 3], name="source_row"),
        )
        result = build_features(self.corpus, {1: "alpha", 2: "beta alpha"}, pairs)

        pd.testing.assert_index_equal(result.index, pairs.index)
        np.testing.assert_array_equal(result["body_coverage"], [0.5, 1, 0, 0, 0.5])
        np.testing.assert_allclose(result["body_log_len"], np.log1p([2, 1, 2, 2, 1]))
        np.testing.assert_array_equal(result.iloc[2], result.iloc[3])
        self.assertTrue(result.dtypes.eq(np.dtype("float32")).all())
        self.assertTrue(np.isfinite(result.to_numpy()).all())

    def test_label_oid_and_extra_columns_do_not_affect_features(self):
        self.corpus.write_text("D1\t\t\talpha\nD2\t\t\tbeta\n", encoding="utf-8")
        queries = {1: "alpha"}
        pairs = pd.DataFrame({"qid": [1, 1], "did": ["D1", "D2"]})
        expected = build_features(self.corpus, queries, pairs)

        for labels, oids in (([3, -1], [-1, 10]), ([-1, 0], [20, -1])):
            with self.subTest(labels=labels, oids=oids):
                annotated = pairs.assign(label=labels, oid=oids, note=["beta", "alpha"])
                pd.testing.assert_frame_equal(build_features(self.corpus, queries, annotated), expected)

    def test_local_windows_and_global_candidate_idf(self):
        positions = [15, 16, 63, 65]
        documents = ["unused\t\t\tbeta gamma\n", "other\thttps://alpha\t\t\n"]
        for pos in positions:
            body = "alpha beta " + "filler " * (pos - 2) + "gamma"
            documents.append(f"D{pos}\t\t\t{body}\n")
        self.corpus.write_text("".join(documents), encoding="utf-8")
        pairs = pd.DataFrame(
            [(1, f"D{pos}") for pos in positions] + [(2, "other"), (1, "D65"), (1, "absent")],
            columns=["qid", "did"],
        )

        with self.assertLogs("vkmarco.features", level="WARNING"):
            result = build_features(self.corpus, {1: "alpha beta gamma", 2: "alpha"}, pairs)

        # Five unique found candidates: alpha appears in all five, beta and
        # gamma in four. The other query's URL counts; the noncandidate does not.
        common = math.log1p(0.5 / 5.5)
        rare = math.log1p(1.5 / 4.5)
        total = common + 2 * rare
        two_rare = 2 * rare / total
        common_and_rare = (common + rare) / total
        np.testing.assert_allclose(result["global_body_idf_coverage"], [1, 1, 1, 1, 0, 1, 0])
        np.testing.assert_allclose(result["global_idf_coverage"], [1, 1, 1, 1, 1, 1, 0])
        np.testing.assert_allclose(
            result["local_body_idf_coverage_16"],
            [1, two_rare, common_and_rare, common_and_rare, 0, common_and_rare, 0],
        )
        np.testing.assert_allclose(
            result["local_body_idf_coverage_64"], [1, 1, 1, common_and_rare, 0, common_and_rare, 0],
        )
        np.testing.assert_allclose(result["global_body_rare_idf_coverage"], [1, 1, 1, 1, 0, 1, 0])
        np.testing.assert_allclose(result["local_body_rare_idf_coverage_64"], [1, 1, 1, 0.5, 0, 0.5, 0])

    def test_corpus_parsing_and_missing_document(self):
        self.corpus.write_text(
            "\ufeffDocumentId\tURL\tTitle\tBody\n"
            "D0007\tmalformed\n"
            "D0007\thttps://example/%61lpha\tAlpha Beta\tALPHA\tbeta\n"
            "D0007\t\t\tunrelated duplicate\n"
            "7\t\t\talpha\n",
            encoding="utf-8",
        )
        pairs = pd.DataFrame({"qid": [1, 1, 1], "did": ["D0007", "missing", 7]})

        with self.assertLogs("vkmarco.features", level="WARNING") as logs:
            result = build_features(self.corpus, {1: "alpha beta"}, pairs)

        self.assertIn("1 malformed corpus rows", "\n".join(logs.output))
        self.assertIn("1/3 candidate documents missing", "\n".join(logs.output))
        np.testing.assert_array_equal(result.iloc[1].to_numpy(), 0)
        np.testing.assert_array_equal(result["body_coverage"], [1, 0, 0.5])
        for column, value in {
            "url_coverage": 0.5,
            "title_ordered_bigram_coverage": 1,
            "body_ordered_bigram_coverage": 1,
            "body_inv_min_gap": 1,
            "body_log_len": math.log1p(2),
        }.items():
            with self.subTest(column=column):
                self.assertAlmostEqual(result.iloc[0][column], value)

    def test_missing_query_is_an_error(self):
        for qid, message in ((9, "No query text for qid 9"), (None, "missing qid")):
            with self.subTest(qid=qid):
                pairs = pd.DataFrame({"qid": [qid], "did": ["D1"]})
                with self.assertRaisesRegex(ValueError, message):
                    build_features(self.corpus, {}, pairs)


class WriteSubmissionTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "submission.csv"

    def test_sorts_object_ids_numerically_and_keeps_positional_scores(self):
        pairs = pd.DataFrame({"oid": [10, 2, 1]}, index=[4, 9, 4])
        write_submission(pairs, np.array([0.75, -1.5, 0.25]), self.output)

        expected = pd.DataFrame({"ObjectId": [1, 2, 10], "Score": [0.25, -1.5, 0.75]})
        pd.testing.assert_frame_equal(pd.read_csv(self.output), expected)

    def test_rejects_nonfinite_or_misshaped_scores_without_writing(self):
        pairs = pd.DataFrame({"oid": [1, 2]})
        for scores in ([0, np.nan], [0, np.inf], [0, -np.inf], [0], [[0], [1]]):
            with self.subTest(scores=scores):
                with self.assertRaisesRegex(ValueError, "one finite score per ObjectId"):
                    write_submission(pairs, np.asarray(scores), self.output)
                self.assertFalse(self.output.exists())

    def test_rejects_duplicate_or_negative_object_ids_without_writing(self):
        for oids in ([5, 5], [5, -1]):
            with self.subTest(oids=oids):
                with self.assertRaisesRegex(ValueError, "Invalid submission ObjectId"):
                    write_submission(pd.DataFrame({"oid": oids}), np.array([0.0, 1.0]), self.output)
                self.assertFalse(self.output.exists())
