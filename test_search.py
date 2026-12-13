import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import run
from metrics import metrics, paired_test
from run import judgments, save
from search import BM25, OUTPUT, dense, queries, rrf, split_text


class SearchTests(unittest.TestCase):
    def test_bm25(self):
        rows = [dict(name="", ingredients="", text=s) for s in ["мёд мёд", "мед лук", "лук"]]
        index = BM25(rows)
        self.assertEqual(index.search("Мёд, мед!"), [0, 1])
        self.assertEqual(index.search("сыр"), [])

    def test_fusion(self):
        self.assertEqual(rrf([1, 2], [3, 2]), [2, 1, 3])

    def test_unique_recipes(self):
        ids, best = dense(np.array([0.6, 0.9, 0.4]), [2, 2, 0])
        self.assertEqual(ids, [2, 0])
        self.assertEqual(best, {2: 1, 0: 2})

    def test_overlap(self):
        self.assertEqual(split_text("abc def ghi", 7, 3), ["abc def", "def ghi"])
        self.assertEqual(split_text("", 7, 3), [])

    def test_metrics(self):
        grades = {1: 2, 2: 1, 3: 0}
        ndcg, ap, rr = metrics([3, 1], grades)
        self.assertAlmostEqual(ndcg, (3 / math.log2(3)) / (3 + 1 / math.log2(3)))
        self.assertEqual((ap, rr), (0.25, 0.5))
        self.assertEqual(metrics([], {}), (0, 0, 0))
        self.assertEqual(paired_test([0, 0]), 1.0)

    def test_cp2_accepts_bm25_labels_before_full_pool(self):
        baseline = {"q01": [1, 2]}
        full_pool = {"q01": [1, 2, 3]}
        with TemporaryDirectory() as directory:
            data = Path(directory)
            save(data / "human.json", {"q01": {1: 0, 2: 2}})
            save(data / "draft.json", {"q01": {1: 2, 2: 0, 3: 0}})
            with patch.object(run, "DATA", data):
                self.assertEqual(judgments(baseline), ({"q01": {1: 0, 2: 2}}, True))
                self.assertFalse(judgments(full_pool)[1])

    def test_pool(self):
        pool = json.loads((OUTPUT / "pool.json").read_text())
        runs = json.loads((OUTPUT / "runs.json").read_text())
        grades, _ = judgments(pool)
        for q in queries():
            k = q["id"]
            expected = {int(q["doc"])}
            for top in runs[k].values():
                self.assertEqual(len(top), 10)
                self.assertEqual(len(set(top)), 10)
                expected.update(top)
            self.assertCountEqual(pool[k], expected)
            self.assertEqual(set(grades[k]), expected)
