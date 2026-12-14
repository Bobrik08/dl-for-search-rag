import json
import unittest
from unittest.mock import Mock

import numpy as np

from context import split, select, context_ap, evidence, matches, merge
from dataset import OUT, DATA, load
from generate_answer import answer


class RagTests(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(split("a b c d e f g", 4, 1), ["a b c d", "d e f g"])
        self.assertEqual(split(""), [])
        with self.assertRaises(ValueError):
            split("a", 3, 3)

    def test_parent_level_precision(self):
        self.assertEqual(context_ap(["a", "a", "b", "c"], {"a", "c", "d"}), (1+2/3)/3)
        self.assertIsNone(context_ap(["x"], set()))

    def test_one_best_chunk_per_parent(self):
        docs = {"1": "a b c d", "2": "e f"}
        pieces = select(docs, ["1", "2", "1"], np.array([1.,0.]),
                        lambda parts: np.array([[0,1],[1,0],[1,0]]), 2, 0)
        self.assertEqual([x["text"] for x in pieces], ["c d", "e f"])
        self.assertEqual(merge(["a","b"], ["c","b"])[0], "b")
        self.assertEqual(matches(np.eye(2), np.array([[.6,.59]])), [True,False])

    def test_source_and_semantic_checks(self):
        source = [{"text":"Gravity holds water down."}]
        raw = json.dumps(dict(answer="Gravity.", source=1, quote="Gravity holds water down."))
        for last, expected in [("YES",1),("NO",None),("maybe",None)]:
            model = Mock(side_effect=[raw,last])
            self.assertEqual(answer("Why?",source,model)["source"],expected)
        for malformed in ["no json",raw.replace("down.","up."),raw.replace(": 1",": 5")]:
            model = Mock(return_value=malformed)
            self.assertIsNone(answer("Why?",source,model)["source"])
            model.assert_called_once()

    def test_measured_context(self):
        data = load(OUT / "context.json")
        self.assertEqual(set(evidence()), set((DATA/"topics.txt").read_text().split()))
        self.assertEqual(sum(len(x["facts"]) for x in evidence().values()), data["facts"])
        for method in ["Final","Fusion"]:
            rows = [r[method] for r in data["questions"].values()]
            self.assertTrue(all(len(set(r["ids"])) == 5 for r in rows))
            self.assertAlmostEqual(data[method]["recall"],
                                   sum(sum(r["matched"]) for r in rows) / data["facts"])
