"""Public arithmetic and failure checks. No source-record access required."""
import json
import unittest
from check_bundle import REPORT, arithmetic, numeric
from render import payload


class TestBundle(unittest.TestCase):
    def setUp(self):
        self.metrics = json.loads((REPORT/"metrics.json").read_bytes())

    def test_arithmetic(self):
        arithmetic(self.metrics)

    def test_deceptive_count(self):
        self.metrics["data"]["primary"]["O"]["C_wrong"] -= 1
        with self.assertRaises(AssertionError):
            arithmetic(self.metrics)

    def test_invalid_gate(self):
        self.metrics["data"]["gates"]["W"]["pass_all"] = True
        with self.assertRaises(AssertionError):
            arithmetic(self.metrics)

    def test_field_abstention_required(self):
        self.metrics["data"]["site"]["facility"] = 0
        with self.assertRaises(AssertionError):
            arithmetic(self.metrics)

    def test_numeric_only(self):
        self.assertFalse(numeric({"detail":"filename"}))
        self.assertFalse(numeric({"points":[[1,2]]}))
        self.assertTrue(numeric({"count":13,"confirmed":False,"total":None}))

    def test_control_values(self):
        d = payload()
        self.assertEqual(d["summary"], [[2504,0,1212], [1808,0,1092]])
        self.assertEqual(d["factor"], [[1548,1549], [860,0]])
        self.assertEqual(d["chain"][0], [22,20,7,0,0,0])
        self.assertEqual([d[k] for k in ("gain","times","pairIds","ids","seen")],[696,394,61,36,16])
