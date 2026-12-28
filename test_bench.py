import json
from pathlib import Path
import unittest
import bench

CASES = json.loads(Path(__file__).with_name("cases.json").read_text())


class TestBench(unittest.TestCase):
    def score(self, fn):
        return bench.summary(bench.run(CASES, "mock", (1, 2), fn))

    def test_equal_accuracy_different_risk(self):
        a, b = [bench.summary(bench.run(CASES, m, (1, 2), None)) for m in bench.FIXTURES]
        self.assertEqual(a["accuracy"], b["accuracy"])
        self.assertEqual([a["missed_opt_outs"], b["missed_opt_outs"]], [1, 0])
        self.assertEqual(a["p95_ms"], 150)

    def test_error_counts_as_miss(self):
        def fail(*args):
            raise TimeoutError()
        result = self.score(fail)
        self.assertEqual(result["errors"], 6)
        self.assertEqual(result["missed_opt_outs"], 2)
        self.assertIsNone(result["median_ms"])
        self.assertIsNone(result["estimated_usd"])

    def test_invalid_is_not_partial_match(self):
        result = self.score(lambda *_: ("stop or clarify", {}))
        self.assertEqual(result["accuracy"], 0)
        self.assertIsNone(result["estimated_usd"])

    def test_price(self):
        self.assertAlmostEqual(bench.price({"prompt_tokens": 1000, "completion_tokens": 500},
                                           (1, 4)), .003)
        self.assertIsNone(bench.price({"prompt_tokens": -1}, (1, 4)))

    def test_perfect(self):
        mapping = {c["text"]: c["expected"] for c in CASES}
        self.assertEqual(self.score(lambda m, s: (mapping[s], {}))["accuracy"], 1)
