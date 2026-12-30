"""
Unit tests for evaluation loss, perplexity, and bits-per-token metric helpers.
"""
import math
import unittest
from src.eval_loss import (
    compute_perplexity,
    compute_bits_per_token,
    compute_loss_from_perplexity,
    compute_bits_per_token_from_perplexity,
    compute_perplexity_from_bits_per_token,
    compute_loss_from_bits_per_token,
    compute_eval_metrics,
    compare_eval_metrics,
)


class TestEvalLoss(unittest.TestCase):
    def test_compute_perplexity(self):
        self.assertAlmostEqual(compute_perplexity(0.0), 1.0)
        self.assertAlmostEqual(compute_perplexity(math.log(5.0)), 5.0, places=5)

    def test_compute_bits_per_token(self):
        self.assertAlmostEqual(compute_bits_per_token(0.0), 0.0)
        self.assertAlmostEqual(compute_bits_per_token(math.log(2.0)), 1.0, places=5)

    def test_conversions_roundtrip(self):
        loss = 1.75
        ppl = compute_perplexity(loss)
        self.assertAlmostEqual(compute_loss_from_perplexity(ppl), loss, places=5)

        bpt = compute_bits_per_token(loss)
        self.assertAlmostEqual(compute_loss_from_bits_per_token(bpt), loss, places=5)
        self.assertAlmostEqual(compute_bits_per_token_from_perplexity(ppl), bpt, places=5)
        self.assertAlmostEqual(compute_perplexity_from_bits_per_token(bpt), ppl, places=5)

    def test_compute_eval_metrics(self):
        metrics = compute_eval_metrics(1.5)
        self.assertIn("eval_loss", metrics)
        self.assertIn("perplexity", metrics)
        self.assertIn("bits_per_token", metrics)
        self.assertEqual(metrics["eval_loss"], 1.5)
        self.assertAlmostEqual(metrics["perplexity"], math.exp(1.5), places=5)

    def test_compare_eval_metrics(self):
        res = compare_eval_metrics(base_loss=2.0, tuned_loss=1.5)
        self.assertAlmostEqual(res["base_loss"], 2.0)
        self.assertAlmostEqual(res["tuned_loss"], 1.5)
        self.assertAlmostEqual(res["loss_delta"], 0.5)
        self.assertGreater(res["perplexity_reduction_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
