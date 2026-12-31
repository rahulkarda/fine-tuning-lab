"""
Unit tests for TrainConfig and training step computation utilities.
"""
import unittest
from src.config import (
    TrainConfig,
    get_effective_batch_size,
    compute_total_training_steps,
    compute_warmup_steps,
)


class TestConfig(unittest.TestCase):
    def test_default_config(self):
        cfg = TrainConfig()
        self.assertEqual(cfg.epochs, 3)
        self.assertTrue(cfg.use_lora)
        self.assertGreater(cfg.max_seq_length, 0)

    def test_effective_batch_size(self):
        cfg = TrainConfig(batch_size=4, grad_accum_steps=8)
        self.assertEqual(get_effective_batch_size(cfg), 32)

    def test_compute_total_training_steps_exact(self):
        cfg = TrainConfig(batch_size=2, grad_accum_steps=4, epochs=2)
        # effective batch size = 8
        # 16 samples -> 2 steps/epoch * 2 epochs = 4 steps
        self.assertEqual(compute_total_training_steps(cfg, num_samples=16), 4)

    def test_compute_total_training_steps_remainder(self):
        cfg = TrainConfig(batch_size=2, grad_accum_steps=4, epochs=3)
        # effective batch size = 8
        # 20 samples -> ceil(20 / 8) = 3 steps/epoch * 3 epochs = 9 steps
        self.assertEqual(compute_total_training_steps(cfg, num_samples=20), 9)

    def test_compute_total_training_steps_zero_samples(self):
        cfg = TrainConfig()
        self.assertEqual(compute_total_training_steps(cfg, num_samples=0), 0)
        self.assertEqual(compute_total_training_steps(cfg, num_samples=-5), 0)

    def test_compute_warmup_steps(self):
        cfg = TrainConfig(warmup_ratio=0.1)
        self.assertEqual(compute_warmup_steps(cfg, 100), 10)
        self.assertEqual(compute_warmup_steps(cfg, 0), 0)
        self.assertEqual(compute_warmup_steps(cfg, -10), 0)

    def test_compute_warmup_steps_zero_ratio(self):
        cfg = TrainConfig(warmup_ratio=0.0)
        self.assertEqual(compute_warmup_steps(cfg, 100), 0)


if __name__ == "__main__":
    unittest.main()
