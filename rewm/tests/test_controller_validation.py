"""CPU regressions for GC-IDM validation and checkpoint selection."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
import train_gcidm_planner as planner


class ValidationTests(unittest.TestCase):
    @staticmethod
    def metrics(rows, losses):
        pred = [torch.full((n, 6), math.sqrt(loss), dtype=torch.float64)
                for n, loss in zip(rows, losses)]
        return planner.validation_metrics(pred, list(map(torch.zeros_like, pred)), losses)[0]

    def test_unequal_last_batch_reverses_example_order(self):
        a = self.metrics([8192, 8], [0.1, 0.9])
        b = self.metrics([8192, 8], [0.2, 0.2])
        self.assertAlmostEqual(a["sample"], (8192 * 0.1 + 8 * 0.9) / 8200)
        self.assertAlmostEqual(a["legacy"], 0.5)
        self.assertLess(a["sample"], b["sample"])
        self.assertGreater(a["legacy"], b["legacy"])

    def test_equal_batches_and_multidimensional_actions(self):
        for rows, losses in [([8, 8], [0.1, 0.9]), ([3], [0.1])]:
            result = self.metrics(rows, losses)
            self.assertAlmostEqual(result["sample"], result["legacy"])
        pred = [torch.tensor([[1., 2.], [3., 4.]]), torch.tensor([[5., 6.]])]
        metrics, per_dim = planner.validation_metrics(pred, list(map(torch.zeros_like, pred)), [7.5, 30.5])
        self.assertEqual(per_dim, [35 / 3, 56 / 3])
        self.assertAlmostEqual(metrics["sample"], 91 / 6)

    def test_no_invalid_checkpoint(self):
        for loss in (float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                self.metrics([2], [loss])
        with self.assertRaises(ValueError):
            planner.validation_metrics([], [], [])

    def test_tiny_fit_both_selections(self):
        with tempfile.TemporaryDirectory() as root:
            rng = np.random.default_rng(42)
            src = Path(root) / "embeddings.npz"
            np.savez(src, embeddings=rng.normal(size=(101, 8)).astype("f"),
                     actions=rng.normal(size=(101, 2)).astype("f"), episode_ids=np.zeros(101, dtype=int))
            for mode in ("sample", "legacy"):
                out = Path(root) / f"{mode}.pt"
                # Exercise the real dataset and loaders in a single CPU process.
                with patch.object(planner, "DataLoader", side_effect=lambda *args, **kwargs:
                                  torch.utils.data.DataLoader(*args, **dict(kwargs, num_workers=0, pin_memory=False))):
                    planner.train_idm(str(src), str(out), embed_dim=8, hidden_dim=16, n_layers=2,
                                      batch_size=8, epochs=3, device="cpu", validation_reduction=mode)
                h = json.loads(out.with_name(f"{mode}_history.json").read_text())
                self.assertEqual(h["validation_samples"], 10)
                self.assertEqual(h["validation_reduction"], mode)
                self.assertEqual(h["val_loss"], h["val_loss_" + mode])
                self.assertNotEqual(h["val_loss_sample"], h["val_loss_legacy"])
                for pooled, dims in zip(h["val_loss_sample"], h["val_mse_per_dim"]):
                    self.assertAlmostEqual(pooled, sum(dims) / len(dims))
                best = h["val_loss"].index(min(h["val_loss"]))
                checkpoint = torch.load(out, map_location="cpu", weights_only=False)
                self.assertEqual(checkpoint["epoch"], best)
                self.assertEqual(h["best_epoch"], best + 1)
                self.assertEqual(checkpoint["validation_reduction"], mode)
                self.assertEqual(checkpoint["val_loss"], h["val_loss"][best])
                planner.load_idm(str(out), device="cpu")


if __name__ == "__main__":
    unittest.main()
