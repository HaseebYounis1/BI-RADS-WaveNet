"""Unit test suite for BI-RADS-WaveNet architecture, homomorphic Haar wavelet despeckler,
anisotropic BI-RADS morphological attention, and Rényi-Beta evidential calibration.
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import (
    BIRADSDenseWaveBranch,
    BIRADSMorphAttention,
    BIRADSWaveBackbone,
    GeMPool2d,
    HomomorphicWaveletDespeckler,
)
from losses_and_calibration import (
    AsymmetricRenyiEvidentialLoss,
    compute_beta_evidential_uncertainty,
    compute_ece_and_brier,
    evaluate_oncology_predictions,
    fit_temperature_and_threshold,
)


class TestBIRADSWaveNet(unittest.TestCase):
    def test_homomorphic_wavelet_despeckler_exact_shapes(self):
        desp = HomomorphicWaveletDespeckler()
        x_01 = torch.rand(2, 3, 224, 224)
        x_rec, sub = desp.decompose_and_reconstruct(x_01)
        self.assertEqual(x_rec.shape, (2, 3, 224, 224))
        self.assertEqual(sub["LL"].shape, (2, 1, 112, 112))
        self.assertEqual(sub["LH"].shape, (2, 1, 112, 112))
        self.assertEqual(sub["HL"].shape, (2, 1, 112, 112))
        self.assertEqual(sub["HH_denoised"].shape, (2, 1, 112, 112))
        self.assertTrue(torch.all((x_rec >= 0.0) & (x_rec <= 1.0)))

    def test_birads_morph_attention_and_gem(self):
        attn = BIRADSMorphAttention(channels=64, reduction=4)
        f = torch.randn(2, 64, 14, 14)
        out, amap = attn.forward_with_maps(f)
        self.assertEqual(out.shape, (2, 64, 14, 14))
        self.assertEqual(amap.shape, (2, 64, 14, 14))

        gem = GeMPool2d(p=3.0)
        pooled = gem(torch.rand(2, 64, 14, 14) + 0.1)
        self.assertEqual(pooled.shape, (2, 64))

    def test_birads_wave_backbone_forward(self):
        model = BIRADSWaveBackbone(num_classes=2, pretrained=False)
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            logits, emb, f4, amap = model.forward_all(x)
        self.assertEqual(logits.shape, (2, 2))
        self.assertEqual(emb.shape, (2, 512))
        self.assertEqual(f4.shape[1], 1024)
        self.assertEqual(amap.shape[1], 1024)

    def test_asymmetric_renyi_evidential_loss_and_metrics(self):
        loss_fn = AsymmetricRenyiEvidentialLoss(class_counts=[399, 147])
        logits = torch.randn(6, 2, requires_grad=True)
        targets = torch.tensor([0, 1, 0, 1, 0, 0], dtype=torch.long)
        loss = loss_fn(logits, targets, epoch_ratio=0.5)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.item()), 0.0)

        rng = np.random.default_rng(42)
        val_lg = rng.standard_normal((50, 2))
        val_y = rng.integers(0, 2, size=50)
        temp, thr = fit_temperature_and_threshold(val_lg, val_y)
        self.assertGreater(temp, 0.0)
        self.assertTrue(0.30 <= thr <= 0.70)

        ev = evaluate_oncology_predictions(val_lg, val_y, temp=temp, decision_threshold=thr)
        self.assertIn("auc", ev)
        self.assertIn("ece", ev)
        self.assertIn("aurc", ev)

    def test_committed_audit_and_benchmark_artifacts(self):
        audit_path = ROOT / "data" / "provenance_and_leakage_audit.json"
        summary_path = ROOT / "results" / "benchmark_summary.json"
        self.assertTrue(audit_path.exists())
        self.assertTrue(summary_path.exists())

        with open(audit_path, "r", encoding="utf-8") as f:
            audit = json.load(f)
        self.assertEqual(audit["total_images"], 780)
        self.assertEqual(audit["split_counts"]["test_official"], 156)
        self.assertEqual(audit["split_counts"]["test_cluster_disjoint"], 93)

        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        prop = summary["benchmark_models"]["BI-RADS-WaveNet (Proposed SOTA)"]
        self.assertGreater(prop["auc"], 0.9409)


if __name__ == "__main__":
    unittest.main()
