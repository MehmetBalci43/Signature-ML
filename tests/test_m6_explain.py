"""M6 birim testleri: Görsel açıklanabilirlik (ECC + layer3/layer4 heatmap + kutular)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.explain import ExplanationResult, align_test_to_reference, explain
from src.inference import Decision, SignatureVerifier, VerificationResult


def test_align_test_to_reference_returns_valid_shape() -> None:
    ref = np.full((128, 256), 255, dtype=np.uint8)
    ref[45:80, 50:200] = 30
    test = np.full((128, 256), 255, dtype=np.uint8)
    test[47:82, 53:203] = 30

    aligned, _ = align_test_to_reference(ref, test)
    assert aligned.shape == (128, 256)
    assert aligned.dtype == np.uint8


def test_explain_produces_heatmap_overlays_and_regions() -> None:
    ref = np.full((128, 256), 255, dtype=np.uint8)
    ref[50:80, 40:210] = 35

    # Test imzasında sağ üstte fazladan sahte bir vuruş olsun
    test = ref.copy()
    test[20:48, 170:225] = 20

    dummy_result = VerificationResult(
        score=1.6,
        decision=Decision.REJECT,
        d_intra=0.12,
        distances={"to_centroid": 0.25, "ref_1": 0.25, "ref_2": 0.26, "ref_3": 0.27},
        evidence={"ref_preprocessed": [ref, ref, ref], "test_preprocessed": test},
    )

    exp = explain([ref, ref, ref], test, dummy_result, max_regions=3)
    assert isinstance(exp, ExplanationResult)
    assert exp.heatmap is not None and exp.heatmap.shape == (128, 256)
    assert exp.overlay_rgb is not None and exp.overlay_rgb.shape == (128, 256, 3)
    assert exp.alignment_overlay_rgb is not None and exp.alignment_overlay_rgb.shape == (128, 256, 3)
    assert len(exp.suspicious_regions) >= 1


def test_explain_end_to_end_with_real_checkpoint_if_present() -> None:
    ckpt = Path("runs/m3_resnet18/best.pt")
    if not ckpt.exists():
        pytest.skip("runs/m3_resnet18/best.pt bulunamadı.")

    cal = Path("runs/calibration.json")
    verifier = SignatureVerifier(ckpt, cal if cal.exists() else None, device="cpu")

    ref = np.full((160, 360), 255, dtype=np.uint8)
    ref[60:95, 50:310] = 30
    test = ref.copy()
    test[25:55, 220:300] = 20

    res = verifier.verify([ref, ref, ref], test, return_features=True)
    exp = explain([ref, ref, ref], test, res)
    assert exp.overlay_rgb is not None
    assert exp.heatmap is not None
    assert float(exp.heatmap.max()) <= 1.0 + 1e-5
