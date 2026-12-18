"""M4 birim testleri: Shrinkage kalibrasyonu, calibration.json ve SignatureVerifier."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.inference import (
    CalibrationConfig,
    Decision,
    SignatureVerifier,
    compute_calibrated_score,
    select_calibration_for_k,
)


def test_calibrated_score_shrinkage_behavior() -> None:
    # alpha=0 -> sadece d_intra_global ile ölçeklenir
    s0, d0 = compute_calibrated_score(raw_score=0.20, d_intra=0.05, d_intra_global=0.10, alpha=0.0)
    assert d0 == pytest.approx(0.10)
    assert s0 == pytest.approx(2.0)

    # alpha=1 -> tamamen kullanıcının kendi d_intra'sına göre ölçeklenir
    s1, d1 = compute_calibrated_score(raw_score=0.20, d_intra=0.05, d_intra_global=0.10, alpha=1.0)
    assert d1 == pytest.approx(0.05)
    assert s1 == pytest.approx(4.0)


def test_select_calibration_for_k_picks_exact_or_nearest() -> None:
    bundle = {
        "calibrations_by_k": {
            "k=3": CalibrationConfig(0.5, 0.10, 1.8, 1.8, 3).to_dict(),
            "k=5": CalibrationConfig(0.6, 0.10, 1.7, 1.7, 5).to_dict(),
        }
    }
    assert select_calibration_for_k(bundle, 3).k_refs == 3
    assert select_calibration_for_k(bundle, 5).k_refs == 5
    assert select_calibration_for_k(bundle, 4).k_refs in (3, 5)


def test_signature_verifier_runs_on_real_checkpoint_if_present() -> None:
    ckpt = Path("runs/m3_resnet18/best.pt")
    if not ckpt.exists():
        pytest.skip("runs/m3_resnet18/best.pt bulunamadı.")

    cal = Path("runs/m3_resnet18/calibration.json")
    verifier = SignatureVerifier(ckpt, cal if cal.exists() else None, device="cpu")

    # Yapay 3 referans + 1 test görüntüsü
    refs = []
    for i in range(3):
        img = np.full((180, 420), 255, dtype=np.uint8)
        img[70:110, 60 + i * 2 : 360] = 35
        refs.append(img)

    res = verifier.verify(refs, refs[0], return_features=True)
    assert res.decision in (Decision.ACCEPT, Decision.REVIEW, Decision.REJECT)
    assert "raw_score" in res.distances
    assert "ref_1" in res.distances
    assert "features" in res.evidence
    assert "layer3" in res.evidence["features"]
    assert "layer4" in res.evidence["features"]
