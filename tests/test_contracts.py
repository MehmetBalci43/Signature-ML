"""M0 mimari ve arayüz sözleşmesi testleri."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from src.explain import explain
from src.inference import (
    Decision,
    VerificationResult,
    classify_score,
    compute_effective_d_intra,
)
from src.preprocess import Preprocessor


@dataclass
class _DummyStep:
    name: str
    factor: int

    def get_params(self) -> dict[str, Any]:
        return {"factor": self.factor}

    def __call__(self, img: Any, meta: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        meta[self.name] = self.factor
        return img * self.factor, meta


def test_preprocessor_runs_steps_and_hash_changes_with_params() -> None:
    p1 = Preprocessor([_DummyStep("scale", 2)])
    p2 = Preprocessor([_DummyStep("scale", 3)])

    out, meta = p1(5)
    assert out == 10
    assert meta == {"scale": 2}
    assert p1.config_hash() != p2.config_hash()


def test_decision_three_way_and_phase1_empty_review_band() -> None:
    # Faz 1: alt eşik == üst eşik -> REVIEW bandı boş
    assert classify_score(0.15, 0.25, 0.25) == Decision.ACCEPT
    assert classify_score(0.25, 0.25, 0.25) == Decision.ACCEPT
    assert classify_score(0.26, 0.25, 0.25) == Decision.REJECT

    # Faz 2: REVIEW bandı aktif
    assert classify_score(0.30, 0.20, 0.40) == Decision.REVIEW


def test_shrinkage_computation() -> None:
    eff = compute_effective_d_intra(d_intra=0.10, d_intra_global=0.30, alpha=0.5)
    assert eff == pytest.approx(0.20)


def test_explain_contract_returns_explanation_result() -> None:
    import numpy as np

    dummy_img = np.full((128, 256), 255, dtype=np.uint8)
    dummy_img[50:80, 60:190] = 40
    dummy_result = VerificationResult(
        score=0.2,
        decision=Decision.ACCEPT,
        d_intra=0.1,
        distances={"to_centroid": 0.2, "ref_1": 0.2},
        evidence={"ref_preprocessed": [dummy_img], "test_preprocessed": dummy_img},
    )
    out = explain([dummy_img], dummy_img, dummy_result)
    assert out.heatmap is not None
    assert out.overlay_rgb is not None
