"""Çıkarım, referans merkezi, shrinkage skorlama ve karar sözleşmeleri (M0/M4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Decision(str, Enum):
    """Üç seviyeli karar etiketi.

    Faz 1'de REVIEW bandı boştur (lower_threshold == upper_threshold).
    Faz 2'de belirsiz vakalar insan incelemesine (REVIEW) yönlendirilir.
    """

    ACCEPT = "ACCEPT"
    REVIEW = "REVIEW"
    REJECT = "REJECT"


@dataclass
class CalibrationConfig:
    """Validation setinde kalibre edilip calibration.json'dan okunan parametreler."""

    alpha: float
    d_intra_global: float
    lower_threshold: float
    upper_threshold: float
    k_refs: int
    score_mode: str = "hybrid"


@dataclass
class VerificationResult:
    """Tek bir imza doğrulama işleminin standart çıktısı."""

    score: float
    decision: Decision
    d_intra: float
    distances: dict[str, float]
    evidence: dict[str, Any] = field(default_factory=dict)


def compute_effective_d_intra(d_intra: float, d_intra_global: float, alpha: float) -> float:
    """Küçük k (3 veya 5) için shrinkage uygulayarak gürültülü d_intra'yı dengeler."""
    return alpha * d_intra + (1.0 - alpha) * d_intra_global


def classify_score(score: float, lower_threshold: float, upper_threshold: float) -> Decision:
    """Mesafe/uyumsuzluk skorunu (düşük = daha benzer) karara çevirir.

    Not: lower_threshold == upper_threshold olduğunda (Faz 1) REVIEW bandı boş olur.
    """
    if score <= lower_threshold:
        return Decision.ACCEPT
    if score > upper_threshold:
        return Decision.REJECT
    return Decision.REVIEW
