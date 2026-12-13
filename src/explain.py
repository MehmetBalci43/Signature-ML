"""Faz 2 görsel açıklanabilirlik (Explainability) arayüz sözleşmesi.

Hedef (Faz 2):
- Test imzasını referans imzayla ECC hizalama (alignment)
- SignatureEncoder(return_features=True) ile layer3/layer4 özellik haritalarından
  bölgesel fark haritası (heatmap) üretme
- Arayüzde imzanın hangi bölgesinin şüpheli/tutarsız bulunduğunu görsel olarak işaretleme

ÖNEMLİ UYARI: Bu harita sezgisel karar destek amaçlıdır, adli/bilirkişi kanıtı değildir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.inference import VerificationResult


@dataclass
class ExplanationResult:
    """Görsel açıklanabilirlik çıktısı (Faz 2)."""

    heatmap: Any | None = None
    aligned_test: Any | None = None
    suspicious_regions: list[dict[str, Any]] | None = None
    notes: str = "Karar destek amaçlı görsel ipucu; bilirkişi incelemesinin yerine geçmez."


def explain(
    ref_imgs: list[Any],
    test_img: Any,
    result: VerificationResult,
) -> ExplanationResult:
    """İmza üzerindeki tutarsız/şüpheli bölgeleri görsel olarak işaretler (Faz 2)."""
    raise NotImplementedError("Görsel açıklanabilirlik (explain) Faz 2'de uygulanacaktır.")
