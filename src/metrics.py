"""Değerlendirme metrikleri ve protokolleri (M2'de uygulanacak).

Kurallar:
- Eşik YALNIZCA validation setinde seçilir, test setinde sadece uygulanır.
- Skilled forgery ve random forgery metrikleri ayrı raporlanır.
- Hem global eşikli EER hem kullanıcı-bazlı eşikli EER hesaplanır.
- Tekrarlı k-referans örneklemesi ile ortalama ± std raporlanır.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EvalSummary:
    """Tek bir değerlendirme koşusunun özet metrikleri."""

    eer_global: float
    eer_per_user: float
    roc_auc: float
    far_at_threshold: float
    frr_at_threshold: float
    threshold_used: float
    forgery_type: str  # "skilled" | "random"
    script_subset: str = "all"  # "all" | "bengali" | "hindi" | "latin"
