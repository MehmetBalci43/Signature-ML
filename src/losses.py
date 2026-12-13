"""Metric learning kayıp fonksiyonları (M3'te uygulanacak).

Desteklenecek seçenekler (config üzerinden seçilebilir):
- BatchSemiHardTripletLoss (varsayılan)
- CosineContrastiveLoss
"""

from __future__ import annotations


class BatchSemiHardTripletLoss:
    """P×K+M batch üzerinde semi-hard negative mining ile triplet loss (M3)."""

    def __init__(self, margin: float = 0.2) -> None:
        self.margin = margin

    def __call__(self, embeddings, writer_ids, is_genuine):
        raise NotImplementedError("BatchSemiHardTripletLoss M3 milestone'unda uygulanacaktır.")


class CosineContrastiveLoss:
    """Kosinüs mesafesi tabanlı contrastive loss (M3)."""

    def __init__(self, margin: float = 0.5) -> None:
        self.margin = margin

    def __call__(self, embeddings, writer_ids, is_genuine):
        raise NotImplementedError("CosineContrastiveLoss M3 milestone'unda uygulanacaktır.")
