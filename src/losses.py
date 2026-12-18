"""Metric learning kayıp fonksiyonları (M3).

Desteklenen seçenekler (config üzerinden seçilebilir):
- BatchSemiHardTripletLoss (varsayılan, skilled forgery odaklı online semi-hard mining)
- CosineContrastiveLoss (kosinüs mesafesi tabanlı dengeli contrastive loss)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def pairwise_cosine_distance(embeddings: torch.Tensor) -> torch.Tensor:
    """L2-normalize (N, D) gömmeler arasında (N, N) kosinüs mesafesi matrisi döndürür."""
    emb = F.normalize(embeddings, p=2, dim=-1)
    sim = emb @ emb.T
    return (1.0 - sim).clamp(min=0.0, max=2.0)


class BatchSemiHardTripletLoss(nn.Module):
    """P×(K+M) batch üzerinde skilled-forgery duyarlı semi-hard triplet loss.

    Kurallar:
      - Yalnızca AYNI yazarın iki GERÇEK imzası (anchor, positive) olarak eşlenir.
        (Sahte imzalar birbirine yaklaştırılmaz!)
      - Negatifler: aynı yazarın taklit (skilled forgery) imzaları + diğer yazarların
        gerçek imzalarıdır.
      - Her (anchor, positive) çifti için önce semi-hard bandındaki
        (`d_ap < d_an < d_ap + margin`) en zor (en yakın) negatif seçilir;
        bantta negatif yoksa en zor aktif negatif (`d_an < d_ap + margin`) seçilir.
    """

    def __init__(
        self,
        margin: float = 0.2,
        mining: str = "semi_hard",
        skilled_weight: float = 1.5,
    ) -> None:
        super().__init__()
        self.margin = float(margin)
        self.mining = mining
        self.skilled_weight = float(skilled_weight)
        self.last_stats: dict[str, float] = {}

    def forward(
        self,
        embeddings: torch.Tensor,
        writer_ids: torch.Tensor,
        is_genuine: torch.Tensor,
    ) -> torch.Tensor:
        device = embeddings.device
        n = embeddings.shape[0]
        dist = pairwise_cosine_distance(embeddings)

        writer_ids = writer_ids.to(device)
        is_genuine = is_genuine.to(device).bool()

        same_writer = writer_ids.unsqueeze(1) == writer_ids.unsqueeze(0)
        not_self = ~torch.eye(n, dtype=torch.bool, device=device)

        # Anchor ve positive: ikisi de gerçek, aynı yazar, farklı örnek
        both_genuine = is_genuine.unsqueeze(1) & is_genuine.unsqueeze(0)
        pos_mask = same_writer & both_genuine & not_self

        # Negatifler (anchor'ın gerçek olduğu satırlar için):
        # 1) Skilled forgery: aynı yazar, sahte
        skilled_neg_mask = same_writer & is_genuine.unsqueeze(1) & (~is_genuine.unsqueeze(0))
        # 2) Random negative: farklı yazar, gerçek
        random_neg_mask = (~same_writer) & is_genuine.unsqueeze(1) & is_genuine.unsqueeze(0)
        neg_mask = skilled_neg_mask | random_neg_mask

        pos_pairs = torch.nonzero(pos_mask, as_tuple=False)
        if pos_pairs.numel() == 0:
            self.last_stats = {"active_ratio": 0.0, "mean_pos_dist": 0.0, "mean_neg_dist": 0.0}
            return embeddings.sum() * 0.0

        anchors = pos_pairs[:, 0]
        positives = pos_pairs[:, 1]
        d_ap = dist[anchors, positives]  # (P_pairs,)

        # Her (a, p) satırı için tüm aday negatiflerin mesafesi: (P_pairs, N)
        d_an_all = dist[anchors]
        valid_neg = neg_mask[anchors]
        is_skilled_neg = skilled_neg_mask[anchors]

        d_ap_col = d_ap.unsqueeze(1)
        semi_hard_mask = valid_neg & (d_an_all > d_ap_col) & (d_an_all < d_ap_col + self.margin)
        active_neg_mask = valid_neg & (d_an_all < d_ap_col + self.margin)

        large_val = torch.tensor(1e6, device=device, dtype=dist.dtype)

        if self.mining == "hard":
            # En zor negatif (en küçük mesafe)
            masked_d = torch.where(valid_neg, d_an_all, large_val)
            min_idx = masked_d.argmin(dim=1)
            d_an = d_an_all[torch.arange(len(anchors), device=device), min_idx]
            chosen_skilled = is_skilled_neg[torch.arange(len(anchors), device=device), min_idx]
            has_valid = valid_neg.any(dim=1)
        else:
            # Semi-hard öncelikli; yoksa en zor aktif negatif; o da yoksa en yakın geçerli negatif
            has_semi = semi_hard_mask.any(dim=1)
            has_active = active_neg_mask.any(dim=1)
            has_valid = valid_neg.any(dim=1)

            semi_d = torch.where(semi_hard_mask, d_an_all, large_val)
            active_d = torch.where(active_neg_mask, d_an_all, large_val)
            any_d = torch.where(valid_neg, d_an_all, large_val)

            semi_idx = semi_d.argmin(dim=1)
            active_idx = active_d.argmin(dim=1)
            any_idx = any_d.argmin(dim=1)

            chosen_idx = torch.where(has_semi, semi_idx, torch.where(has_active, active_idx, any_idx))
            row_ids = torch.arange(len(anchors), device=device)
            d_an = d_an_all[row_ids, chosen_idx]
            chosen_skilled = is_skilled_neg[row_ids, chosen_idx]

        raw_loss = F.relu(d_ap - d_an + self.margin)
        weights = torch.where(chosen_skilled, self.skilled_weight, 1.0)
        weighted_loss = raw_loss * weights

        active = (raw_loss > 0) & has_valid
        active_count = int(active.sum().item())
        total_valid = max(1, int(has_valid.sum().item()))

        self.last_stats = {
            "active_ratio": active_count / total_valid,
            "mean_pos_dist": float(d_ap[has_valid].mean().item()) if has_valid.any() else 0.0,
            "mean_neg_dist": float(d_an[has_valid].mean().item()) if has_valid.any() else 0.0,
            "skilled_neg_ratio": float(chosen_skilled[active].float().mean().item()) if active_count > 0 else 0.0,
        }

        if active_count > 0:
            return weighted_loss[active].mean()
        return weighted_loss[has_valid].mean() if has_valid.any() else embeddings.sum() * 0.0


class CosineContrastiveLoss(nn.Module):
    """Kosinüs mesafesi tabanlı dengeli contrastive loss (M3/M5 ablation)."""

    def __init__(self, margin: float = 0.5, skilled_weight: float = 1.5) -> None:
        super().__init__()
        self.margin = float(margin)
        self.skilled_weight = float(skilled_weight)
        self.last_stats: dict[str, float] = {}

    def forward(
        self,
        embeddings: torch.Tensor,
        writer_ids: torch.Tensor,
        is_genuine: torch.Tensor,
    ) -> torch.Tensor:
        device = embeddings.device
        n = embeddings.shape[0]
        dist = pairwise_cosine_distance(embeddings)

        writer_ids = writer_ids.to(device)
        is_genuine = is_genuine.to(device).bool()

        same_writer = writer_ids.unsqueeze(1) == writer_ids.unsqueeze(0)
        upper = torch.triu(torch.ones((n, n), dtype=torch.bool, device=device), diagonal=1)
        both_genuine = is_genuine.unsqueeze(1) & is_genuine.unsqueeze(0)

        pos_mask = upper & same_writer & both_genuine
        skilled_neg_mask = upper & same_writer & (is_genuine.unsqueeze(1) ^ is_genuine.unsqueeze(0))
        random_neg_mask = upper & (~same_writer) & both_genuine

        pos_loss = (dist[pos_mask] ** 2).mean() if pos_mask.any() else embeddings.sum() * 0.0

        neg_terms: list[torch.Tensor] = []
        if skilled_neg_mask.any():
            neg_terms.append(self.skilled_weight * (F.relu(self.margin - dist[skilled_neg_mask]) ** 2).mean())
        if random_neg_mask.any():
            neg_terms.append((F.relu(self.margin - dist[random_neg_mask]) ** 2).mean())

        neg_loss = sum(neg_terms) / len(neg_terms) if neg_terms else embeddings.sum() * 0.0

        self.last_stats = {
            "mean_pos_dist": float(dist[pos_mask].mean().item()) if pos_mask.any() else 0.0,
            "mean_skilled_neg_dist": float(dist[skilled_neg_mask].mean().item()) if skilled_neg_mask.any() else 0.0,
        }
        return 0.5 * pos_loss + 0.5 * neg_loss


def build_loss_from_config(train_cfg: dict) -> nn.Module:
    """Konfigürasyon sözlüğünden (configs/base.yaml -> training) kayıp fonksiyonu üretir."""
    loss_name = str(train_cfg.get("loss", "triplet")).lower()
    if loss_name == "triplet":
        return BatchSemiHardTripletLoss(
            margin=float(train_cfg.get("margin", 0.2)),
            mining=str(train_cfg.get("mining", "semi_hard")),
            skilled_weight=float(train_cfg.get("skilled_weight", 1.5)),
        )
    if loss_name == "contrastive":
        return CosineContrastiveLoss(
            margin=float(train_cfg.get("margin", 0.5)),
            skilled_weight=float(train_cfg.get("skilled_weight", 1.5)),
        )
    raise ValueError(f"Desteklenmeyen loss: {loss_name}")
