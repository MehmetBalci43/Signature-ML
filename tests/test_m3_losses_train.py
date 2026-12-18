"""M3 birim testleri: Semi-Hard Triplet Loss, Contrastive Loss ve eğitim yardımcıları."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.losses import BatchSemiHardTripletLoss, CosineContrastiveLoss, build_loss_from_config
from src.train import augment_signature_gray


def _make_synthetic_batch(requires_grad: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(42)
    # 2 yazar, her birinden 3 gerçek + 3 sahte = 12 örnek
    embs = torch.randn(12, 32, requires_grad=requires_grad)
    writer_ids = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    is_genuine = torch.tensor(
        [True, True, True, False, False, False, True, True, True, False, False, False],
        dtype=torch.bool,
    )
    return embs, writer_ids, is_genuine


def test_semi_hard_triplet_loss_computes_grad_and_respects_separation() -> None:
    loss_fn = BatchSemiHardTripletLoss(margin=0.2, mining="semi_hard", skilled_weight=1.5)
    embs, writer_ids, is_genuine = _make_synthetic_batch(requires_grad=True)

    loss = loss_fn(embs, writer_ids, is_genuine)
    assert loss.ndim == 0
    assert float(loss.item()) > 0.0
    loss.backward()
    assert embs.grad is not None
    assert torch.isfinite(embs.grad).all()

    # Mükemmel ayrılmış gömmelerde kayıp 0 olmalı
    perfect = torch.zeros(12, 4)
    perfect[0:3, 0] = 1.0   # Yazar 0 gerçek
    perfect[3:6, 1] = 1.0   # Yazar 0 sahte (ortogonal -> d=1.0 > margin)
    perfect[6:9, 2] = 1.0   # Yazar 1 gerçek
    perfect[9:12, 3] = 1.0  # Yazar 1 sahte
    perfect = F.normalize(perfect, p=2, dim=-1)
    zero_loss = loss_fn(perfect, writer_ids, is_genuine)
    assert float(zero_loss.item()) == 0.0


def test_cosine_contrastive_loss_computes_grad() -> None:
    loss_fn = CosineContrastiveLoss(margin=0.5, skilled_weight=1.5)
    embs, writer_ids, is_genuine = _make_synthetic_batch(requires_grad=True)

    loss = loss_fn(embs, writer_ids, is_genuine)
    assert loss.ndim == 0
    assert float(loss.item()) > 0.0
    loss.backward()
    assert embs.grad is not None
    assert torch.isfinite(embs.grad).all()


def test_build_loss_from_config() -> None:
    assert isinstance(build_loss_from_config({"loss": "triplet", "margin": 0.2}), BatchSemiHardTripletLoss)
    assert isinstance(build_loss_from_config({"loss": "contrastive", "margin": 0.5}), CosineContrastiveLoss)


def test_augment_signature_gray_preserves_shape_dtype_and_background() -> None:
    img = np.full((128, 256), 255, dtype=np.uint8)
    img[50:80, 60:200] = 40
    aug = augment_signature_gray(img, pad_value=255)
    assert aug.shape == (128, 256)
    assert aug.dtype == np.uint8
    assert aug[0, 0] == 255  # Köşe beyaz padding korunmalı
    assert aug.min() < 200   # Mürekkep korunmalı
