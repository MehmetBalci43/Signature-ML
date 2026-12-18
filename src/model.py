"""SignatureEncoder mimarisi (M2 — ResNet18 / ConvNeXt-Tiny + L2-norm embedding + feature hooks).

Varsayılan backbone: ImageNet-pretrained ResNet18 -> L2-normalize 128-boyutlu embedding.
`return_features=True` olduğunda Faz 2 görsel açıklanabilirlik (fark haritası) için
`layer3` ve `layer4` özellik haritalarını da döndürür.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess_gray_to_tensor(gray_uint8: np.ndarray) -> torch.Tensor:
    """Tek kanallı uint8 (H, W) ön işlenmiş imzayı ImageNet-normalize (3, H, W) tensöre çevirir."""
    arr = np.asarray(gray_uint8, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=0)  # (3, H, W)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        arr = np.transpose(arr, (2, 0, 1))
    else:
        raise ValueError(f"Beklenmeyen görüntü şekli: {arr.shape}")

    tensor = torch.from_numpy(arr)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


class SignatureEncoder(nn.Module):
    """Yazardan bağımsız imza gömme (embedding) ağı.

    Args:
        backbone: `"resnet18"` (varsayılan) veya `"convnext_tiny"` (M5 ablation).
        embedding_dim: Çıkış gömme boyutu (varsayılan 128). `use_projection=False`
            seçildiğinde (ör. M2 eğitimsiz ImageNet baseline) omurganın ham
            global-pooled boyutu (ResNet18 için 512) L2-normalize edilerek döndürülür.
        pretrained: ImageNet ön-eğitimli ağırlıkları yükle.
        use_projection: Linear projeksiyon kafası kullanılıp kullanılmayacağı.
    """

    def __init__(
        self,
        backbone: str = "resnet18",
        embedding_dim: int = 128,
        pretrained: bool = True,
        use_projection: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone.lower()
        self.pretrained = pretrained
        self.use_projection = use_projection

        if self.backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            net = models.resnet18(weights=weights)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
            self.layer1 = net.layer1
            self.layer2 = net.layer2
            self.layer3 = net.layer3
            self.layer4 = net.layer4
            self.avgpool = net.avgpool
            self.feature_dim = net.fc.in_features  # 512
        elif self.backbone_name == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            net = models.convnext_tiny(weights=weights)
            # ConvNeXt features: 8 blok (son 2 aşama layer3/layer4 karşılığı olarak çıkarılır)
            self.features = net.features
            self.avgpool = net.avgpool
            self.feature_dim = net.classifier[2].in_features  # 768
        else:
            raise ValueError(f"Desteklenmeyen backbone: {backbone}")

        if use_projection:
            self.embedding_dim = embedding_dim
            self.head: nn.Module = nn.Linear(self.feature_dim, embedding_dim)
        else:
            self.embedding_dim = self.feature_dim
            self.head = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Girdi tensöründen L2-normalize embedding üretir.

        Args:
            x: (B, 3, H, W) veya (B, 1, H, W) boyutlu float32 görüntü tensörü.
            return_features: True ise `(embedding, {"layer3": f3, "layer4": f4})` döndürür.
        """
        if x.ndim != 4:
            raise ValueError(f"4B tensör bekleniyor (B, C, H, W), gelen: {tuple(x.shape)}")
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        if self.backbone_name == "resnet18":
            h = self.stem(x)
            h = self.layer1(h)
            h = self.layer2(h)
            f3 = self.layer3(h)
            f4 = self.layer4(f3)
            pooled = torch.flatten(self.avgpool(f4), 1)
        else:
            h = x
            f3 = x
            for idx, block in enumerate(self.features):
                h = block(h)
                if idx == 5:
                    f3 = h
            f4 = h
            pooled = torch.flatten(self.avgpool(f4), 1)

        emb = F.normalize(self.head(pooled), p=2, dim=-1)

        if return_features:
            return emb, {"layer3": f3, "layer4": f4}
        return emb

    def extra_repr(self) -> str:
        return (
            f"backbone={self.backbone_name}, embedding_dim={self.embedding_dim}, "
            f"use_projection={self.use_projection}"
        )


def build_encoder_from_config(
    model_cfg: dict[str, Any],
    use_projection: bool = True,
) -> SignatureEncoder:
    """Konfigürasyon sözlüğünden (configs/base.yaml -> model) SignatureEncoder üretir."""
    return SignatureEncoder(
        backbone=str(model_cfg.get("backbone", "resnet18")),
        embedding_dim=int(model_cfg.get("embedding_dim", 128)),
        pretrained=bool(model_cfg.get("pretrained", True)),
        use_projection=use_projection,
    )
