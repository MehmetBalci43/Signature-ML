"""SignatureEncoder mimarisi (M0 sözleşmesi).

Varsayılan backbone: ImageNet-pretrained ResNet18 -> L2-normalize 128-boyutlu embedding.
`return_features=True` olduğunda Faz 2 görsel açıklanabilirlik (fark haritası) için
layer3 ve layer4 özellik haritalarını da döndürür.
"""

from __future__ import annotations

from typing import Any


class SignatureEncoder:
    """M2'de torch.nn.Module olarak tam uygulanacak encoder sözleşmesi.

    Not: M0 aşamasında yerel ortamda torch kurulu olmadan da sözleşme testlerinin
    çalışabilmesi için temel arayüz imzası sabitlenmiştir; M2'de ResNet18 gövdesi
    doğrudan buraya bağlanacaktır.
    """

    def __init__(
        self,
        backbone: str = "resnet18",
        embedding_dim: int = 128,
        pretrained: bool = True,
    ) -> None:
        self.backbone = backbone
        self.embedding_dim = embedding_dim
        self.pretrained = pretrained

    def forward(
        self,
        x: Any,
        return_features: bool = False,
    ) -> Any:
        """Girdi tensöründen L2-normalize embedding üretir.

        Args:
            x: (B, 3, H, W) boyutlu görüntü tensörü.
            return_features: True ise (embedding, {"layer3": f3, "layer4": f4}) döndürür.
        """
        raise NotImplementedError("SignatureEncoder.forward M2 milestone'unda uygulanacaktır.")
