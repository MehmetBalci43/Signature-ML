"""Signature-ML — Tek Dosya Minimum Viable Prototype (MVP).

Amaç: Ekibin tüm imza doğrulama akışını (ön işleme -> embedding -> referans merkezi ->
kosinüs mesafesi -> karar) tek dosyada, sade bir şekilde okuyup çalıştırabilmesi.

Kullanım:
    python mvp/signature_mvp.py --refs ref1.png ref2.png ref3.png --test test.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def preprocess_signature(image_path: Path, target_h: int = 128, target_w: int = 256) -> np.ndarray:
    """Basit ve anlaşılır ön işleme: gri ton -> gölge dengeleme -> maskeli gri -> kırp -> pad."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {image_path}")

    # 1. Gölge / aydınlatma dengeleme (img / blur)
    blur = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigmaX=25)
    norm = np.clip((img.astype(np.float32) / (blur + 1e-6)) * 255.0, 0, 255).astype(np.uint8)

    # 2. Adaptif eşikleme ile YALNIZCA maske çıkar (kalem baskısı gri tonu korunur)
    mask = cv2.adaptiveThreshold(
        norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10
    )
    cleaned = np.full_like(norm, 255)
    cleaned[mask > 0] = norm[mask > 0]

    # 3. Tight crop (imza etrafındaki boş beyaz kenarları kırp)
    ys, xs = np.where(mask > 0)
    if len(ys) > 0:
        cleaned = cleaned[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    # 4. En-boy oranını koruyarak 128x256 çerçeveye oturt (beyaz dolgu)
    h, w = cleaned.shape
    scale = min(target_h / max(h, 1), target_w / max(w, 1))
    new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(cleaned, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.full((target_h, target_w), 255, dtype=np.uint8)
    y0 = (target_h - new_h) // 2
    x0 = (target_w - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def extract_embedding(img_u8: np.ndarray, model) -> np.ndarray:
    """Ön işlenmiş (128x256) imzadan L2-normalize sayısal parmak izi (embedding) çıkarır."""
    import torch
    import torch.nn.functional as F

    # 1 kanallı gri görüntüyü ResNet18 için 3 kanala kopyala ve [0, 1] aralığına al
    rgb = np.stack([img_u8, img_u8, img_u8], axis=0).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).unsqueeze(0)

    with torch.no_grad():
        feat = model(tensor)
        emb = F.normalize(feat, p=2, dim=1)
    return emb.squeeze(0).cpu().numpy()


def load_mvp_encoder():
    """ImageNet pretrained ResNet18'i sınıflandırma kafası olmadan embedding çıkarıcı olarak yükler."""
    import torch.nn as nn
    from torchvision.models import ResNet18_Weights, resnet18

    net = resnet18(weights=ResNet18_Weights.DEFAULT)
    net.fc = nn.Identity()
    net.eval()
    return net


def verify_signature(ref_paths: list[Path], test_path: Path, threshold: float = 0.25) -> dict:
    """3-5 referans imza ile 1 test imzasını karşılaştırıp skor ve karar döndürür."""
    model = load_mvp_encoder()
    ref_embs = [extract_embedding(preprocess_signature(p), model) for p in ref_paths]
    test_emb = extract_embedding(preprocess_signature(test_path), model)

    # Referans merkezi (ortalama vektör + L2 normalizasyon)
    centroid = np.mean(ref_embs, axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-8)

    # Kosinüs mesafesi: 0 = birebir aynı, 1 = tamamen ilişkisiz
    dist_to_centroid = float(1.0 - np.dot(test_emb, centroid))
    ref_dists = [float(1.0 - np.dot(test_emb, r)) for r in ref_embs]

    decision = "ACCEPT" if dist_to_centroid <= threshold else "REJECT"
    return {
        "decision": decision,
        "dist_to_centroid": round(dist_to_centroid, 4),
        "min_ref_dist": round(min(ref_dists), 4),
        "mean_ref_dist": round(float(np.mean(ref_dists)), 4),
        "threshold": threshold,
        "note": "Bu çıktı karar destek niteliğindedir; bilirkişi incelemesinin yerine geçmez.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Signature-ML Tek Dosya MVP")
    parser.add_argument("--refs", nargs="+", type=Path, required=True, help="3-5 referans imza")
    parser.add_argument("--test", type=Path, required=True, help="1 test imzası")
    parser.add_argument("--threshold", type=float, default=0.25, help="Kosinüs mesafe eşiği")
    args = parser.parse_args()

    result = verify_signature(args.refs, args.test, threshold=args.threshold)
    for k, v in result.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
