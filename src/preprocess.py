"""Saf NumPy/OpenCV tabanlı deterministik ön işleme hattı (M1).

ÖNEMLİ: Bu modülde PyTorch (torch) bağımlılığı YOKTUR.
Eğitim, çıkarım ve Faz 2 ONNX dağıtımı birebir aynı Preprocessor sınıfını kullanır.

Adım sırası (varsayılan Faz 1 hattı):
  1. ToGrayscaleStep             : Gri tona dönüştürme (uint8)
  2. IlluminationNormalizeStep   : Geniş çekirdekli Gaussian bölme ile aydınlatma normalizasyonu
  3. SauvolaMaskStep             : Yerel Sauvola eşiğiyle mürekkep maskesi çıkarımı
  4. ConnectedComponentDenoiseStep: Küçük toz/leke bileşenlerini silip maskeli gri ton üretme
  5. TightCropAndPadStep         : Sıkı kırpma + en-boy oranını koruyarak 128×256 canvas'a yerleştirme
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

if hasattr(cv2, "setLogLevel"):
    cv2.setLogLevel(0)


class PreprocessStep(Protocol):
    """Tek bir ön işleme adımı sözleşmesi (Faz 2'de quality gate / ızgara temizleyici eklenebilir)."""

    name: str

    def get_params(self) -> dict[str, Any]:
        """Önbellek hash'i için adım parametrelerini döndürür."""
        ...

    def __call__(self, img: Any, meta: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        """Görüntüyü işler ve güncel (img, meta) ikilisini döndürür."""
        ...


class Preprocessor:
    """Sıralı adım listesinden oluşan deterministik ön işleme hattı."""

    def __init__(self, steps: list[PreprocessStep]) -> None:
        self.steps = steps

    def __call__(self, img: Any) -> tuple[Any, dict[str, Any]]:
        meta: dict[str, Any] = {}
        current = img
        for step in self.steps:
            current, meta = step(current, meta)
        return current, meta

    def config_hash(self) -> str:
        """Ön işleme parametrelerinden deterministik SHA-256 önbellek anahtarı üretir."""
        payload = [
            {"name": step.name, "params": step.get_params()}
            for step in self.steps
        ]
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class ToGrayscaleStep:
    """Görüntüyü 2B uint8 gri tonlamaya çevirir."""

    name: str = "to_grayscale"

    def get_params(self) -> dict[str, Any]:
        return {}

    def __call__(self, img: np.ndarray, meta: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        arr = np.asarray(img)
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
            elif arr.shape[2] == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
            else:
                arr = arr[:, :, 0]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        meta["orig_shape"] = (int(arr.shape[0]), int(arr.shape[1]))
        return arr, meta


@dataclass
class IlluminationNormalizeStep:
    """Kağıt gölgesi ve tarayıcı ışık eğimini Gaussian arka plan bölmesiyle giderir."""

    blur_sigma: float = 25.0
    name: str = "illumination_normalize"

    def get_params(self) -> dict[str, Any]:
        return {"blur_sigma": float(self.blur_sigma)}

    def __call__(self, img: np.ndarray, meta: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        img_f = img.astype(np.float32)
        bg = cv2.GaussianBlur(img_f, ksize=(0, 0), sigmaX=self.blur_sigma, sigmaY=self.blur_sigma)
        norm = (img_f / np.maximum(bg, 1.0)) * 255.0
        out = np.clip(norm, 0.0, 255.0).astype(np.uint8)
        return out, meta


@dataclass
class SauvolaMaskStep:
    """Yerel Sauvola eşiğiyle mürekkep maskesi üretir; gri tonu bozmaz (maskeyi meta'ya yazar)."""

    window: int = 25
    k: float = 0.2
    r: float = 128.0
    name: str = "sauvola_mask"

    def get_params(self) -> dict[str, Any]:
        return {"window": int(self.window), "k": float(self.k), "r": float(self.r)}

    def __call__(self, img: np.ndarray, meta: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        win = self.window if self.window % 2 == 1 else self.window + 1
        img_f = img.astype(np.float32)
        mean = cv2.boxFilter(img_f, ddepth=-1, ksize=(win, win), borderType=cv2.BORDER_REPLICATE)
        mean_sq = cv2.boxFilter(
            img_f * img_f, ddepth=-1, ksize=(win, win), borderType=cv2.BORDER_REPLICATE
        )
        var = np.maximum(mean_sq - mean * mean, 0.0)
        std = np.sqrt(var)
        thresh = mean * (1.0 + self.k * ((std / self.r) - 1.0))

        # Mürekkep koyu pikseldir: img < thresh (ve saf beyaz kağıt gürültüsünü elemek için < 245)
        ink_mask = ((img_f < thresh) & (img < 245)).astype(np.uint8) * 255

        # Aşırı silik veya tamamen boş durumda Otsu yedeğine düş
        if int(ink_mask.sum()) == 0:
            _, otsu_inv = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            ink_mask = otsu_inv

        meta["ink_mask"] = ink_mask
        return img, meta


@dataclass
class ConnectedComponentDenoiseStep:
    """Küçük toz/leke bileşenlerini temizler ve maskeli gri ton görüntüsü üretir.

    Arka plan `pad_value` (255) yapılır; mürekkep pikselleri orijinal normalize gri
    tonlarını (basınç/yoğunluk bilgisini) korur.
    """

    min_area: int = 15
    pad_value: int = 255
    name: str = "cc_denoise_masked_gray"

    def get_params(self) -> dict[str, Any]:
        return {"min_area": int(self.min_area), "pad_value": int(self.pad_value)}

    def __call__(self, img: np.ndarray, meta: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        mask = meta.get("ink_mask")
        if mask is None:
            mask = (img < 240).astype(np.uint8) * 255

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        clean_mask = np.zeros_like(mask)

        kept_components = 0
        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area >= self.min_area:
                clean_mask[labels == label_id] = 255
                kept_components += 1

        # Güvenlik: tüm bileşenler min_area altındaysa en büyük bileşeni koru
        if kept_components == 0 and num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            largest_id = int(np.argmax(areas)) + 1
            clean_mask[labels == largest_id] = 255
            kept_components = 1

        masked_gray = np.full_like(img, fill_value=self.pad_value, dtype=np.uint8)
        ink_bool = clean_mask > 0
        masked_gray[ink_bool] = img[ink_bool]

        meta["ink_mask"] = clean_mask
        meta["kept_components"] = kept_components
        meta["ink_ratio"] = float(ink_bool.mean())
        return masked_gray, meta


@dataclass
class TightCropAndPadStep:
    """Mürekkep sınır kutusuna sıkı kırpar, en-boy oranını koruyarak hedef boyuta yerleştirir."""

    target_height: int = 128
    target_width: int = 256
    margin: int = 4
    pad_value: int = 255
    name: str = "tight_crop_and_pad"

    def get_params(self) -> dict[str, Any]:
        return {
            "target_height": int(self.target_height),
            "target_width": int(self.target_width),
            "margin": int(self.margin),
            "pad_value": int(self.pad_value),
        }

    def __call__(self, img: np.ndarray, meta: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        h, w = img.shape[:2]
        mask = meta.get("ink_mask")
        coords = cv2.findNonZero(mask) if mask is not None else None

        if coords is not None and len(coords) > 0:
            x, y, bw, bh = cv2.boundingRect(coords)
            x0 = max(0, x - self.margin)
            y0 = max(0, y - self.margin)
            x1 = min(w, x + bw + self.margin)
            y1 = min(h, y + bh + self.margin)
            crop = img[y0:y1, x0:x1]
            meta["bbox"] = (int(x0), int(y0), int(x1), int(y1))
        else:
            crop = img
            meta["bbox"] = (0, 0, int(w), int(h))

        ch, cw = crop.shape[:2]
        if ch == 0 or cw == 0:
            return np.full((self.target_height, self.target_width), self.pad_value, dtype=np.uint8), meta

        scale = min(self.target_width / cw, self.target_height / ch)
        new_w = max(1, min(self.target_width, int(round(cw * scale))))
        new_h = max(1, min(self.target_height, int(round(ch * scale))))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

        canvas = np.full((self.target_height, self.target_width), self.pad_value, dtype=np.uint8)
        y_off = (self.target_height - new_h) // 2
        x_off = (self.target_width - new_w) // 2
        canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

        meta["resize_scale"] = float(scale)
        meta["canvas_offset"] = (int(x_off), int(y_off), int(new_w), int(new_h))
        # Önbellek meta'sı hafif kalsın diye büyük 2B maskeyi temizle
        meta.pop("ink_mask", None)
        return canvas, meta


def read_image_unicode(path: str | Path) -> np.ndarray:
    """Windows/Unicode dosya yollarında güvenli OpenCV görüntü okuyucu."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    return img


def build_default_preprocessor(cfg: dict[str, Any] | None = None) -> Preprocessor:
    """Konfigürasyon sözlüğünden (configs/base.yaml -> preprocess) Faz 1 Preprocessor üretir."""
    p = cfg or {}
    return Preprocessor(
        steps=[
            ToGrayscaleStep(),
            IlluminationNormalizeStep(blur_sigma=float(p.get("illumination_blur_sigma", 25.0))),
            SauvolaMaskStep(
                window=int(p.get("sauvola_window", 25)),
                k=float(p.get("sauvola_k", 0.2)),
            ),
            ConnectedComponentDenoiseStep(
                min_area=int(p.get("min_component_area", 15)),
                pad_value=int(p.get("pad_value", 255)),
            ),
            TightCropAndPadStep(
                target_height=int(p.get("target_height", 128)),
                target_width=int(p.get("target_width", 256)),
                pad_value=int(p.get("pad_value", 255)),
            ),
        ]
    )
