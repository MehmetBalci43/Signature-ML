"""Saf NumPy/OpenCV tabanlı ön işleme hattı (M0 arayüz sözleşmesi).

ÖNEMLİ: Bu modülde PyTorch (torch) bağımlılığı YOKTUR.
Eğitim, çıkarım ve Faz 2 ONNX dağıtımı birebir aynı Preprocessor sınıfını kullanır.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Protocol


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
