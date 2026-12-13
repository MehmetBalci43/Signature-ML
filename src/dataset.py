"""Dataset interfaces and writer-independent batch samplers (M0 contracts).

M1'de BHSig260Dataset, CEDARDataset ve PKBatchSampler tam olarak uygulanacaktır.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SignatureSample:
    """Tek bir imza örneğinin standart temsili."""

    sample_id: str
    path: Path
    writer_id: str  # Örnek: "bhsig_B_001", "bhsig_H_001", "cedar_001"
    is_genuine: bool
    script: str  # "bengali" | "hindi" | "latin"
    meta: dict[str, Any] = field(default_factory=dict)


class BaseSignatureDataset(ABC):
    """Tüm imza veri setleri için ortak soyut arayüz.

    Yeni bir veri seti eklemek için yalnızca bu sınıfı miras alan yeni bir sınıf yazılır;
    eğitim, bölme ve değerlendirme kodları değişmez.
    """

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)

    @abstractmethod
    def load_samples(self) -> list[SignatureSample]:
        """Veri setindeki tüm geçerli örnekleri döndürür."""


class BHSig260Dataset(BaseSignatureDataset):
    """BHSig260 (100 Bengalce + 160 Hintçe yazar) veri seti yükleyicisi (M1'de doldurulacak)."""

    def load_samples(self) -> list[SignatureSample]:
        raise NotImplementedError("BHSig260Dataset M1 milestone'unda uygulanacaktır.")


class CEDARDataset(BaseSignatureDataset):
    """CEDAR (55 Latin yazar; smoke-test ve sıfır-atış dış test) yükleyicisi (M1'de doldurulacak)."""

    def load_samples(self) -> list[SignatureSample]:
        raise NotImplementedError("CEDARDataset M1 milestone'unda uygulanacaktır.")


def verify_no_writer_leakage(
    train_writers: set[str],
    val_writers: set[str],
    test_writers: set[str],
) -> bool:
    """Train, validation ve test yazar kümelerinin tamamen ayrık olduğunu doğrular."""
    return (
        train_writers.isdisjoint(val_writers)
        and train_writers.isdisjoint(test_writers)
        and val_writers.isdisjoint(test_writers)
    )
