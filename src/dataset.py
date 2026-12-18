"""Dataset interfaces, BHSig260/CEDAR loaders, and writer-independent P×K+M batch sampler."""

from __future__ import annotations

import random
import re
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}

# BHSig260 resmi & Kaggle adlandırması: B-S-1-G-01.tif, H-S-160-F-30.tif
_BHSIG_PATTERN = re.compile(
    r"^([BH])-S-(\d+)-([GF])-(\d+)\.(tif|tiff|png|jpg|jpeg|bmp)$",
    re.IGNORECASE,
)

# CEDAR resmi & Kaggle adlandırması: original_1_1.png, forgeries_55_24.png
_CEDAR_PATTERN = re.compile(
    r"^(original|forgeries)_(\d+)_(\d+)\.(png|tif|tiff|jpg|jpeg|bmp)$",
    re.IGNORECASE,
)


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

    def __init__(
        self,
        root_dir: str | Path,
        writer_ids: set[str] | list[str] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.writer_ids = set(writer_ids) if writer_ids is not None else None

    @abstractmethod
    def load_samples(self) -> list[SignatureSample]:
        """Veri setindeki tüm geçerli örnekleri deterministik sırada döndürür."""

    def _filter_by_writers(self, samples: list[SignatureSample]) -> list[SignatureSample]:
        if self.writer_ids is None:
            return samples
        return [s for s in samples if s.writer_id in self.writer_ids]


class BHSig260Dataset(BaseSignatureDataset):
    """BHSig260 (100 Bengalce + 160 Hintçe yazar) veri seti yükleyicisi.

    Hem resmi dizin yapısını (`Bengali/001/B-S-1-G-01.tif`) hem de Kaggle
    varyantlarını (`BHSig260-Bengali/1/B-S-1-G-01.tif` veya çift iç içe klasör)
    otomatik olarak destekler.
    """

    def load_samples(self) -> list[SignatureSample]:
        if not self.root_dir.exists():
            raise FileNotFoundError(f"BHSig260 kök dizini bulunamadı: {self.root_dir}")

        samples: list[SignatureSample] = []
        seen_ids: set[str] = set()

        for file_path in sorted(self.root_dir.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            match = _BHSIG_PATTERN.match(file_path.name)
            if not match:
                continue

            lang_code, writer_num_str, label_code, seq_num_str, _ = match.groups()
            lang_upper = lang_code.upper()
            filename_writer_num = int(writer_num_str)
            # BHSig260 bilinen veri seti hatası: Hindi/123 klasöründeki 24 gerçek imza
            # yanlışlıkla H-S-124-G-xx.tif olarak adlandırılmıştır. Sayısal üst klasör
            # varsa yazar kimliği olarak üst klasör esas alınır.
            parent_name = file_path.parent.name
            if parent_name.isdigit():
                writer_num = int(parent_name)
                filename_mismatch = writer_num != filename_writer_num
            else:
                writer_num = filename_writer_num
                filename_mismatch = False

            seq_num = int(seq_num_str)
            is_genuine = label_code.upper() == "G"
            script = "bengali" if lang_upper == "B" else "hindi"
            writer_id = f"bhsig_{lang_upper}_{writer_num:03d}"
            sample_id = f"{writer_id}_{'G' if is_genuine else 'F'}_{seq_num:02d}"

            if sample_id in seen_ids:
                continue
            seen_ids.add(sample_id)

            samples.append(
                SignatureSample(
                    sample_id=sample_id,
                    path=file_path,
                    writer_id=writer_id,
                    is_genuine=is_genuine,
                    script=script,
                    meta={
                        "dataset": "bhsig260",
                        "writer_num": writer_num,
                        "seq_num": seq_num,
                        "filename_writer_mismatch": filename_mismatch,
                    },
                )
            )

        samples.sort(key=lambda s: s.sample_id)
        return self._filter_by_writers(samples)


class CEDARDataset(BaseSignatureDataset):
    """CEDAR (55 Latin yazar; smoke-test ve sıfır-atış dış test) yükleyicisi.

    Hem resmi (`full_org/`, `full_forg/`) hem de yazar klasörlü (`1/original_1_1.png`)
    Kaggle varyantlarını destekler.
    """

    def load_samples(self) -> list[SignatureSample]:
        if not self.root_dir.exists():
            raise FileNotFoundError(f"CEDAR kök dizini bulunamadı: {self.root_dir}")

        samples: list[SignatureSample] = []
        seen_ids: set[str] = set()

        for file_path in sorted(self.root_dir.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            match = _CEDAR_PATTERN.match(file_path.name)
            if not match:
                continue

            kind, writer_num_str, seq_num_str, _ = match.groups()
            writer_num = int(writer_num_str)
            seq_num = int(seq_num_str)
            is_genuine = kind.lower() == "original"
            writer_id = f"cedar_{writer_num:03d}"
            sample_id = f"{writer_id}_{'G' if is_genuine else 'F'}_{seq_num:02d}"

            if sample_id in seen_ids:
                continue
            seen_ids.add(sample_id)

            samples.append(
                SignatureSample(
                    sample_id=sample_id,
                    path=file_path,
                    writer_id=writer_id,
                    is_genuine=is_genuine,
                    script="latin",
                    meta={"dataset": "cedar", "writer_num": writer_num, "seq_num": seq_num},
                )
            )

        samples.sort(key=lambda s: s.sample_id)
        return self._filter_by_writers(samples)


class PKBatchSampler:
    """Yazardan bağımsız metric learning için P×(K+M) dengeli batch örnekleyici.

    Her batch'te:
      - `p` farklı yazar seçilir.
      - Her yazardan `k` adet gerçek (genuine) imza seçilir.
      - Her yazardan `m` adet taklit (skilled forgery) imza seçilir.
    Toplam batch boyutu: `p * (k + m)`.
    """

    def __init__(
        self,
        samples: list[SignatureSample],
        p: int = 16,
        k: int = 4,
        m: int = 4,
        batches_per_epoch: int | None = None,
        seed: int = 42,
    ) -> None:
        if p <= 0 or k <= 0 or m < 0:
            raise ValueError("p > 0, k > 0 ve m >= 0 olmalıdır.")

        self.p = p
        self.k = k
        self.m = m
        self.seed = seed
        self._epoch = 0

        genuine_by_writer: dict[str, list[int]] = defaultdict(list)
        forgery_by_writer: dict[str, list[int]] = defaultdict(list)
        for idx, sample in enumerate(samples):
            if sample.is_genuine:
                genuine_by_writer[sample.writer_id].append(idx)
            else:
                forgery_by_writer[sample.writer_id].append(idx)

        eligible_writers = sorted(
            w
            for w in genuine_by_writer
            if len(genuine_by_writer[w]) >= k and (m == 0 or len(forgery_by_writer[w]) >= m)
        )
        if len(eligible_writers) < p:
            raise ValueError(
                f"Yeterli yazar yok: en az {p} yazar gerekiyor, "
                f"uygun yazar sayısı {len(eligible_writers)}."
            )

        self.writers = eligible_writers
        self.genuine_by_writer = dict(genuine_by_writer)
        self.forgery_by_writer = dict(forgery_by_writer)
        self.batches_per_epoch = batches_per_epoch or max(1, len(samples) // (p * (k + m)))

    def __len__(self) -> int:
        return self.batches_per_epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1

        for _ in range(self.batches_per_epoch):
            chosen_writers = rng.sample(self.writers, self.p)
            batch: list[int] = []
            for writer in chosen_writers:
                batch.extend(rng.sample(self.genuine_by_writer[writer], self.k))
                if self.m > 0:
                    batch.extend(rng.sample(self.forgery_by_writer[writer], self.m))
            yield batch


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
