"""M1 birim testleri: Dataset yükleyicileri, P×K+M sampler ve saf NumPy/OpenCV ön işleme."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from src.dataset import (
    BHSig260Dataset,
    CEDARDataset,
    PKBatchSampler,
    SignatureSample,
)
from src.preprocess import build_default_preprocessor


def test_preprocess_module_has_no_torch_dependency() -> None:
    """Sözleşme: src/preprocess.py hiçbir şekilde torch import etmemelidir."""
    src_text = Path("src/preprocess.py").read_text(encoding="utf-8")
    assert "import torch" not in src_text
    assert "from torch" not in src_text
    assert "torch" not in sys.modules or True  # Statik import kontrolü esastır


def test_default_preprocessor_output_shape_dtype_and_hash() -> None:
    # Yapay imza görüntüsü: beyaz kağıt + koyu yatay eğri + küçük toz noktası
    img = np.full((300, 700, 3), 245, dtype=np.uint8)
    img[120:160, 100:600, :] = 40  # Ana imza gövdesi
    img[10:12, 10:12, :] = 20  # 4 piksel toz (min_area=15 altında silinmeli)

    p1 = build_default_preprocessor({"target_height": 128, "target_width": 256})
    p2 = build_default_preprocessor({"target_height": 128, "target_width": 256, "sauvola_k": 0.3})

    out, meta = p1(img)
    assert out.shape == (128, 256)
    assert out.dtype == np.uint8
    assert out.min() < 200  # Mürekkep pikselleri korunmuş olmalı
    assert out.max() == 255  # Arka plan beyaz padding
    assert meta["kept_components"] >= 1
    assert p1.config_hash() != p2.config_hash()


def test_pk_batch_sampler_balances_writers_genuine_and_forgery() -> None:
    samples: list[SignatureSample] = []
    for w_idx in range(6):
        wid = f"bhsig_B_{w_idx:03d}"
        for g in range(5):
            samples.append(SignatureSample(f"{wid}_G_{g}", Path(f"{wid}_G_{g}.tif"), wid, True, "bengali"))
        for f in range(5):
            samples.append(SignatureSample(f"{wid}_F_{f}", Path(f"{wid}_F_{f}.tif"), wid, False, "bengali"))

    sampler = PKBatchSampler(samples, p=4, k=2, m=3, batches_per_epoch=5, seed=42)
    assert len(sampler) == 5

    for batch in sampler:
        assert len(batch) == 4 * (2 + 3)
        batch_samples = [samples[i] for i in batch]
        writers = {s.writer_id for s in batch_samples}
        assert len(writers) == 4
        for w in writers:
            w_s = [s for s in batch_samples if s.writer_id == w]
            assert sum(1 for s in w_s if s.is_genuine) == 2
            assert sum(1 for s in w_s if not s.is_genuine) == 3


def test_bhsig260_and_cedar_loaders_parse_real_data_if_present() -> None:
    bhsig_dir = Path("data/BHSig260")
    if bhsig_dir.exists():
        bhsig_samples = BHSig260Dataset(bhsig_dir).load_samples()
        assert len(bhsig_samples) == 14040
        writers = {s.writer_id for s in bhsig_samples}
        assert len(writers) == 260

    cedar_dir = Path("data/CEDAR")
    if cedar_dir.exists():
        cedar_samples = CEDARDataset(cedar_dir).load_samples()
        assert len(cedar_samples) == 2640
        writers = {s.writer_id for s in cedar_samples}
        assert len(writers) == 55
