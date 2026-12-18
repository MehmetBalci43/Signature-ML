"""ZORUNLU birim testi: Train / Validation / Test yazar kümelerinde sızıntı kontrolü.

CI'da her zaman çalışır. `splits/*.json` altındaki hem tekli holdout hem 5-fold CV
dosyalarını otomatik olarak denetler.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.dataset import verify_no_writer_leakage


def test_disjoint_writer_sets_pass() -> None:
    train = {"bhsig_B_001", "bhsig_B_002", "bhsig_H_001"}
    val = {"bhsig_B_003", "bhsig_H_002"}
    test = {"bhsig_B_004", "bhsig_H_003"}
    assert verify_no_writer_leakage(train, val, test) is True


def test_overlapping_writer_sets_fail() -> None:
    train = {"bhsig_B_001", "bhsig_B_002"}
    val = {"bhsig_B_002", "bhsig_B_003"}  # Sızıntı!
    test = {"bhsig_B_004"}
    assert verify_no_writer_leakage(train, val, test) is False


def test_saved_split_files_have_zero_writer_leakage() -> None:
    splits_dir = Path("splits")
    if not splits_dir.exists():
        return

    json_files = list(splits_dir.glob("*.json"))
    assert len(json_files) > 0, "splits/ altında en az bir split dosyası bulunmalıdır."

    for split_file in json_files:
        data = json.loads(split_file.read_text(encoding="utf-8"))
        if {"train", "val", "test"}.issubset(data.keys()):
            assert verify_no_writer_leakage(
                set(data["train"]),
                set(data["val"]),
                set(data["test"]),
            ), f"Yazar sızıntısı tespit edildi: {split_file}"

        if "folds" in data:
            seen_test_writers: set[str] = set()
            for fold in data["folds"]:
                tr = set(fold["train"])
                va = set(fold["val"])
                te = set(fold["test"])
                assert verify_no_writer_leakage(tr, va, te), (
                    f"Fold {fold.get('fold')} içinde yazar sızıntısı: {split_file}"
                )
                assert seen_test_writers.isdisjoint(te), (
                    f"Fold test kümeleri örtüşüyor: {split_file}"
                )
                seen_test_writers.update(te)
