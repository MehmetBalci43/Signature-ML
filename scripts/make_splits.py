"""Tabakalı (stratified) writer-level split ve 5-fold CV üretici (M1).

BHSig260 yazarlarını (100 Bengalce + 160 Hintçe = 260 yazar) dil bazlı tabakalı olarak
sızıntısız train / val / test kümelerine ayırır ve `splits/` altına kaydeder.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (  # noqa: E402
    BHSig260Dataset,
    CEDARDataset,
    verify_no_writer_leakage,
)


def _group_writers_by_script(samples: list[Any]) -> dict[str, list[str]]:
    by_script: dict[str, set[str]] = defaultdict(set)
    for s in samples:
        by_script[s.script].add(s.writer_id)
    return {script: sorted(writers) for script, writers in sorted(by_script.items())}


def make_stratified_holdout_split(
    writers_by_script: dict[str, list[str]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    train_writers: list[str] = []
    val_writers: list[str] = []
    test_writers: list[str] = []
    script_breakdown: dict[str, dict[str, int]] = {}

    for script, writers in sorted(writers_by_script.items()):
        shuffled = list(writers)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = round(n * train_ratio)
        n_val = round(n * val_ratio)
        n_test = n - n_train - n_val
        if n_test <= 0 or n_val <= 0 or n_train <= 0:
            raise ValueError(f"Geçersiz bölme oranı ({script}): n={n}, train={n_train}, val={n_val}, test={n_test}")

        tr = sorted(shuffled[:n_train])
        va = sorted(shuffled[n_train : n_train + n_val])
        te = sorted(shuffled[n_train + n_val :])

        train_writers.extend(tr)
        val_writers.extend(va)
        test_writers.extend(te)
        script_breakdown[script] = {"train": len(tr), "val": len(va), "test": len(te)}

    train_writers.sort()
    val_writers.sort()
    test_writers.sort()

    assert verify_no_writer_leakage(set(train_writers), set(val_writers), set(test_writers))

    return {
        "version": "bhsig260_v1",
        "strategy": "stratified_writer_holdout",
        "seed": seed,
        "ratios": {
            "train": train_ratio,
            "val": val_ratio,
            "test": round(1.0 - train_ratio - val_ratio, 4),
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script_breakdown": script_breakdown,
        "counts": {
            "train": len(train_writers),
            "val": len(val_writers),
            "test": len(test_writers),
            "total": len(train_writers) + len(val_writers) + len(test_writers),
        },
        "train": train_writers,
        "val": val_writers,
        "test": test_writers,
    }


def make_stratified_kfold_split(
    writers_by_script: dict[str, list[str]],
    n_folds: int = 5,
    val_ratio_of_remaining: float = 0.125,
    seed: int = 42,
) -> dict[str, Any]:
    """5-fold tabakalı writer-level CV üretir.

    Her fold'da tüm yazarların %20'si test, kalan %80'inin ~%12.5'i (%10 genel) val,
    gerisi (%70 genel) train olur. 5 fold'un test kümeleri tüm yazarları tam ve ayrık
    olarak kapsar.
    """
    rng = random.Random(seed)
    script_buckets: dict[str, list[list[str]]] = {}

    for script, writers in sorted(writers_by_script.items()):
        shuffled = list(writers)
        rng.shuffle(shuffled)
        buckets: list[list[str]] = [[] for _ in range(n_folds)]
        for idx, w in enumerate(shuffled):
            buckets[idx % n_folds].append(w)
        script_buckets[script] = [sorted(b) for b in buckets]

    folds: list[dict[str, Any]] = []
    for fold_idx in range(n_folds):
        fold_rng = random.Random(seed + 1000 + fold_idx)
        train_w: list[str] = []
        val_w: list[str] = []
        test_w: list[str] = []

        for script, buckets in sorted(script_buckets.items()):
            te = list(buckets[fold_idx])
            remaining = [w for i, b in enumerate(buckets) if i != fold_idx for w in b]
            fold_rng.shuffle(remaining)
            n_val = max(1, round(len(remaining) * val_ratio_of_remaining))
            va = sorted(remaining[:n_val])
            tr = sorted(remaining[n_val:])

            train_w.extend(tr)
            val_w.extend(va)
            test_w.extend(te)

        train_w.sort()
        val_w.sort()
        test_w.sort()
        assert verify_no_writer_leakage(set(train_w), set(val_w), set(test_w))

        folds.append(
            {
                "fold": fold_idx,
                "counts": {"train": len(train_w), "val": len(val_w), "test": len(test_w)},
                "train": train_w,
                "val": val_w,
                "test": test_w,
            }
        )

    return {
        "version": "bhsig260_v1",
        "strategy": f"stratified_writer_{n_folds}fold_cv",
        "n_folds": n_folds,
        "seed": seed,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "folds": folds,
    }


def make_cedar_smoke_split(
    cedar_writers: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    """Yerel CPU smoke-test için küçük (8 yazarlık: 4 train / 2 val / 2 test) CEDAR bölmesi."""
    rng = random.Random(seed)
    shuffled = list(cedar_writers)
    rng.shuffle(shuffled)
    subset = shuffled[:8]
    train_w = sorted(subset[:4])
    val_w = sorted(subset[4:6])
    test_w = sorted(subset[6:8])
    assert verify_no_writer_leakage(set(train_w), set(val_w), set(test_w))

    return {
        "version": "cedar_smoke_v1",
        "strategy": "smoke_test_writer_subset",
        "seed": seed,
        "note": "Yalnizca yerel CPU smoke-test icindir; gercek egitimde kullanilmaz.",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "counts": {"train": len(train_w), "val": len(val_w), "test": len(test_w)},
        "train": train_w,
        "val": val_w,
        "test": test_w,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tabakalı writer-level split üretici.")
    parser.add_argument("--bhsig-dir", type=Path, default=Path("data/BHSig260"))
    parser.add_argument("--cedar-dir", type=Path, default=Path("data/CEDAR"))
    parser.add_argument("--out-dir", type=Path, default=Path("splits"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    bhsig_samples = BHSig260Dataset(args.bhsig_dir).load_samples()
    writers_by_script = _group_writers_by_script(bhsig_samples)

    holdout = make_stratified_holdout_split(writers_by_script, seed=args.seed)
    holdout_path = args.out_dir / f"bhsig260_v1_seed{args.seed}.json"
    holdout_path.write_text(json.dumps(holdout, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Kaydedildi: {holdout_path} -> {holdout['counts']} ({holdout['script_breakdown']})")

    kfold = make_stratified_kfold_split(writers_by_script, n_folds=5, seed=args.seed)
    kfold_path = args.out_dir / f"bhsig260_v1_5fold_seed{args.seed}.json"
    kfold_path.write_text(json.dumps(kfold, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Kaydedildi: {kfold_path} -> 5 fold (her fold: {kfold['folds'][0]['counts']})")

    if args.cedar_dir.exists():
        cedar_samples = CEDARDataset(args.cedar_dir).load_samples()
        cedar_writers = sorted({s.writer_id for s in cedar_samples})
        smoke = make_cedar_smoke_split(cedar_writers, seed=args.seed)
        smoke_path = args.out_dir / f"cedar_smoke_seed{args.seed}.json"
        smoke_path.write_text(json.dumps(smoke, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Kaydedildi: {smoke_path} -> {smoke['counts']}")


if __name__ == "__main__":
    main()
