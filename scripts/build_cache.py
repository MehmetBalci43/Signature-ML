"""Ön işleme önbelleği (.npy uint8 + SHA-256 config hash) üretici (M1).

Kullanım:
  python scripts/build_cache.py --config configs/base.yaml --dataset bhsig260
  python scripts/build_cache.py --config configs/base.yaml --dataset cedar
  python scripts/build_cache.py --config configs/base.yaml --dataset all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import BHSig260Dataset, CEDARDataset, SignatureSample  # noqa: E402
from src.preprocess import (  # noqa: E402
    Preprocessor,
    build_default_preprocessor,
    read_image_unicode,
)


def _process_one(
    sample: SignatureSample,
    preprocessor: Preprocessor,
    out_dir: Path,
    overwrite: bool,
) -> tuple[str, str, dict[str, Any] | None]:
    out_path = out_dir / f"{sample.sample_id}.npy"
    if out_path.exists() and not overwrite:
        return sample.sample_id, "skipped", None

    img = read_image_unicode(sample.path)
    processed, meta = preprocessor(img)
    np.save(out_path, processed)
    return sample.sample_id, "written", meta


def build_cache_for_dataset(
    dataset_name: str,
    samples: list[SignatureSample],
    preprocessor: Preprocessor,
    cache_root: Path,
    workers: int = 4,
    overwrite: bool = False,
    limit: int | None = None,
) -> Path:
    cfg_hash = preprocessor.config_hash()
    out_dir = cache_root / dataset_name / cfg_hash
    out_dir.mkdir(parents=True, exist_ok=True)

    target_samples = samples[:limit] if limit is not None else samples
    t0 = time.perf_counter()
    written = 0
    skipped = 0
    errors: list[str] = []

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [
            pool.submit(_process_one, sample, preprocessor, out_dir, overwrite)
            for sample in target_samples
        ]
        for fut in tqdm(futures, desc=f"Cache [{dataset_name}/{cfg_hash}]", unit="img"):
            try:
                _, status, _ = fut.result()
                if status == "written":
                    written += 1
                else:
                    skipped += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))

    elapsed = time.perf_counter() - t0
    manifest = {
        "dataset": dataset_name,
        "config_hash": cfg_hash,
        "steps": [
            {"name": step.name, "params": step.get_params()}
            for step in preprocessor.steps
        ],
        "total_requested": len(target_samples),
        "written": written,
        "skipped": skipped,
        "errors": errors[:20],
        "error_count": len(errors),
        "elapsed_sec": round(elapsed, 2),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[{dataset_name}] Tamamlandı: {written} yazıldı, {skipped} atlandı, "
        f"{len(errors)} hata ({elapsed:.1f}s) -> {out_dir}"
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="İmza ön işleme .npy önbellek üreticisi.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument(
        "--dataset",
        choices=["bhsig260", "cedar", "all"],
        default="all",
        help="Önbelleklenecek veri seti.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Hızlı test için örnek sınırı.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    prep_cfg = cfg.get("preprocess", {})
    cache_root = Path(prep_cfg.get("cache_dir", "cache"))
    preprocessor = build_default_preprocessor(prep_cfg)

    ds_cfg = cfg.get("dataset", {})
    if args.dataset in ("bhsig260", "all"):
        bhsig_dir = Path(ds_cfg.get("root_dir", "data/BHSig260"))
        if bhsig_dir.exists():
            samples = BHSig260Dataset(bhsig_dir).load_samples()
            build_cache_for_dataset(
                "bhsig260",
                samples,
                preprocessor,
                cache_root,
                workers=args.workers,
                overwrite=args.overwrite,
                limit=args.limit,
            )
        else:
            print(f"[UYARI] BHSig260 bulunamadı: {bhsig_dir}")

    if args.dataset in ("cedar", "all"):
        cedar_dir = Path(ds_cfg.get("external_test_dir", "data/CEDAR"))
        if cedar_dir.exists():
            samples = CEDARDataset(cedar_dir).load_samples()
            build_cache_for_dataset(
                "cedar",
                samples,
                preprocessor,
                cache_root,
                workers=args.workers,
                overwrite=args.overwrite,
                limit=args.limit,
            )
        else:
            print(f"[UYARI] CEDAR bulunamadı: {cedar_dir}")


if __name__ == "__main__":
    main()
