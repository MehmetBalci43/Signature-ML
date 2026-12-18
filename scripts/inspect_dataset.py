"""BHSig260 ve CEDAR veri setlerini doğrulayan inceleme betiği (M1).

Kontrol edilenler:
  - Toplam yazar ve görüntü sayıları (dil bazlı kırılım)
  - Yazar başına gerçek (genuine) ve sahte (forgery) dağılım anomalileri
  - Desene uymayan/beklenmeyen dosyalar
  - Bozuk veya okunamayan görüntüler (isteğe bağlı tam piksel kontrolü)
  - Görüntü boyut (genişlik, yükseklik, en-boy oranı) istatistikleri
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (  # noqa: E402
    IMAGE_EXTENSIONS,
    BHSig260Dataset,
    CEDARDataset,
    SignatureSample,
)


def inspect_dataset(
    name: str,
    root_dir: Path,
    samples: list[SignatureSample],
    expected_genuine: int,
    expected_forgery: int,
    verify_images: bool = True,
) -> dict[str, Any]:
    all_image_files = [
        p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    matched_paths = {s.path.resolve() for s in samples}
    unmatched_files = [
        str(p.relative_to(root_dir)) for p in all_image_files if p.resolve() not in matched_paths
    ]

    writers_by_script: dict[str, set[str]] = defaultdict(set)
    counts_by_writer: dict[str, Counter[str]] = defaultdict(Counter)
    for s in samples:
        writers_by_script[s.script].add(s.writer_id)
        counts_by_writer[s.writer_id]["genuine" if s.is_genuine else "forgery"] += 1

    anomalies: list[dict[str, Any]] = []
    for writer_id, cnt in sorted(counts_by_writer.items()):
        g, f = cnt["genuine"], cnt["forgery"]
        if g != expected_genuine or f != expected_forgery:
            anomalies.append(
                {
                    "writer_id": writer_id,
                    "genuine": g,
                    "forgery": f,
                    "expected": [expected_genuine, expected_forgery],
                }
            )

    corrupt_files: list[str] = []
    widths: list[int] = []
    heights: list[int] = []
    modes: Counter[str] = Counter()

    if verify_images:
        for s in samples:
            try:
                with Image.open(s.path) as img:
                    w, h = img.size
                    widths.append(w)
                    heights.append(h)
                    modes[img.mode] += 1
                    img.verify()
            except Exception as exc:  # noqa: BLE001
                corrupt_files.append(f"{s.path}: {exc}")

    report: dict[str, Any] = {
        "dataset": name,
        "root_dir": str(root_dir),
        "total_matched_samples": len(samples),
        "total_image_files_on_disk": len(all_image_files),
        "unmatched_image_files": unmatched_files[:20],
        "unmatched_count": len(unmatched_files),
        "total_writers": len(counts_by_writer),
        "writers_by_script": {k: len(v) for k, v in sorted(writers_by_script.items())},
        "total_genuine": sum(1 for s in samples if s.is_genuine),
        "total_forgery": sum(1 for s in samples if not s.is_genuine),
        "writer_count_anomalies": anomalies,
        "corrupt_files": corrupt_files,
        "image_modes": dict(modes),
    }

    if widths and heights:
        w_arr = np.array(widths, dtype=np.float64)
        h_arr = np.array(heights, dtype=np.float64)
        ar_arr = w_arr / np.maximum(h_arr, 1.0)
        report["resolution_stats"] = {
            "width_min_med_max": [int(w_arr.min()), int(np.median(w_arr)), int(w_arr.max())],
            "height_min_med_max": [int(h_arr.min()), int(np.median(h_arr)), int(h_arr.max())],
            "aspect_ratio_p10_med_p90": [
                round(float(np.percentile(ar_arr, 10)), 2),
                round(float(np.median(ar_arr)), 2),
                round(float(np.percentile(ar_arr, 90)), 2),
            ],
        }

    return report


def print_summary(report: dict[str, Any]) -> None:
    print(f"\n=== {report['dataset'].upper()} ({report['root_dir']}) ===")
    print(f"  Toplam yazar          : {report['total_writers']} {report['writers_by_script']}")
    print(
        f"  Toplam görüntü        : {report['total_matched_samples']} "
        f"(gerçek: {report['total_genuine']}, sahte: {report['total_forgery']})"
    )
    print(f"  Desen dışı dosya      : {report['unmatched_count']}")
    print(f"  Yazar sayı anomalisi  : {len(report['writer_count_anomalies'])}")
    print(f"  Bozuk görüntü         : {len(report['corrupt_files'])}")
    print(f"  Görüntü modları       : {report['image_modes']}")
    if "resolution_stats" in report:
        rs = report["resolution_stats"]
        print(f"  Genişlik (min/med/max): {rs['width_min_med_max']}")
        print(f"  Yükseklik(min/med/max): {rs['height_min_med_max']}")
        print(f"  En/Boy (p10/med/p90)  : {rs['aspect_ratio_p10_med_p90']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BHSig260 ve CEDAR veri seti doğrulama betiği.")
    parser.add_argument("--bhsig-dir", type=Path, default=Path("data/BHSig260"))
    parser.add_argument("--cedar-dir", type=Path, default=Path("data/CEDAR"))
    parser.add_argument("--skip-verify", action="store_true", help="Görüntü açma kontrolünü atla.")
    parser.add_argument("--json-out", type=Path, default=None, help="Raporu JSON olarak kaydet.")
    args = parser.parse_args()

    reports: dict[str, Any] = {}

    if args.bhsig_dir.exists():
        bhsig_samples = BHSig260Dataset(args.bhsig_dir).load_samples()
        reports["bhsig260"] = inspect_dataset(
            name="bhsig260",
            root_dir=args.bhsig_dir,
            samples=bhsig_samples,
            expected_genuine=24,
            expected_forgery=30,
            verify_images=not args.skip_verify,
        )
        print_summary(reports["bhsig260"])
    else:
        print(f"[UYARI] BHSig260 dizini bulunamadı: {args.bhsig_dir}")

    if args.cedar_dir.exists():
        cedar_samples = CEDARDataset(args.cedar_dir).load_samples()
        reports["cedar"] = inspect_dataset(
            name="cedar",
            root_dir=args.cedar_dir,
            samples=cedar_samples,
            expected_genuine=24,
            expected_forgery=24,
            verify_images=not args.skip_verify,
        )
        print_summary(reports["cedar"])
    else:
        print(f"[UYARI] CEDAR dizini bulunamadı: {args.cedar_dir}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nRapor kaydedildi: {args.json_out}")


if __name__ == "__main__":
    main()
