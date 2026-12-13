"""Eğitim giriş noktası (M0 iskeleti, M3'te tam eğitim döngüsü eklenecek).

Kullanım:
    python -m src.train --config configs/base.yaml
    python -m src.train --config configs/base.yaml --resume checkpoints/last.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Signature-ML Faz 1 Eğitim Komutu")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/base.yaml"),
        help="YAML konfigürasyon dosyası yolu.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Kaldığı yerden devam edilecek checkpoint yolu (Colab kopmaları için).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="M0 smoke-test: yalnızca konfigürasyon ve arayüz akışını doğrular.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.config.exists():
        raise FileNotFoundError(f"Konfigürasyon dosyası bulunamadı: {args.config}")

    print(f"[Signature-ML] Config: {args.config}")
    if args.resume:
        print(f"[Signature-ML] Resume checkpoint: {args.resume}")

    if args.dry_run:
        print("[Signature-ML] M0 dry-run başarılı: eğitim giriş noktası hazır.")
        return

    raise NotImplementedError("Tam eğitim döngüsü M3 milestone'unda uygulanacaktır.")


if __name__ == "__main__":
    main()
