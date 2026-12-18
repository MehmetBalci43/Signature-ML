"""M2 — Eğitimsiz (ImageNet Pretrained) ResNet18 Baseline Değerlendirme Betiği.

Protokol:
  1. BHSig260 `val` + `test` ve CEDAR (sıfır-atış dış test) için ön işlenmiş önbellekten
     (veya anlık ön işlemeden) L2-normalize ResNet18 gömmeleri çıkarılır.
  2. Karar eşiği YALNIZCA BHSig260 `val` setinde (skilled forgery) seçilir.
  3. Seçilen sabit eşik BHSig260 `test` (skilled + random + dil kırılımı) ve CEDAR
     (skilled + random) üzerine uygulanır.
  4. Sonuçlar `runs/m2_baseline/summary.json` olarak kaydedilir.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import BHSig260Dataset, CEDARDataset, SignatureSample  # noqa: E402
from src.metrics import evaluate_verification_protocol  # noqa: E402
from src.model import SignatureEncoder, preprocess_gray_to_tensor  # noqa: E402
from src.preprocess import (  # noqa: E402
    Preprocessor,
    build_default_preprocessor,
    read_image_unicode,
)


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:  # noqa: BLE001
        return "unknown"


@torch.inference_mode()
def extract_embeddings(
    encoder: SignatureEncoder,
    samples: list[SignatureSample],
    preprocessor: Preprocessor,
    cache_dir: Path | None,
    batch_size: int = 64,
    device: torch.device = torch.device("cpu"),
    desc: str = "Embedding",
) -> dict[str, np.ndarray]:
    encoder.eval()
    embeddings: dict[str, np.ndarray] = {}

    batch_tensors: list[torch.Tensor] = []
    batch_ids: list[str] = []

    def _flush() -> None:
        if not batch_tensors:
            return
        x = torch.stack(batch_tensors, dim=0).to(device)
        embs = encoder(x).cpu().numpy().astype(np.float32)
        for sid, vec in zip(batch_ids, embs):
            embeddings[sid] = vec
        batch_tensors.clear()
        batch_ids.clear()

    for sample in tqdm(samples, desc=desc, unit="img"):
        npy_path = (cache_dir / f"{sample.sample_id}.npy") if cache_dir is not None else None
        if npy_path is not None and npy_path.exists():
            gray = np.load(npy_path)
        else:
            raw = read_image_unicode(sample.path)
            gray, _ = preprocessor(raw)

        batch_tensors.append(preprocess_gray_to_tensor(gray))
        batch_ids.append(sample.sample_id)
        if len(batch_tensors) >= batch_size:
            _flush()

    _flush()
    return embeddings


def _fmt_pct(val: float, std: float | None = None) -> str:
    if std is None:
        return f"{val * 100:.2f}%"
    return f"{val * 100:.2f}% ± {std * 100:.2f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description="M2 Eğitimsiz ResNet18 Baseline Değerlendirmesi.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-repeats", type=int, default=None, help="Config'deki n_repeats değerini ezer.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/m2_baseline"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["experiment"]["seed"])
    prep_cfg = cfg["preprocess"]
    eval_cfg = cfg["evaluation"]
    ds_cfg = cfg["dataset"]

    k_refs_list: list[int] = [int(k) for k in eval_cfg.get("k_refs", [3, 5])]
    n_repeats: int = args.n_repeats or int(eval_cfg.get("n_repeats", 30))
    score_mode: str = str(eval_cfg.get("score_mode", "hybrid"))

    preprocessor = build_default_preprocessor(prep_cfg)
    cfg_hash = preprocessor.config_hash()
    cache_root = Path(prep_cfg.get("cache_dir", "cache"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device} | Config hash: {cfg_hash} | score_mode: {score_mode} | n_repeats: {n_repeats}")

    # M2 baseline: saf ImageNet ResNet18 (rastgele başlatılmış projeksiyon kafası olmadan 512-d L2-norm)
    encoder = SignatureEncoder(
        backbone=str(cfg["model"].get("backbone", "resnet18")),
        pretrained=True,
        use_projection=False,
    ).to(device)

    splits = json.loads(Path(ds_cfg["splits_file"]).read_text(encoding="utf-8"))
    bhsig_root = Path(ds_cfg["root_dir"])
    cedar_root = Path(ds_cfg["external_test_dir"])

    val_samples = BHSig260Dataset(bhsig_root, writer_ids=splits["val"]).load_samples()
    test_samples = BHSig260Dataset(bhsig_root, writer_ids=splits["test"]).load_samples()
    cedar_samples = CEDARDataset(cedar_root).load_samples()

    t0 = time.perf_counter()
    bhsig_cache = cache_root / "bhsig260" / cfg_hash
    cedar_cache = cache_root / "cedar" / cfg_hash

    val_embs = extract_embeddings(
        encoder, val_samples, preprocessor, bhsig_cache, args.batch_size, device, desc="BHSig260 Val"
    )
    test_embs = extract_embeddings(
        encoder, test_samples, preprocessor, bhsig_cache, args.batch_size, device, desc="BHSig260 Test"
    )
    cedar_embs = extract_embeddings(
        encoder, cedar_samples, preprocessor, cedar_cache, args.batch_size, device, desc="CEDAR Zero-Shot"
    )
    embed_sec = time.perf_counter() - t0

    results: dict[str, Any] = {
        "run_id": "RUN-001",
        "milestone": "M2",
        "description": "ImageNet-pretrained ResNet18 (untrained baseline, 512-d L2-norm)",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "config": str(args.config),
        "preprocess_hash": cfg_hash,
        "device": str(device),
        "seed": seed,
        "score_mode": score_mode,
        "n_repeats": n_repeats,
        "embed_elapsed_sec": round(embed_sec, 2),
        "metrics_by_k": {},
    }

    for k in k_refs_list:
        # 1. Eşik YALNIZCA validation setinde (skilled) seçilir
        val_skilled = evaluate_verification_protocol(
            val_embs, val_samples, k_refs=k, n_repeats=n_repeats,
            forgery_type="skilled", score_mode=score_mode, fixed_threshold=None, seed=seed,
        )
        val_threshold = val_skilled.threshold_used

        val_random = evaluate_verification_protocol(
            val_embs, val_samples, k_refs=k, n_repeats=n_repeats,
            forgery_type="random", score_mode=score_mode, fixed_threshold=val_threshold, seed=seed,
        )

        # 2. Sabit eşik BHSig260 test setine uygulanır (all, bengali, hindi)
        test_skilled = evaluate_verification_protocol(
            test_embs, test_samples, k_refs=k, n_repeats=n_repeats,
            forgery_type="skilled", score_mode=score_mode, fixed_threshold=val_threshold, seed=seed,
        )
        test_random = evaluate_verification_protocol(
            test_embs, test_samples, k_refs=k, n_repeats=n_repeats,
            forgery_type="random", score_mode=score_mode, fixed_threshold=val_threshold, seed=seed,
        )
        test_bengali = evaluate_verification_protocol(
            test_embs, test_samples, k_refs=k, n_repeats=n_repeats,
            forgery_type="skilled", score_mode=score_mode, fixed_threshold=val_threshold,
            script_subset="bengali", seed=seed,
        )
        test_hindi = evaluate_verification_protocol(
            test_embs, test_samples, k_refs=k, n_repeats=n_repeats,
            forgery_type="skilled", score_mode=score_mode, fixed_threshold=val_threshold,
            script_subset="hindi", seed=seed,
        )

        # 3. Sıfır-atış CEDAR dış testi (aynı val eşiği uygulanır)
        cedar_skilled = evaluate_verification_protocol(
            cedar_embs, cedar_samples, k_refs=k, n_repeats=n_repeats,
            forgery_type="skilled", score_mode=score_mode, fixed_threshold=val_threshold, seed=seed,
        )
        cedar_random = evaluate_verification_protocol(
            cedar_embs, cedar_samples, k_refs=k, n_repeats=n_repeats,
            forgery_type="random", score_mode=score_mode, fixed_threshold=val_threshold, seed=seed,
        )

        results["metrics_by_k"][f"k={k}"] = {
            "val_skilled": val_skilled.to_dict(),
            "val_random": val_random.to_dict(),
            "test_skilled": test_skilled.to_dict(),
            "test_random": test_random.to_dict(),
            "test_skilled_bengali": test_bengali.to_dict(),
            "test_skilled_hindi": test_hindi.to_dict(),
            "cedar_zero_shot_skilled": cedar_skilled.to_dict(),
            "cedar_zero_shot_random": cedar_random.to_dict(),
        }

        print(f"\n================ M2 BASELINE (k={k}, {n_repeats} tekrar, {score_mode}) ================")
        print(f"  Val eşiği (skilled)     : {val_threshold:.4f}")
        print(
            f"  BHSig260 Val  (Skilled) : EER_global={_fmt_pct(val_skilled.eer_global, val_skilled.eer_global_std)} | "
            f"EER_user={_fmt_pct(val_skilled.eer_per_user, val_skilled.eer_per_user_std)} | AUC={val_skilled.roc_auc:.4f}"
        )
        print(
            f"  BHSig260 Test (Skilled) : EER_global={_fmt_pct(test_skilled.eer_global, test_skilled.eer_global_std)} | "
            f"EER_user={_fmt_pct(test_skilled.eer_per_user, test_skilled.eer_per_user_std)} | AUC={test_skilled.roc_auc:.4f} | "
            f"HTER@val_th={_fmt_pct(test_skilled.hter_at_threshold)}"
        )
        print(
            f"    ├─ Bengali  (Skilled) : EER_global={_fmt_pct(test_bengali.eer_global, test_bengali.eer_global_std)} | AUC={test_bengali.roc_auc:.4f}"
        )
        print(
            f"    └─ Hindi    (Skilled) : EER_global={_fmt_pct(test_hindi.eer_global, test_hindi.eer_global_std)} | AUC={test_hindi.roc_auc:.4f}"
        )
        print(
            f"  BHSig260 Test (Random)  : EER_global={_fmt_pct(test_random.eer_global, test_random.eer_global_std)} | AUC={test_random.roc_auc:.4f}"
        )
        print(
            f"  CEDAR ZeroShot (Skilled): EER_global={_fmt_pct(cedar_skilled.eer_global, cedar_skilled.eer_global_std)} | "
            f"EER_user={_fmt_pct(cedar_skilled.eer_per_user, cedar_skilled.eer_per_user_std)} | AUC={cedar_skilled.roc_auc:.4f}"
        )
        print(
            f"  CEDAR ZeroShot (Random) : EER_global={_fmt_pct(cedar_random.eer_global, cedar_random.eer_global_std)} | AUC={cedar_random.roc_auc:.4f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nÖzet kaydedildi: {summary_path} (gömme süresi: {embed_sec:.1f}s)")


if __name__ == "__main__":
    main()
