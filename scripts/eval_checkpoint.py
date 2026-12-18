"""Eğitilmiş checkpoint (.pt) için BHSig260 Val/Test + CEDAR Zero-Shot değerlendirme betiği (M3/M5).

M2 baseline ile birebir aynı 30 tekrarlı k-ref protokolünü uygular:
  - Eşik YALNIZCA BHSig260 val setinde (skilled forgery) seçilir.
  - Sabit eşik BHSig260 test (skilled, random, Bengali, Hindi) ve CEDAR (zero-shot) üzerine uygulanır.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_baseline import _fmt_pct, _get_git_commit, extract_embeddings  # noqa: E402
from src.dataset import BHSig260Dataset, CEDARDataset  # noqa: E402
from src.metrics import evaluate_verification_protocol  # noqa: E402
from src.model import build_encoder_from_config  # noqa: E402
from src.preprocess import build_default_preprocessor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Eğitilmiş checkpoint değerlendirme betiği.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="best.pt checkpoint yolu.")
    parser.add_argument("--config", type=Path, default=None, help="Opsiyonel; verilmezse checkpoint içindeki config kullanılır.")
    parser.add_argument("--bhsig-dir", type=Path, default=None)
    parser.add_argument("--cedar-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-repeats", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    if args.config is not None:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    elif "config" in ckpt:
        cfg = ckpt["config"]
    else:
        cfg = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))

    seed = int(cfg["experiment"].get("seed", 42))
    prep_cfg = cfg["preprocess"]
    eval_cfg = cfg["evaluation"]
    ds_cfg = cfg["dataset"]

    k_refs_list = [int(k) for k in eval_cfg.get("k_refs", [3, 5])]
    n_repeats = args.n_repeats or int(eval_cfg.get("n_repeats", 30))
    score_mode = str(eval_cfg.get("score_mode", "hybrid"))

    preprocessor = build_default_preprocessor(prep_cfg)
    cfg_hash = preprocessor.config_hash()
    cache_root = args.cache_dir or Path(prep_cfg.get("cache_dir", "cache"))

    encoder = build_encoder_from_config(cfg["model"], use_projection=True).to(device)
    encoder.load_state_dict(ckpt["model_state_dict"])
    encoder.eval()

    splits = json.loads(Path(ds_cfg["splits_file"]).read_text(encoding="utf-8"))
    bhsig_root = args.bhsig_dir or Path(ds_cfg["root_dir"])
    cedar_root = args.cedar_dir or Path(ds_cfg.get("external_test_dir", "data/CEDAR"))

    val_samples = BHSig260Dataset(bhsig_root, writer_ids=splits["val"]).load_samples()
    test_samples = BHSig260Dataset(bhsig_root, writer_ids=splits["test"]).load_samples()
    cedar_samples = CEDARDataset(cedar_root).load_samples() if cedar_root.exists() else []

    t0 = time.perf_counter()
    bhsig_cache = cache_root / "bhsig260" / cfg_hash
    cedar_cache = cache_root / "cedar" / cfg_hash

    val_embs = extract_embeddings(encoder, val_samples, preprocessor, bhsig_cache, args.batch_size, device, desc="BHSig260 Val")
    test_embs = extract_embeddings(encoder, test_samples, preprocessor, bhsig_cache, args.batch_size, device, desc="BHSig260 Test")
    cedar_embs = (
        extract_embeddings(encoder, cedar_samples, preprocessor, cedar_cache, args.batch_size, device, desc="CEDAR Zero-Shot")
        if cedar_samples
        else {}
    )
    embed_sec = time.perf_counter() - t0

    results: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "preprocess_hash": cfg_hash,
        "device": str(device),
        "seed": seed,
        "score_mode": score_mode,
        "n_repeats": n_repeats,
        "embed_elapsed_sec": round(embed_sec, 2),
        "metrics_by_k": {},
    }

    for k in k_refs_list:
        val_skilled = evaluate_verification_protocol(
            val_embs, val_samples, k_refs=k, n_repeats=n_repeats,
            forgery_type="skilled", score_mode=score_mode, fixed_threshold=None, seed=seed,
        )
        val_th = val_skilled.threshold_used
        test_skilled = evaluate_verification_protocol(
            test_embs, test_samples, k_refs=k, n_repeats=n_repeats,
            forgery_type="skilled", score_mode=score_mode, fixed_threshold=val_th, seed=seed,
        )
        test_random = evaluate_verification_protocol(
            test_embs, test_samples, k_refs=k, n_repeats=n_repeats,
            forgery_type="random", score_mode=score_mode, fixed_threshold=val_th, seed=seed,
        )
        test_bengali = evaluate_verification_protocol(
            test_embs, test_samples, k_refs=k, n_repeats=n_repeats,
            forgery_type="skilled", score_mode=score_mode, fixed_threshold=val_th,
            script_subset="bengali", seed=seed,
        )
        test_hindi = evaluate_verification_protocol(
            test_embs, test_samples, k_refs=k, n_repeats=n_repeats,
            forgery_type="skilled", score_mode=score_mode, fixed_threshold=val_th,
            script_subset="hindi", seed=seed,
        )

        entry: dict[str, Any] = {
            "val_skilled": val_skilled.to_dict(),
            "test_skilled": test_skilled.to_dict(),
            "test_random": test_random.to_dict(),
            "test_skilled_bengali": test_bengali.to_dict(),
            "test_skilled_hindi": test_hindi.to_dict(),
        }

        print(f"\n================ CHECKPOINT EVAL (k={k}, epoch={results['checkpoint_epoch']}) ================")
        print(f"  Val eşiği (skilled)     : {val_th:.4f}")
        print(
            f"  BHSig260 Val  (Skilled) : EER_global={_fmt_pct(val_skilled.eer_global, val_skilled.eer_global_std)} | "
            f"EER_user={_fmt_pct(val_skilled.eer_per_user, val_skilled.eer_per_user_std)} | AUC={val_skilled.roc_auc:.4f}"
        )
        print(
            f"  BHSig260 Test (Skilled) : EER_global={_fmt_pct(test_skilled.eer_global, test_skilled.eer_global_std)} | "
            f"EER_user={_fmt_pct(test_skilled.eer_per_user, test_skilled.eer_per_user_std)} | AUC={test_skilled.roc_auc:.4f} | "
            f"HTER@val_th={_fmt_pct(test_skilled.hter_at_threshold)}"
        )
        print(f"  BHSig260 Test (Random)  : EER_global={_fmt_pct(test_random.eer_global, test_random.eer_global_std)} | AUC={test_random.roc_auc:.4f}")

        if cedar_samples:
            cedar_skilled = evaluate_verification_protocol(
                cedar_embs, cedar_samples, k_refs=k, n_repeats=n_repeats,
                forgery_type="skilled", score_mode=score_mode, fixed_threshold=val_th, seed=seed,
            )
            cedar_random = evaluate_verification_protocol(
                cedar_embs, cedar_samples, k_refs=k, n_repeats=n_repeats,
                forgery_type="random", score_mode=score_mode, fixed_threshold=val_th, seed=seed,
            )
            entry["cedar_zero_shot_skilled"] = cedar_skilled.to_dict()
            entry["cedar_zero_shot_random"] = cedar_random.to_dict()
            print(
                f"  CEDAR ZeroShot (Skilled): EER_global={_fmt_pct(cedar_skilled.eer_global, cedar_skilled.eer_global_std)} | "
                f"EER_user={_fmt_pct(cedar_skilled.eer_per_user, cedar_skilled.eer_per_user_std)} | AUC={cedar_skilled.roc_auc:.4f}"
            )
            print(
                f"  CEDAR ZeroShot (Random) : EER_global={_fmt_pct(cedar_random.eer_global, cedar_random.eer_global_std)} | AUC={cedar_random.roc_auc:.4f}"
            )

        results["metrics_by_k"][f"k={k}"] = entry

    out_dir = args.output_dir or (args.checkpoint.parent.parent / "eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "eval_summary.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nÖzet kaydedildi: {out_path}")


if __name__ == "__main__":
    main()
