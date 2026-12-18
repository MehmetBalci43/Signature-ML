"""M4 — Validation-Only Shrinkage Kalibrasyonu ve Öncesi/Sonrası Karşılaştırma Betiği.

Kırmızı Çizgi (MLOps Kuralı):
  - `d_intra_global`, en iyi `alpha` ve karar eşiği YALNIZCA BHSig260 `val` setinde seçilir.
  - `test` ve `CEDAR` setlerine yalnızca bu sabit parametreler uygulanır.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_baseline import _fmt_pct, _get_git_commit, extract_embeddings  # noqa: E402
from src.dataset import BHSig260Dataset, CEDARDataset, SignatureSample  # noqa: E402
from src.inference import (  # noqa: E402
    CalibrationConfig,
    SignatureVerifier,
    compute_calibrated_score,
)
from src.metrics import (  # noqa: E402
    compute_d_intra,
    compute_dissimilarity_scores,
    compute_roc_eer,
    evaluate_at_threshold,
)
from src.model import build_encoder_from_config  # noqa: E402
from src.preprocess import build_default_preprocessor  # noqa: E402


def _precompute_trials(
    embeddings_by_sample_id: dict[str, np.ndarray],
    samples: list[SignatureSample],
    k_refs: int,
    n_repeats: int,
    forgery_type: str,
    score_mode: str,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Her tekrar için (raw_scores, d_intras_per_query, labels) üçlülerini önceden hesaplar.

    Böylece farklı `alpha` değerleri aynı 30 tekrar üzerinde milisaniyeler içinde kıyaslanır.
    """
    gen_by_w: dict[str, list[np.ndarray]] = defaultdict(list)
    forg_by_w: dict[str, list[np.ndarray]] = defaultdict(list)
    for s in samples:
        if s.sample_id not in embeddings_by_sample_id:
            continue
        if s.is_genuine:
            gen_by_w[s.writer_id].append(embeddings_by_sample_id[s.sample_id])
        else:
            forg_by_w[s.writer_id].append(embeddings_by_sample_id[s.sample_id])

    writers = sorted(
        w
        for w in gen_by_w
        if len(gen_by_w[w]) > k_refs and (forgery_type == "random" or len(forg_by_w[w]) > 0)
    )
    gen_arr = {w: np.stack(gen_by_w[w], axis=0) for w in writers}
    forg_arr = {w: np.stack(forg_by_w[w], axis=0) for w in writers if len(forg_by_w[w]) > 0}

    rng = np.random.default_rng(seed)
    trials: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for _ in range(n_repeats):
        s_list: list[np.ndarray] = []
        d_list: list[np.ndarray] = []
        y_list: list[np.ndarray] = []

        for w in writers:
            w_gen = gen_arr[w]
            perm = rng.permutation(w_gen.shape[0])
            refs = w_gen[perm[:k_refs]]
            pos = w_gen[perm[k_refs:]]

            if forgery_type == "skilled":
                neg = forg_arr[w]
            else:
                others = [ow for ow in writers if ow != w]
                chosen = rng.choice(others, size=pos.shape[0], replace=True)
                neg = np.stack(
                    [gen_arr[ow][int(rng.integers(0, gen_arr[ow].shape[0]))] for ow in chosen],
                    axis=0,
                )

            queries = np.concatenate([pos, neg], axis=0)
            labels = np.concatenate(
                [np.ones(pos.shape[0], dtype=np.int32), np.zeros(neg.shape[0], dtype=np.int32)]
            )
            raw_scores = compute_dissimilarity_scores(refs, queries, score_mode=score_mode)
            d_intra = compute_d_intra(refs)

            s_list.append(raw_scores)
            d_list.append(np.full_like(raw_scores, fill_value=d_intra, dtype=np.float64))
            y_list.append(labels)

        trials.append(
            (np.concatenate(s_list), np.concatenate(d_list), np.concatenate(y_list))
        )
    return trials


def _eval_trials_with_shrinkage(
    trials: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    d_intra_global: float,
    alpha: float,
    fixed_threshold: float | None = None,
) -> dict[str, float]:
    eers: list[float] = []
    aucs: list[float] = []
    ths: list[float] = []
    fars: list[float] = []
    frrs: list[float] = []
    hters: list[float] = []

    for raw_scores, d_intras, labels in trials:
        d_eff = alpha * d_intras + (1.0 - alpha) * d_intra_global
        cal_scores = raw_scores / np.maximum(d_eff, 1e-4)
        eer, th, auc = compute_roc_eer(cal_scores, labels)
        used_th = float(fixed_threshold) if fixed_threshold is not None else th
        far, frr, hter = evaluate_at_threshold(cal_scores, labels, used_th)
        eers.append(eer)
        aucs.append(auc)
        ths.append(used_th)
        fars.append(far)
        frrs.append(frr)
        hters.append(hter)

    return {
        "eer_global": float(np.mean(eers)),
        "eer_global_std": float(np.std(eers)),
        "roc_auc": float(np.mean(aucs)),
        "threshold_used": float(np.mean(ths)),
        "far": float(np.mean(fars)),
        "frr": float(np.mean(frrs)),
        "hter": float(np.mean(hters)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="M4 Validation-Only Shrinkage Kalibrasyonu.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/m3_resnet18/best.pt"))
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--out", type=Path, default=Path("runs/m3_resnet18/calibration.json"))
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["experiment"]["seed"])
    prep_cfg = cfg["preprocess"]
    eval_cfg = cfg["evaluation"]
    ds_cfg = cfg["dataset"]

    k_refs_list = [int(k) for k in eval_cfg.get("k_refs", [3, 5])]
    n_repeats = int(eval_cfg.get("n_repeats", 30))
    score_mode = str(eval_cfg.get("score_mode", "hybrid"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    encoder = build_encoder_from_config(ckpt.get("config", cfg)["model"], use_projection=True).to(device)
    encoder.load_state_dict(ckpt["model_state_dict"])
    encoder.eval()

    preprocessor = build_default_preprocessor(prep_cfg)
    cfg_hash = preprocessor.config_hash()
    cache_root = Path(prep_cfg.get("cache_dir", "cache"))

    splits = json.loads(Path(ds_cfg["splits_file"]).read_text(encoding="utf-8"))
    val_samples = BHSig260Dataset(ds_cfg["root_dir"], writer_ids=splits["val"]).load_samples()
    test_samples = BHSig260Dataset(ds_cfg["root_dir"], writer_ids=splits["test"]).load_samples()
    cedar_samples = CEDARDataset(ds_cfg["external_test_dir"]).load_samples()

    bhsig_cache = cache_root / "bhsig260" / cfg_hash
    cedar_cache = cache_root / "cedar" / cfg_hash

    val_embs = extract_embeddings(encoder, val_samples, preprocessor, bhsig_cache, args.batch_size, device, desc="Val")
    test_embs = extract_embeddings(encoder, test_samples, preprocessor, bhsig_cache, args.batch_size, device, desc="Test")
    cedar_embs = extract_embeddings(encoder, cedar_samples, preprocessor, cedar_cache, args.batch_size, device, desc="CEDAR")

    alphas = [round(a, 2) for a in np.linspace(0.0, 1.0, 21)]
    calibrations_by_k: dict[str, Any] = {}
    comparison_by_k: dict[str, Any] = {}

    for k in k_refs_list:
        val_trials = _precompute_trials(val_embs, val_samples, k, n_repeats, "skilled", score_mode, seed)
        test_skilled_trials = _precompute_trials(test_embs, test_samples, k, n_repeats, "skilled", score_mode, seed)
        test_random_trials = _precompute_trials(test_embs, test_samples, k, n_repeats, "random", score_mode, seed)
        cedar_skilled_trials = _precompute_trials(cedar_embs, cedar_samples, k, n_repeats, "skilled", score_mode, seed)
        cedar_random_trials = _precompute_trials(cedar_embs, cedar_samples, k, n_repeats, "random", score_mode, seed)

        # d_intra_global YALNIZCA validation setinden hesaplanır
        d_intra_global = float(np.mean([d.mean() for _, d, _ in val_trials]))

        # Grid search: en iyi alpha YALNIZCA validation setinde seçilir
        grid_results: list[dict[str, float]] = []
        best_alpha = 0.0
        best_val_res: dict[str, float] | None = None
        for alpha in alphas:
            res = _eval_trials_with_shrinkage(val_trials, d_intra_global, alpha, fixed_threshold=None)
            grid_results.append({"alpha": alpha, "val_eer": round(res["eer_global"], 5), "val_auc": round(res["roc_auc"], 5)})
            if best_val_res is None or res["eer_global"] < best_val_res["eer_global"]:
                best_val_res = res
                best_alpha = alpha

        assert best_val_res is not None
        uncal_val = _eval_trials_with_shrinkage(val_trials, d_intra_global, alpha=0.0, fixed_threshold=None)

        # Öncesi (alpha=0) vs Sonrası (best_alpha) — sabit validation eşiğiyle test & CEDAR
        uncal_test_s = _eval_trials_with_shrinkage(test_skilled_trials, d_intra_global, 0.0, uncal_val["threshold_used"])
        cal_test_s = _eval_trials_with_shrinkage(test_skilled_trials, d_intra_global, best_alpha, best_val_res["threshold_used"])
        cal_test_r = _eval_trials_with_shrinkage(test_random_trials, d_intra_global, best_alpha, best_val_res["threshold_used"])

        uncal_cedar_s = _eval_trials_with_shrinkage(cedar_skilled_trials, d_intra_global, 0.0, uncal_val["threshold_used"])
        cal_cedar_s = _eval_trials_with_shrinkage(cedar_skilled_trials, d_intra_global, best_alpha, best_val_res["threshold_used"])
        cal_cedar_r = _eval_trials_with_shrinkage(cedar_random_trials, d_intra_global, best_alpha, best_val_res["threshold_used"])

        cal_cfg = CalibrationConfig(
            alpha=best_alpha,
            d_intra_global=round(d_intra_global, 6),
            lower_threshold=round(best_val_res["threshold_used"], 6),
            upper_threshold=round(best_val_res["threshold_used"], 6),
            k_refs=k,
            score_mode=score_mode,
        )
        calibrations_by_k[f"k={k}"] = cal_cfg.to_dict()
        comparison_by_k[f"k={k}"] = {
            "d_intra_global": round(d_intra_global, 6),
            "best_alpha": best_alpha,
            "uncalibrated": {
                "val_skilled": uncal_val,
                "test_skilled": uncal_test_s,
                "cedar_skilled": uncal_cedar_s,
            },
            "calibrated": {
                "val_skilled": best_val_res,
                "test_skilled": cal_test_s,
                "test_random": cal_test_r,
                "cedar_skilled": cal_cedar_s,
                "cedar_random": cal_cedar_r,
            },
            "alpha_grid": grid_results,
        }

        print(f"\n================ M4 SHRINKAGE KALİBRASYON (k={k}) ================")
        print(f"  d_intra_global (val) : {d_intra_global:.5f} | En iyi alpha (val): {best_alpha:.2f} | Eşik: {best_val_res['threshold_used']:.4f}")
        print(f"  BHSig260 Val  (Skilled) : {_fmt_pct(uncal_val['eer_global'])} -> {_fmt_pct(best_val_res['eer_global'])} (AUC {uncal_val['roc_auc']:.4f} -> {best_val_res['roc_auc']:.4f})")
        print(f"  BHSig260 Test (Skilled) : {_fmt_pct(uncal_test_s['eer_global'])} -> {_fmt_pct(cal_test_s['eer_global'])} (AUC {uncal_test_s['roc_auc']:.4f} -> {cal_test_s['roc_auc']:.4f}, HTER {cal_test_s['hter']*100:.2f}%)")
        print(f"  BHSig260 Test (Random)  : EER={_fmt_pct(cal_test_r['eer_global'])} (AUC {cal_test_r['roc_auc']:.4f})")
        print(f"  CEDAR ZeroShot(Skilled) : {_fmt_pct(uncal_cedar_s['eer_global'])} -> {_fmt_pct(cal_cedar_s['eer_global'])} (AUC {uncal_cedar_s['roc_auc']:.4f} -> {cal_cedar_s['roc_auc']:.4f})")
        print(f"  CEDAR ZeroShot(Random)  : EER={_fmt_pct(cal_cedar_r['eer_global'])} (AUC {cal_cedar_r['roc_auc']:.4f})")

    # CPU gecikme ölçümü (3 referans + 1 test uçtan uca)
    bundle = {
        "version": "m4_v1",
        "source_checkpoint": str(args.checkpoint),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "preprocess_hash": cfg_hash,
        "calibrations_by_k": calibrations_by_k,
        "comparison_by_k": comparison_by_k,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    # configs/base.yaml varsayılan yolu olan runs/calibration.json kopyasını da güncelle
    default_cal_path = Path(eval_cfg.get("calibration_file", "runs/calibration.json"))
    default_cal_path.parent.mkdir(parents=True, exist_ok=True)
    default_cal_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    # Uçtan uca CPU gecikmesi ölç (5 tekrar ortalaması)
    verifier = SignatureVerifier(args.checkpoint, args.out, device="cpu")
    w0 = sorted({s.writer_id for s in test_samples})[0]
    w0_gen = [s.path for s in test_samples if s.writer_id == w0 and s.is_genuine]
    w0_forg = [s.path for s in test_samples if s.writer_id == w0 and not s.is_genuine]
    latencies: list[float] = []
    for _ in range(5):
        res = verifier.verify(w0_gen[:3], w0_forg[0])
        latencies.append(float(res.evidence["elapsed_ms"]))
    mean_ms = float(np.mean(latencies[1:]))  # İlk ısınma hariç ortalama
    bundle["cpu_latency_ms_k3"] = round(mean_ms, 1)
    args.out.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    default_cal_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[CPU Gecikmesi (3 ref + 1 test, ön işleme dahil)]: {mean_ms:.1f} ms")
    print(f"Kalibrasyon kaydedildi: {args.out} ve {default_cal_path}")


if __name__ == "__main__":
    main()
