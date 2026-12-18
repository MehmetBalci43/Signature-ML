"""P×(K+M) Metric Learning eğitim giriş noktası (M3).

Kullanım:
    python -m src.train --config configs/smoke_test.yaml
    python -m src.train --config configs/base.yaml
    python -m src.train --config configs/base.yaml --resume runs/.../checkpoints/last.pt
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.dataset import (
    BHSig260Dataset,
    CEDARDataset,
    PKBatchSampler,
    SignatureSample,
    verify_no_writer_leakage,
)
from src.losses import build_loss_from_config
from src.metrics import evaluate_verification_protocol
from src.model import SignatureEncoder, build_encoder_from_config, preprocess_gray_to_tensor
from src.preprocess import Preprocessor, build_default_preprocessor, read_image_unicode

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover
    SummaryWriter = None  # type: ignore[assignment]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def augment_signature_gray(gray_uint8: np.ndarray, pad_value: int = 255) -> np.ndarray:
    """İmza kimliğini bozmayan hafif geometrik veri artırma (yalnızca eğitimde).

    - Küçük döndürme (±5°), hafif ölçekleme (0.95..1.05), küçük kaydırma (±%4).
    - ASLA yatay/dikey çevirme (flip) yapılmaz!
    """
    h, w = gray_uint8.shape[:2]
    angle = random.uniform(-5.0, 5.0)
    scale = random.uniform(0.95, 1.05)
    tx = random.uniform(-0.04 * w, 0.04 * w)
    ty = random.uniform(-0.04 * h, 0.04 * h)

    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty

    aug = cv2.warpAffine(
        gray_uint8,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=pad_value,
    )

    # Hafif mürekkep kontrast titreşimi (arka plan 255'te sabit kalır)
    if random.random() < 0.5:
        alpha = random.uniform(0.90, 1.10)
        ink_mask = aug < 245
        if ink_mask.any():
            aug_f = aug.astype(np.float32)
            aug_f[ink_mask] = np.clip(255.0 - (255.0 - aug_f[ink_mask]) * alpha, 0.0, 255.0)
            aug = aug_f.astype(np.uint8)

    return aug


class SignatureTorchDataset(Dataset[tuple[torch.Tensor, int, bool, str]]):
    """Ön işlenmiş `.npy` önbelleğinden (yoksa anlık ön işlemeden) okuyan PyTorch Dataset."""

    def __init__(
        self,
        samples: list[SignatureSample],
        preprocessor: Preprocessor,
        cache_dir: Path | None = None,
        augment: bool = False,
        pad_value: int = 255,
    ) -> None:
        self.samples = samples
        self.preprocessor = preprocessor
        self.cache_dir = cache_dir
        self.augment = augment
        self.pad_value = pad_value

        unique_writers = sorted({s.writer_id for s in samples})
        self.writer_to_idx = {w: i for i, w in enumerate(unique_writers)}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, bool, str]:
        sample = self.samples[idx]
        npy_path = (self.cache_dir / f"{sample.sample_id}.npy") if self.cache_dir is not None else None
        if npy_path is not None and npy_path.exists():
            gray = np.load(npy_path)
        else:
            raw = read_image_unicode(sample.path)
            gray, _ = self.preprocessor(raw)

        if self.augment:
            gray = augment_signature_gray(gray, pad_value=self.pad_value)

        tensor = preprocess_gray_to_tensor(gray)
        return tensor, self.writer_to_idx[sample.writer_id], sample.is_genuine, sample.sample_id


def _load_dataset_samples(
    dataset_name: str,
    root_dir: Path,
    writer_ids: list[str] | set[str],
) -> list[SignatureSample]:
    name = dataset_name.lower()
    if name == "bhsig260":
        return BHSig260Dataset(root_dir, writer_ids=writer_ids).load_samples()
    if name == "cedar":
        return CEDARDataset(root_dir, writer_ids=writer_ids).load_samples()
    raise ValueError(f"Desteklenmeyen veri seti: {dataset_name}")


@torch.inference_mode()
def _extract_val_embeddings(
    encoder: SignatureEncoder,
    val_loader: DataLoader[Any],
    device: torch.device,
) -> dict[str, np.ndarray]:
    encoder.eval()
    embeddings: dict[str, np.ndarray] = {}
    for x, _, _, sample_ids in val_loader:
        embs = encoder(x.to(device, non_blocking=True)).cpu().numpy().astype(np.float32)
        for sid, vec in zip(sample_ids, embs):
            embeddings[sid] = vec
    return embeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Signature-ML Faz 1 Eğitim Komutu (M3)")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--resume", type=Path, default=None, help="Devam edilecek checkpoint yolu.")
    parser.add_argument("--dry-run", action="store_true", help="Yalnızca config ve akış doğrulaması.")
    parser.add_argument("--data-root", type=Path, default=None, help="dataset.root_dir üzerine yazar.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="preprocess.cache_dir üzerine yazar.")
    parser.add_argument("--output-dir", type=Path, default=None, help="experiment.output_dir üzerine yazar.")
    parser.add_argument("--epochs", type=int, default=None, help="training.epochs üzerine yazar.")
    return parser.parse_args()


def train(cfg: dict[str, Any], resume_path: Path | None = None) -> dict[str, Any]:
    exp_cfg = cfg["experiment"]
    ds_cfg = cfg["dataset"]
    prep_cfg = cfg["preprocess"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    eval_cfg = cfg["evaluation"]

    seed = int(exp_cfg.get("seed", 42))
    _seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"

    run_dir = Path(exp_cfg.get("output_dir", "runs")) / str(exp_cfg.get("name", "exp"))
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # Split yükle ve yazar sızıntısını çalışma zamanında tekrar doğrula
    splits = json.loads(Path(ds_cfg["splits_file"]).read_text(encoding="utf-8"))
    if not verify_no_writer_leakage(set(splits["train"]), set(splits["val"]), set(splits["test"])):
        raise RuntimeError(f"Kritik hata: Split dosyasında yazar sızıntısı var: {ds_cfg['splits_file']}")

    dataset_name = str(ds_cfg["name"])
    root_dir = Path(ds_cfg["root_dir"])
    train_samples = _load_dataset_samples(dataset_name, root_dir, splits["train"])
    val_samples = _load_dataset_samples(dataset_name, root_dir, splits["val"])

    preprocessor = build_default_preprocessor(prep_cfg)
    cfg_hash = preprocessor.config_hash()
    cache_dir = Path(prep_cfg.get("cache_dir", "cache")) / dataset_name.lower() / cfg_hash
    pad_value = int(prep_cfg.get("pad_value", 255))

    train_ds = SignatureTorchDataset(train_samples, preprocessor, cache_dir, augment=True, pad_value=pad_value)
    val_ds = SignatureTorchDataset(val_samples, preprocessor, cache_dir, augment=False, pad_value=pad_value)

    batch_sampler = PKBatchSampler(
        train_samples,
        p=int(train_cfg.get("batch_p", 16)),
        k=int(train_cfg.get("batch_k", 4)),
        m=int(train_cfg.get("batch_m", 4)),
        seed=seed,
    )
    num_workers = int(train_cfg.get("num_workers", 2))
    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=64,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    encoder = build_encoder_from_config(model_cfg, use_projection=True).to(device)
    criterion = build_loss_from_config(train_cfg)

    epochs = int(train_cfg.get("epochs", 30))
    lr = float(train_cfg.get("lr", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_val_eer = float("inf")
    best_epoch = 0
    best_val_threshold = 0.0
    no_improve_epochs = 0
    history: list[dict[str, Any]] = []

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        encoder.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_amp and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_eer = float(ckpt.get("best_val_eer", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", 0))
        best_val_threshold = float(ckpt.get("best_val_threshold", 0.0))
        history = list(ckpt.get("history", []))
        print(f"[Resume] Epoch {start_epoch} üzerinden devam ediliyor (best_val_eer={best_val_eer:.4f})")

    writer = None
    if exp_cfg.get("tracker", "tensorboard") == "tensorboard" and SummaryWriter is not None:
        writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    score_mode = str(eval_cfg.get("score_mode", "hybrid"))
    val_k_ref = int(eval_cfg.get("k_refs", [3])[0])
    val_repeats_epoch = min(10, int(eval_cfg.get("n_repeats", 30)))
    ckpt_every = max(1, int(train_cfg.get("checkpoint_every_n_epochs", 2)))
    patience = int(train_cfg.get("early_stopping_patience", 7))

    print(
        f"[Train] {exp_cfg.get('name')} | device={device} | amp={use_amp} | "
        f"train={len(train_samples)} ({len(splits['train'])}w) | val={len(val_samples)} ({len(splits['val'])}w) | "
        f"batches/epoch={len(batch_sampler)} | cache={cache_dir}"
    )

    t_start = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        encoder.train()
        ep_t0 = time.perf_counter()
        running_loss = 0.0
        active_ratios: list[float] = []
        pos_dists: list[float] = []
        neg_dists: list[float] = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for x, writer_idx, is_gen, _ in pbar:
            x = x.to(device, non_blocking=True)
            writer_idx = writer_idx.to(device, non_blocking=True)
            is_gen = is_gen.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                embs = encoder(x)
                loss = criterion(embs, writer_idx, is_gen)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_val = float(loss.item())
            running_loss += loss_val
            stats = getattr(criterion, "last_stats", {})
            if "active_ratio" in stats:
                active_ratios.append(stats["active_ratio"])
            if "mean_pos_dist" in stats:
                pos_dists.append(stats["mean_pos_dist"])
            if "mean_neg_dist" in stats:
                neg_dists.append(stats["mean_neg_dist"])
            pbar.set_postfix(loss=f"{loss_val:.4f}")

        scheduler.step()
        avg_loss = running_loss / max(1, len(train_loader))

        # Validation (yalnızca val seti!)
        val_embs = _extract_val_embeddings(encoder, val_loader, device)
        val_summary = evaluate_verification_protocol(
            val_embs,
            val_samples,
            k_refs=val_k_ref,
            n_repeats=val_repeats_epoch,
            forgery_type="skilled",
            score_mode=score_mode,
            fixed_threshold=None,
            seed=seed,
        )

        ep_sec = time.perf_counter() - ep_t0
        cur_lr = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "val_eer_global": round(val_summary.eer_global, 5),
            "val_eer_user": round(val_summary.eer_per_user, 5),
            "val_roc_auc": round(val_summary.roc_auc, 5),
            "val_threshold": round(val_summary.threshold_used, 5),
            "active_triplets": round(float(np.mean(active_ratios)), 4) if active_ratios else 0.0,
            "mean_pos_dist": round(float(np.mean(pos_dists)), 4) if pos_dists else 0.0,
            "mean_neg_dist": round(float(np.mean(neg_dists)), 4) if neg_dists else 0.0,
            "lr": cur_lr,
            "elapsed_sec": round(ep_sec, 2),
        }
        history.append(row)

        if writer is not None:
            writer.add_scalar("train/loss", avg_loss, epoch)
            writer.add_scalar("train/lr", cur_lr, epoch)
            writer.add_scalar("train/active_triplets", row["active_triplets"], epoch)
            writer.add_scalar("val/eer_global", val_summary.eer_global, epoch)
            writer.add_scalar("val/eer_user", val_summary.eer_per_user, epoch)
            writer.add_scalar("val/roc_auc", val_summary.roc_auc, epoch)

        improved = val_summary.eer_global < best_val_eer
        if improved:
            best_val_eer = val_summary.eer_global
            best_epoch = epoch
            best_val_threshold = val_summary.threshold_used
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": encoder.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_eer": best_val_eer,
            "best_epoch": best_epoch,
            "best_val_threshold": best_val_threshold,
            "config": cfg,
            "preprocess_hash": cfg_hash,
            "history": history,
        }
        torch.save(ckpt_payload, ckpt_dir / "last.pt")
        if improved:
            torch.save(ckpt_payload, ckpt_dir / "best.pt")
        if epoch % ckpt_every == 0:
            torch.save(ckpt_payload, ckpt_dir / f"epoch_{epoch:03d}.pt")

        star = " *BEST*" if improved else ""
        print(
            f"Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | "
            f"val_EER(k={val_k_ref})={val_summary.eer_global * 100:.2f}% "
            f"(user={val_summary.eer_per_user * 100:.2f}%, AUC={val_summary.roc_auc:.4f}) | "
            f"lr={cur_lr:.2e} | {ep_sec:.1f}s{star}"
        )

        if no_improve_epochs >= patience:
            print(f"[EarlyStopping] {patience} epoch boyunca iyileşme olmadı; eğitim durduruldu.")
            break

    if writer is not None:
        writer.close()

    summary = {
        "experiment": exp_cfg.get("name"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "seed": seed,
        "device": str(device),
        "preprocess_hash": cfg_hash,
        "best_epoch": best_epoch,
        "best_val_eer_global": round(best_val_eer, 5),
        "best_val_threshold": round(best_val_threshold, 5),
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        "best_checkpoint": str(ckpt_dir / "best.pt"),
        "last_checkpoint": str(ckpt_dir / "last.pt"),
        "history": history,
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Done] Özet kaydedildi: {summary_path} | best_val_eer={best_val_eer * 100:.2f}% (epoch {best_epoch})")
    return summary


def main() -> None:
    args = parse_args()
    if not args.config.exists():
        raise FileNotFoundError(f"Konfigürasyon dosyası bulunamadı: {args.config}")

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.data_root is not None:
        cfg["dataset"]["root_dir"] = str(args.data_root)
    if args.cache_dir is not None:
        cfg["preprocess"]["cache_dir"] = str(args.cache_dir)
    if args.output_dir is not None:
        cfg["experiment"]["output_dir"] = str(args.output_dir)
    if args.epochs is not None:
        cfg["training"]["epochs"] = int(args.epochs)

    print(f"[Signature-ML] Config: {args.config}")
    if args.resume:
        print(f"[Signature-ML] Resume checkpoint: {args.resume}")

    if args.dry_run:
        print("[Signature-ML] Dry-run başarılı: eğitim giriş noktası ve config geçerli.")
        return

    train(cfg, resume_path=args.resume)


if __name__ == "__main__":
    main()
