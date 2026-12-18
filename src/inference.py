"""Çıkarım, referans merkezi, shrinkage skorlama ve karar motoru (M0/M4)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np


class Decision(str, Enum):
    """Üç seviyeli karar etiketi.

    Faz 1'de REVIEW bandı boştur (lower_threshold == upper_threshold).
    Faz 2'de belirsiz vakalar insan incelemesine (REVIEW) yönlendirilir.
    """

    ACCEPT = "ACCEPT"
    REVIEW = "REVIEW"
    REJECT = "REJECT"


@dataclass
class CalibrationConfig:
    """Validation setinde kalibre edilip calibration.json'dan okunan parametreler."""

    alpha: float
    d_intra_global: float
    lower_threshold: float
    upper_threshold: float
    k_refs: int
    score_mode: str = "hybrid"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationConfig:
        return cls(
            alpha=float(data["alpha"]),
            d_intra_global=float(data["d_intra_global"]),
            lower_threshold=float(data["lower_threshold"]),
            upper_threshold=float(data["upper_threshold"]),
            k_refs=int(data["k_refs"]),
            score_mode=str(data.get("score_mode", "hybrid")),
        )


@dataclass
class VerificationResult:
    """Tek bir imza doğrulama işleminin standart çıktısı."""

    score: float
    decision: Decision
    d_intra: float
    distances: dict[str, float]
    evidence: dict[str, Any] = field(default_factory=dict)


def compute_effective_d_intra(d_intra: float, d_intra_global: float, alpha: float) -> float:
    """Küçük k (3 veya 5) için shrinkage uygulayarak gürültülü d_intra'yı dengeler."""
    return alpha * d_intra + (1.0 - alpha) * d_intra_global


def compute_calibrated_score(
    raw_score: float,
    d_intra: float,
    d_intra_global: float,
    alpha: float,
    eps: float = 1e-4,
) -> tuple[float, float]:
    """Ham uyumsuzluk skorunu etkin referans içi mesafe (d_eff) ile normalize eder.

    Returns:
        (calibrated_score, d_eff)
    """
    d_eff = compute_effective_d_intra(d_intra, d_intra_global, alpha)
    calibrated = float(raw_score / max(d_eff, eps))
    return calibrated, float(d_eff)


def classify_score(score: float, lower_threshold: float, upper_threshold: float) -> Decision:
    """Mesafe/uyumsuzluk skorunu (düşük = daha benzer) karara çevirir.

    Not: lower_threshold == upper_threshold olduğunda (Faz 1) REVIEW bandı boş olur.
    """
    if score <= lower_threshold:
        return Decision.ACCEPT
    if score > upper_threshold:
        return Decision.REJECT
    return Decision.REVIEW


def load_calibration_bundle(path: str | Path) -> dict[str, Any]:
    """`calibration.json` dosyasını okur."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def select_calibration_for_k(bundle: dict[str, Any], k_refs: int) -> CalibrationConfig:
    """Verilen referans sayısına (k) en yakın kalibrasyon kaydını seçer."""
    by_k = bundle.get("calibrations_by_k", {})
    if not by_k:
        return CalibrationConfig.from_dict(bundle)

    exact_key = f"k={k_refs}"
    if exact_key in by_k:
        return CalibrationConfig.from_dict(by_k[exact_key])

    # En yakın k değerini seç (ör. k=4 için k=3 veya k=5)
    available = sorted((int(k.split("=")[1]), k) for k in by_k if k.startswith("k="))
    closest_key = min(available, key=lambda item: abs(item[0] - k_refs))[1]
    return CalibrationConfig.from_dict(by_k[closest_key])


class SignatureVerifier:
    """Uçtan uca (ön işleme -> gömme -> shrinkage skorlama -> karar) CPU çıkarım sınıfı."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        calibration_path: str | Path | None = None,
        device: str = "cpu",
    ) -> None:
        import torch

        from src.model import build_encoder_from_config
        from src.preprocess import build_default_preprocessor

        self.device = torch.device(device)
        self.checkpoint_path = Path(checkpoint_path)
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.config: dict[str, Any] = ckpt.get("config", {})

        self.preprocessor = build_default_preprocessor(self.config.get("preprocess", {}))
        self.encoder = build_encoder_from_config(
            self.config.get("model", {"backbone": "resnet18", "embedding_dim": 128, "pretrained": False}),
            use_projection=True,
        ).to(self.device)
        self.encoder.load_state_dict(ckpt["model_state_dict"])
        self.encoder.eval()

        self.calibration_bundle: dict[str, Any] | None = None
        if calibration_path is not None and Path(calibration_path).exists():
            self.calibration_bundle = load_calibration_bundle(calibration_path)
        else:
            # Kalibrasyon yoksa checkpoint'teki ham val eşiğini kullan
            fallback_th = float(ckpt.get("best_val_threshold", 0.20))
            self.calibration_bundle = {
                "calibrations_by_k": {
                    "k=3": CalibrationConfig(
                        alpha=0.0,
                        d_intra_global=1.0,
                        lower_threshold=fallback_th,
                        upper_threshold=fallback_th,
                        k_refs=3,
                        score_mode=str(self.config.get("evaluation", {}).get("score_mode", "hybrid")),
                    ).to_dict()
                }
            }

    def _to_array(self, img_or_path: str | Path | np.ndarray) -> np.ndarray:
        from src.preprocess import read_image_unicode

        if isinstance(img_or_path, (str, Path)):
            return read_image_unicode(img_or_path)
        return np.asarray(img_or_path)

    def verify(
        self,
        ref_images: list[str | Path | np.ndarray],
        test_image: str | Path | np.ndarray,
        return_features: bool = False,
    ) -> VerificationResult:
        """3-5 referans imza ile 1 test imzasını karşılaştırıp karar döndürür."""
        import torch

        from src.metrics import compute_d_intra, compute_dissimilarity_scores
        from src.model import preprocess_gray_to_tensor

        if len(ref_images) < 1:
            raise ValueError("En az 1 referans imza gereklidir (önerilen: 3-5).")

        t0 = time.perf_counter()

        ref_pre: list[np.ndarray] = []
        ref_metas: list[dict[str, Any]] = []
        for r in ref_images:
            gray, meta = self.preprocessor(self._to_array(r))
            ref_pre.append(gray)
            ref_metas.append(meta)

        test_pre, test_meta = self.preprocessor(self._to_array(test_image))

        all_tensors = torch.stack(
            [preprocess_gray_to_tensor(g) for g in ref_pre] + [preprocess_gray_to_tensor(test_pre)],
            dim=0,
        ).to(self.device)

        with torch.inference_mode():
            if return_features:
                embs_t, feat_maps = self.encoder(all_tensors, return_features=True)
                embs = embs_t.cpu().numpy().astype(np.float32)
                features_cpu = {k: v.cpu().numpy() for k, v in feat_maps.items()}
            else:
                embs = self.encoder(all_tensors).cpu().numpy().astype(np.float32)
                features_cpu = None

        ref_embs = embs[:-1]
        test_emb = embs[-1:]

        cal = select_calibration_for_k(self.calibration_bundle or {}, k_refs=len(ref_embs))
        d_intra = compute_d_intra(ref_embs)

        # Tüm mesafe bileşenleri
        per_ref_dists = np.clip(1.0 - (test_emb @ ref_embs.T)[0], 0.0, 2.0)
        to_centroid = float(compute_dissimilarity_scores(ref_embs, test_emb, score_mode="centroid")[0])
        min_ref = float(per_ref_dists.min())
        mean_ref = float(per_ref_dists.mean())
        raw_score = float(compute_dissimilarity_scores(ref_embs, test_emb, score_mode=cal.score_mode)[0])

        calibrated_score, d_eff = compute_calibrated_score(
            raw_score=raw_score,
            d_intra=d_intra,
            d_intra_global=cal.d_intra_global,
            alpha=cal.alpha,
        )
        decision = classify_score(calibrated_score, cal.lower_threshold, cal.upper_threshold)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Okunabilir benzerlik yüzdesi (eşik etrafında sezgisel gösterge)
        mid_th = 0.5 * (cal.lower_threshold + cal.upper_threshold)
        similarity_pct = float(np.clip(100.0 * np.exp(-0.693 * (calibrated_score / max(mid_th, 1e-4))), 0.0, 100.0))

        distances: dict[str, float] = {
            "raw_score": round(raw_score, 5),
            "calibrated_score": round(calibrated_score, 5),
            "to_centroid": round(to_centroid, 5),
            "min_ref": round(min_ref, 5),
            "mean_ref": round(mean_ref, 5),
            "d_eff": round(d_eff, 5),
        }
        for idx, d_val in enumerate(per_ref_dists):
            distances[f"ref_{idx + 1}"] = round(float(d_val), 5)

        evidence: dict[str, Any] = {
            "calibration": cal.to_dict(),
            "similarity_pct": round(similarity_pct, 1),
            "elapsed_ms": round(elapsed_ms, 1),
            "ref_preprocessed": ref_pre,
            "test_preprocessed": test_pre,
            "ref_metas": ref_metas,
            "test_meta": test_meta,
        }
        if features_cpu is not None:
            evidence["features"] = features_cpu

        return VerificationResult(
            score=round(calibrated_score, 5),
            decision=decision,
            d_intra=round(d_intra, 5),
            distances=distances,
            evidence=evidence,
        )
