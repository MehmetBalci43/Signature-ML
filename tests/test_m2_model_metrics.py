"""M2 birim testleri: SignatureEncoder (L2-norm + feature hooks) ve değerlendirme metrikleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.dataset import SignatureSample
from src.metrics import (
    compute_d_intra,
    compute_dissimilarity_scores,
    compute_roc_eer,
    evaluate_at_threshold,
    evaluate_verification_protocol,
)
from src.model import SignatureEncoder, preprocess_gray_to_tensor


def test_signature_encoder_l2_normalized_and_feature_hooks() -> None:
    encoder = SignatureEncoder(backbone="resnet18", embedding_dim=128, pretrained=False)
    encoder.eval()

    x = torch.randn(2, 3, 128, 256)
    emb = encoder(x)
    assert emb.shape == (2, 128)
    norms = torch.linalg.norm(emb, dim=-1)
    assert torch.allclose(norms, torch.ones(2), atol=1e-5)

    emb2, feats = encoder(x, return_features=True)
    assert torch.allclose(emb, emb2, atol=1e-6)
    assert set(feats.keys()) == {"layer3", "layer4"}
    assert feats["layer3"].ndim == 4
    assert feats["layer4"].ndim == 4
    assert feats["layer3"].shape[0] == 2
    assert feats["layer4"].shape[0] == 2


def test_signature_encoder_accepts_single_channel_and_no_projection_mode() -> None:
    encoder = SignatureEncoder(backbone="resnet18", pretrained=False, use_projection=False)
    encoder.eval()
    gray = np.full((128, 256), 200, dtype=np.uint8)
    t = preprocess_gray_to_tensor(gray).unsqueeze(0)
    emb = encoder(t)
    assert emb.shape == (1, 512)
    assert torch.allclose(torch.linalg.norm(emb, dim=-1), torch.ones(1), atol=1e-5)

    # 1 kanallı tensör de otomatik 3 kanala genişletilmeli
    emb_1ch = encoder(torch.randn(1, 1, 128, 256))
    assert emb_1ch.shape == (1, 512)


def test_compute_roc_eer_perfect_and_overlapping_separation() -> None:
    # Mükemmel ayrım: gerçek skorlar [0.05..0.15], sahte skorlar [0.80..0.95]
    scores = np.array([0.05, 0.08, 0.10, 0.12, 0.15, 0.80, 0.85, 0.90, 0.92, 0.95])
    labels = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    eer, threshold, auc = compute_roc_eer(scores, labels)
    assert eer == pytest.approx(0.0, abs=1e-6)
    assert auc == pytest.approx(1.0, abs=1e-6)
    assert 0.15 <= threshold <= 0.80

    far, frr, hter = evaluate_at_threshold(scores, labels, threshold)
    assert far == 0.0
    assert frr == 0.0
    assert hter == 0.0


def test_compute_dissimilarity_and_d_intra() -> None:
    refs = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    queries = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    assert compute_d_intra(refs) == pytest.approx(0.0, abs=1e-6)

    for mode in ("centroid", "min_ref", "mean_ref", "hybrid"):
        scores = compute_dissimilarity_scores(refs, queries, score_mode=mode)
        assert scores[0] == pytest.approx(0.0, abs=1e-6)
        assert scores[1] == pytest.approx(1.0, abs=1e-6)


def test_evaluate_verification_protocol_skilled_and_random() -> None:
    rng = np.random.default_rng(7)
    samples: list[SignatureSample] = []
    embs: dict[str, np.ndarray] = {}

    # 4 yazar: her yazarın gerçek imzaları kendi merkezine yakın, sahteleri uzak
    for w_idx in range(4):
        wid = f"bhsig_B_{w_idx:03d}"
        center = np.zeros(16, dtype=np.float32)
        center[w_idx * 4 : (w_idx + 1) * 4] = 1.0
        center /= np.linalg.norm(center)

        for g in range(8):
            sid = f"{wid}_G_{g:02d}"
            samples.append(SignatureSample(sid, Path(f"{sid}.tif"), wid, True, "bengali"))
            v = center + 0.05 * rng.normal(size=16).astype(np.float32)
            embs[sid] = v / np.linalg.norm(v)

        for f in range(8):
            sid = f"{wid}_F_{f:02d}"
            samples.append(SignatureSample(sid, Path(f"{sid}.tif"), wid, False, "bengali"))
            v = -center + 0.05 * rng.normal(size=16).astype(np.float32)
            embs[sid] = v / np.linalg.norm(v)

    skilled = evaluate_verification_protocol(
        embs, samples, k_refs=3, n_repeats=5, forgery_type="skilled", score_mode="hybrid", seed=42
    )
    assert skilled.eer_global < 0.02
    assert skilled.roc_auc > 0.99
    assert skilled.n_writers == 4

    random_f = evaluate_verification_protocol(
        embs, samples, k_refs=3, n_repeats=5, forgery_type="random", score_mode="hybrid",
        fixed_threshold=skilled.threshold_used, seed=42,
    )
    assert random_f.eer_global < 0.02
    assert random_f.roc_auc > 0.99
