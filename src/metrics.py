"""Değerlendirme metrikleri ve protokolleri (M2).

Kurallar:
- Eşik YALNIZCA validation setinde seçilir, test setinde sadece uygulanır.
- Skilled forgery ve random forgery metrikleri ayrı raporlanır.
- Hem global eşikli EER hem kullanıcı-bazlı eşikli EER hesaplanır.
- Tekrarlı k-referans örneklemesi (varsayılan 30 tekrar) ile ortalama ± std raporlanır.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from src.dataset import SignatureSample


@dataclass
class EvalSummary:
    """Tek bir değerlendirme koşusunun özet metrikleri."""

    eer_global: float
    eer_per_user: float
    roc_auc: float
    far_at_threshold: float
    frr_at_threshold: float
    threshold_used: float
    forgery_type: str  # "skilled" | "random"
    script_subset: str = "all"  # "all" | "bengali" | "hindi" | "latin"
    k_refs: int = 3
    n_repeats: int = 30
    eer_global_std: float = 0.0
    eer_per_user_std: float = 0.0
    roc_auc_std: float = 0.0
    hter_at_threshold: float = 0.0
    n_writers: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "forgery_type": self.forgery_type,
            "script_subset": self.script_subset,
            "k_refs": self.k_refs,
            "n_repeats": self.n_repeats,
            "n_writers": self.n_writers,
            "eer_global": round(self.eer_global, 5),
            "eer_global_std": round(self.eer_global_std, 5),
            "eer_per_user": round(self.eer_per_user, 5),
            "eer_per_user_std": round(self.eer_per_user_std, 5),
            "roc_auc": round(self.roc_auc, 5),
            "roc_auc_std": round(self.roc_auc_std, 5),
            "threshold_used": round(self.threshold_used, 5),
            "far_at_threshold": round(self.far_at_threshold, 5),
            "frr_at_threshold": round(self.frr_at_threshold, 5),
            "hter_at_threshold": round(self.hter_at_threshold, 5),
        }


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def compute_d_intra(ref_embs: np.ndarray) -> float:
    """Referans imzalar arası ortalama ikili kosinüs mesafesi (d_intra)."""
    refs = _l2_normalize(np.asarray(ref_embs, dtype=np.float32))
    k = refs.shape[0]
    if k < 2:
        return 0.0
    sim = refs @ refs.T
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    triu_idx = np.triu_indices(k, k=1)
    return float(dist[triu_idx].mean())


def compute_dissimilarity_scores(
    ref_embs: np.ndarray,
    query_embs: np.ndarray,
    score_mode: str = "hybrid",
) -> np.ndarray:
    """Referans kümesi ile sorgu gömmeleri arasındaki uyumsuzluk (mesafe) skorlarını hesaplar.

    Düşük skor = daha benzer (gerçek imzaya daha yakın).
    """
    refs = _l2_normalize(np.asarray(ref_embs, dtype=np.float32))
    queries = _l2_normalize(np.asarray(query_embs, dtype=np.float32))

    # (N_query, k_refs) kosinüs mesafesi matrisi
    dist_mat = np.clip(1.0 - (queries @ refs.T), 0.0, 2.0)

    if score_mode == "min_ref":
        return dist_mat.min(axis=1)
    if score_mode == "mean_ref":
        return dist_mat.mean(axis=1)

    centroid = _l2_normalize(refs.mean(axis=0, keepdims=True))[0]
    to_centroid = np.clip(1.0 - (queries @ centroid), 0.0, 2.0)

    if score_mode == "centroid":
        return to_centroid
    if score_mode == "hybrid":
        return 0.5 * to_centroid + 0.5 * dist_mat.min(axis=1)
    raise ValueError(f"Bilinmeyen score_mode: {score_mode}")


def compute_roc_eer(
    scores: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float, float]:
    """Uyumsuzluk skorlarından (düşük = gerçek) EER, EER eşiği ve ROC-AUC hesaplar.

    Args:
        scores: Uyumsuzluk (mesafe) skorları; küçük değerler gerçek imzayı gösterir.
        labels: 1 = gerçek (genuine), 0 = sahte (forgery).

    Returns:
        (eer, threshold, roc_auc)
    """
    scores_arr = np.asarray(scores, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int32)

    if len(np.unique(labels_arr)) < 2:
        raise ValueError("EER/ROC hesabı için hem gerçek (1) hem sahte (0) örnek gerekir.")

    # Benzerlik skoru = -mesafe (yüksek = gerçek)
    sim_scores = -scores_arr
    fpr, tpr, sim_thresholds = roc_curve(labels_arr, sim_scores, pos_label=1)
    fnr = 1.0 - tpr
    roc_auc = float(roc_auc_score(labels_arr, sim_scores))

    # FAR (fpr) ile FRR (fnr) kesişim noktası
    diff = fpr - fnr
    sign_changes = np.where(np.diff(np.sign(diff)) != 0)[0]
    if len(sign_changes) > 0:
        idx = int(sign_changes[0])
        x0, x1 = diff[idx], diff[idx + 1]
        t = 0.0 if abs(x1 - x0) < 1e-12 else float(-x0 / (x1 - x0))
        eer = float(fpr[idx] + t * (fpr[idx + 1] - fpr[idx]))
        # sim_thresholds[0] bazen +inf olabilir; sonlu sınırla güvenli interpolasyon
        th0 = sim_thresholds[idx]
        th1 = sim_thresholds[idx + 1]
        if np.isfinite(th0) and np.isfinite(th1):
            sim_th = float(th0 + t * (th1 - th0))
        else:
            sim_th = float(th1 if np.isfinite(th1) else th0)
    else:
        idx = int(np.argmin(np.abs(diff)))
        eer = float(0.5 * (fpr[idx] + fnr[idx]))
        sim_th = float(sim_thresholds[idx])

    dist_threshold = float(-sim_th)
    return eer, dist_threshold, roc_auc


def evaluate_at_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> tuple[float, float, float]:
    """Sabit bir mesafe eşiğinde (score <= threshold -> ACCEPT) FAR, FRR ve HTER hesaplar."""
    scores_arr = np.asarray(scores, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int32)

    gen_mask = labels_arr == 1
    forg_mask = labels_arr == 0

    frr = float((scores_arr[gen_mask] > threshold).mean()) if gen_mask.any() else 0.0
    far = float((scores_arr[forg_mask] <= threshold).mean()) if forg_mask.any() else 0.0
    hter = 0.5 * (far + frr)
    return far, frr, hter


def evaluate_verification_protocol(
    embeddings_by_sample_id: dict[str, np.ndarray],
    samples: list[SignatureSample],
    k_refs: int = 3,
    n_repeats: int = 30,
    forgery_type: str = "skilled",
    score_mode: str = "hybrid",
    fixed_threshold: float | None = None,
    script_subset: str = "all",
    seed: int = 42,
) -> EvalSummary:
    """Tekrarlı k-referans protokolü ile yazar-bağımsız doğrulama performansını ölçer.

    Args:
        embeddings_by_sample_id: `sample_id -> (D,)` L2-normalize gömme sözlüğü.
        samples: Değerlendirilecek split'in örnek listesi (yalnızca val VEYA yalnızca test).
        k_refs: Her yazar için seçilecek gerçek referans imza sayısı (ör. 3 veya 5).
        n_repeats: Rastgele k-referans seçim tekrar sayısı (varsayılan 30).
        forgery_type: `"skilled"` (aynı yazarın taklitleri) veya `"random"` (diğer yazarların gerçekleri).
        score_mode: `"centroid"` | `"min_ref"` | `"mean_ref"` | `"hybrid"`.
        fixed_threshold: Validation'da seçilen sabit eşik. `None` ise her tekrarda
            global EER eşiği hesaplanır (yalnızca validation setinde `None` bırakılır!).
        script_subset: `"all"` | `"bengali"` | `"hindi"` | `"latin"`.
        seed: Deterministik tekrarlanabilirlik tohumu.
    """
    if forgery_type not in ("skilled", "random"):
        raise ValueError(f"forgery_type 'skilled' veya 'random' olmalıdır: {forgery_type}")

    filtered = [
        s
        for s in samples
        if s.sample_id in embeddings_by_sample_id
        and (script_subset == "all" or s.script == script_subset)
    ]

    genuine_by_writer: dict[str, list[np.ndarray]] = defaultdict(list)
    forgery_by_writer: dict[str, list[np.ndarray]] = defaultdict(list)

    for s in filtered:
        emb = embeddings_by_sample_id[s.sample_id]
        if s.is_genuine:
            genuine_by_writer[s.writer_id].append(emb)
        else:
            forgery_by_writer[s.writer_id].append(emb)

    writers = sorted(
        w
        for w in genuine_by_writer
        if len(genuine_by_writer[w]) > k_refs
        and (forgery_type == "random" or len(forgery_by_writer[w]) > 0)
    )
    if not writers:
        raise ValueError(
            f"Değerlendirme için uygun yazar bulunamadı (k_refs={k_refs}, subset={script_subset})."
        )
    if forgery_type == "random" and len(writers) < 2:
        raise ValueError("Random forgery değerlendirmesi için en az 2 yazar gerekir.")

    gen_arrays = {w: np.stack(genuine_by_writer[w], axis=0) for w in writers}
    forg_arrays = {
        w: np.stack(forgery_by_writer[w], axis=0)
        for w in writers
        if len(forgery_by_writer[w]) > 0
    }

    rng = np.random.default_rng(seed)

    repeat_eer_global: list[float] = []
    repeat_eer_user: list[float] = []
    repeat_auc: list[float] = []
    repeat_far: list[float] = []
    repeat_frr: list[float] = []
    repeat_hter: list[float] = []
    repeat_thresholds: list[float] = []

    for _ in range(n_repeats):
        all_scores: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []
        user_eers: list[float] = []

        for w in writers:
            w_gen = gen_arrays[w]
            n_gen = w_gen.shape[0]
            perm = rng.permutation(n_gen)
            ref_embs = w_gen[perm[:k_refs]]
            pos_embs = w_gen[perm[k_refs:]]

            if forgery_type == "skilled":
                neg_embs = forg_arrays[w]
            else:
                other_writers = [ow for ow in writers if ow != w]
                n_neg = pos_embs.shape[0]
                chosen_others = rng.choice(other_writers, size=n_neg, replace=True)
                neg_list = [
                    gen_arrays[ow][int(rng.integers(0, gen_arrays[ow].shape[0]))]
                    for ow in chosen_others
                ]
                neg_embs = np.stack(neg_list, axis=0)

            queries = np.concatenate([pos_embs, neg_embs], axis=0)
            labels = np.concatenate(
                [
                    np.ones(pos_embs.shape[0], dtype=np.int32),
                    np.zeros(neg_embs.shape[0], dtype=np.int32),
                ]
            )
            scores = compute_dissimilarity_scores(ref_embs, queries, score_mode=score_mode)

            u_eer, _, _ = compute_roc_eer(scores, labels)
            user_eers.append(u_eer)
            all_scores.append(scores)
            all_labels.append(labels)

        pooled_scores = np.concatenate(all_scores, axis=0)
        pooled_labels = np.concatenate(all_labels, axis=0)

        g_eer, g_thresh, g_auc = compute_roc_eer(pooled_scores, pooled_labels)
        used_thresh = float(fixed_threshold) if fixed_threshold is not None else g_thresh
        far, frr, hter = evaluate_at_threshold(pooled_scores, pooled_labels, used_thresh)

        repeat_eer_global.append(g_eer)
        repeat_eer_user.append(float(np.mean(user_eers)))
        repeat_auc.append(g_auc)
        repeat_far.append(far)
        repeat_frr.append(frr)
        repeat_hter.append(hter)
        repeat_thresholds.append(used_thresh)

    return EvalSummary(
        eer_global=float(np.mean(repeat_eer_global)),
        eer_per_user=float(np.mean(repeat_eer_user)),
        roc_auc=float(np.mean(repeat_auc)),
        far_at_threshold=float(np.mean(repeat_far)),
        frr_at_threshold=float(np.mean(repeat_frr)),
        threshold_used=float(np.mean(repeat_thresholds)),
        forgery_type=forgery_type,
        script_subset=script_subset,
        k_refs=k_refs,
        n_repeats=n_repeats,
        eer_global_std=float(np.std(repeat_eer_global)),
        eer_per_user_std=float(np.std(repeat_eer_user)),
        roc_auc_std=float(np.std(repeat_auc)),
        hter_at_threshold=float(np.mean(repeat_hter)),
        n_writers=len(writers),
    )
