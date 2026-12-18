"""Görsel açıklanabilirlik (Explainability) modülü (M6 / Faz 2).

İmza doğrulama sonucunda modelin test imzasında hangi bölgeleri referanslarla
tutarsız veya şüpheli bulduğunu görsel olarak işaretler:
  1. Test imzasını en yakın referans imzayla ECC (Euclidean) hizalama
  2. SignatureEncoder(return_features=True) `layer3` + `layer4` özellik haritalarından
     bölgesel kosinüs fark haritası üretme
  3. Hizalanmış vuruş farkıyla birleştirip mürekkep bölgesine odaklama
  4. En şüpheli 1-3 bölgeyi odak kutusu + ısı haritası bindirmesiyle döndürme

ÖNEMLİ UYARI: Bu harita sezgisel karar destek amaçlıdır, adli/bilirkişi kanıtı değildir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from src.inference import VerificationResult


@dataclass
class ExplanationResult:
    """Görsel açıklanabilirlik çıktısı."""

    heatmap: np.ndarray | None = None
    aligned_test: np.ndarray | None = None
    overlay_rgb: np.ndarray | None = None
    alignment_overlay_rgb: np.ndarray | None = None
    suspicious_regions: list[dict[str, Any]] = field(default_factory=list)
    notes: str = "Karar destek amaçlı görsel ipucu; bilirkişi incelemesinin yerine geçmez."


def _to_gray_uint8(img: Any) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) if arr.shape[2] >= 3 else arr[:, :, 0]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def align_test_to_reference(
    ref_gray: np.ndarray,
    test_gray: np.ndarray,
    max_iters: int = 80,
) -> tuple[np.ndarray, bool]:
    """Test imzasını referans imzayla OpenCV ECC (Euclidean) kullanarak hizalar.

    Hizalama yakınsamazsa orijinal test imzasını güvenli şekilde geri döndürür.
    """
    h, w = ref_gray.shape[:2]
    if test_gray.shape[:2] != (h, w):
        test_gray = cv2.resize(test_gray, (w, h), interpolation=cv2.INTER_AREA)

    # ECC için mürekkebi pozitif (beyaz) yapıp hafifçe yumuşat (ince çizgiler daha kolay örtüşür)
    ref_inv = cv2.GaussianBlur((255 - ref_gray).astype(np.float32) / 255.0, (9, 9), 2.0)
    test_inv = cv2.GaussianBlur((255 - test_gray).astype(np.float32) / 255.0, (9, 9), 2.0)

    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iters, 1e-4)

    try:
        _, warp_matrix = cv2.findTransformECC(
            ref_inv,
            test_inv,
            warp_matrix,
            cv2.MOTION_EUCLIDEAN,
            criteria,
            inputMask=None,
            gaussFiltSize=5,
        )
        # Aşırı sapma koruması: kayma > %20 ise hizalamayı reddet
        if abs(float(warp_matrix[0, 2])) > 0.20 * w or abs(float(warp_matrix[1, 2])) > 0.25 * h:
            return test_gray.copy(), False

        aligned = cv2.warpAffine(
            test_gray,
            warp_matrix,
            (w, h),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
        return aligned, True
    except cv2.error:
        return test_gray.copy(), False


def _feature_diff_map(
    feat_map: np.ndarray,
    target_hw: tuple[int, int],
) -> np.ndarray:
    """(K+1, C, Hf, Wf) özellik haritasından (H, W) uzamsal kosinüs fark haritası üretir."""
    arr = np.asarray(feat_map, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] < 2:
        return np.zeros(target_hw, dtype=np.float32)

    refs = arr[:-1]  # (K, C, Hf, Wf)
    test = arr[-1]   # (C, Hf, Wf)

    # Kanal boyunca L2-normalize
    ref_proto = refs.mean(axis=0)  # (C, Hf, Wf)
    ref_norm = ref_proto / np.maximum(np.linalg.norm(ref_proto, axis=0, keepdims=True), 1e-6)
    test_norm = test / np.maximum(np.linalg.norm(test, axis=0, keepdims=True), 1e-6)

    cos_sim = (ref_norm * test_norm).sum(axis=0)  # (Hf, Wf)
    diff = np.clip(1.0 - cos_sim, 0.0, 2.0)

    h, w = target_hw
    up = cv2.resize(diff, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(up, 0.0, None)


def _render_heatmap_overlay(
    base_gray: np.ndarray,
    heatmap_01: np.ndarray,
    regions: list[dict[str, Any]],
) -> np.ndarray:
    """Temiz imza üzerine yalnızca şüpheli bölgeleri vurgulayan RGB bindirme üretir."""
    base_rgb = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2RGB).astype(np.float32)
    hm_u8 = np.clip(heatmap_01 * 255.0, 0, 255).astype(np.uint8)
    hm_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_TURBO)
    hm_rgb = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    # Yalnızca belirgin ısı bölgelerini (>0.22) yumuşak alfa ile bindir; temiz kağıt beyaz kalsın
    alpha = np.clip((heatmap_01 - 0.22) / 0.78, 0.0, 1.0) * 0.62
    alpha_3 = alpha[:, :, None]
    blended = (1.0 - alpha_3) * base_rgb + alpha_3 * hm_rgb
    out = np.clip(blended, 0, 255).astype(np.uint8)

    for reg in regions:
        x, y, rw, rh = reg["x"], reg["y"], reg["w"], reg["h"]
        sev = reg["severity"]
        color = (220, 38, 38) if sev >= 0.70 else (234, 88, 12)  # Kırmızı / Turuncu
        cv2.rectangle(out, (x, y), (x + rw, y + rh), color, 2)
        tag = f"#{reg['rank']}"
        ty = max(12, y - 4)
        cv2.putText(out, tag, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    return out


def _render_alignment_overlay(ref_gray: np.ndarray, aligned_test: np.ndarray) -> np.ndarray:
    """Referansı mavi, hizalanmış testi kırmızı, örtüşen vuruşları koyu mor gösteren görsel."""
    ref_ink = np.clip((255.0 - ref_gray.astype(np.float32)) / 255.0, 0.0, 1.0)
    test_ink = np.clip((255.0 - aligned_test.astype(np.float32)) / 255.0, 0.0, 1.0)

    # Beyaz zemin üzerine: referans -> kırmızı kanalı azaltır (mavi/camgöbeği),
    # test -> mavi/yeşil kanalı azaltır (kırmızı/turuncu), ikisi birden -> koyu mor/siyah
    r = np.clip(1.0 - 0.85 * ref_ink - 0.15 * test_ink, 0.0, 1.0)
    g = np.clip(1.0 - 0.55 * ref_ink - 0.75 * test_ink, 0.0, 1.0)
    b = np.clip(1.0 - 0.10 * ref_ink - 0.85 * test_ink, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def _extract_suspicious_regions(
    heatmap_01: np.ndarray,
    max_regions: int = 3,
    min_area: int = 45,
) -> list[dict[str, Any]]:
    h, w = heatmap_01.shape[:2]
    if float(heatmap_01.max()) < 0.30:
        return []

    thresh = max(0.55, float(np.percentile(heatmap_01, 88)))
    binary = (heatmap_01 >= thresh).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    candidates: list[dict[str, Any]] = []

    for lid in range(1, num_labels):
        area = int(stats[lid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[lid, cv2.CC_STAT_LEFT])
        y = int(stats[lid, cv2.CC_STAT_TOP])
        rw = int(stats[lid, cv2.CC_STAT_WIDTH])
        rh = int(stats[lid, cv2.CC_STAT_HEIGHT])

        region_vals = heatmap_01[labels == lid]
        peak = float(region_vals.max())
        mean_val = float(region_vals.mean())

        # Yatay konum etiketi (sol / orta / sağ)
        cx = x + rw / 2.0
        horiz = "sol" if cx < w / 3.0 else ("orta" if cx < 2.0 * w / 3.0 else "sağ")
        cy = y + rh / 2.0
        vert = "üst" if cy < h / 2.0 else "alt"

        candidates.append(
            {
                "x": max(0, x - 3),
                "y": max(0, y - 3),
                "w": min(w - max(0, x - 3), rw + 6),
                "h": min(h - max(0, y - 3), rh + 6),
                "area": area,
                "severity": round(peak, 3),
                "mean_anomaly": round(mean_val, 3),
                "location": f"{horiz}-{vert} bölge",
            }
        )

    candidates.sort(key=lambda r: (r["severity"], r["area"]), reverse=True)
    top = candidates[:max_regions]
    for rank_idx, reg in enumerate(top, start=1):
        reg["rank"] = rank_idx
        level = "Yüksek" if reg["severity"] >= 0.70 else "Orta"
        reg["summary"] = (
            f"Bölge #{rank_idx} ({reg['location']}): {level} tutarsızlık "
            f"(yoğunluk: {reg['severity']:.2f})"
        )
    return top


def explain(
    ref_imgs: list[Any],
    test_img: Any,
    result: VerificationResult,
    max_regions: int = 3,
) -> ExplanationResult:
    """Test imzasındaki şüpheli/tutarsız bölgeleri ECC + özellik haritasıyla işaretler."""
    # Ön işlenmiş görüntüler result.evidence içindeyse onları kullan, yoksa argümanları al
    pre_refs = result.evidence.get("ref_preprocessed")
    pre_test = result.evidence.get("test_preprocessed")

    if pre_refs and pre_test is not None:
        refs_gray = [_to_gray_uint8(r) for r in pre_refs]
        test_gray = _to_gray_uint8(pre_test)
    elif ref_imgs and test_img is not None:
        refs_gray = [_to_gray_uint8(r) for r in ref_imgs]
        test_gray = _to_gray_uint8(test_img)
    else:
        raise ValueError("Açıklama üretmek için en az 1 referans ve 1 test görüntüsü gereklidir.")

    h, w = test_gray.shape[:2]

    # En yakın referansı hizalama şablonu seç
    ref_dists = [
        (idx, float(result.distances.get(f"ref_{idx + 1}", 1.0)))
        for idx in range(len(refs_gray))
    ]
    closest_idx = min(ref_dists, key=lambda item: item[1])[0]
    closest_ref = refs_gray[closest_idx]

    aligned_test, ecc_ok = align_test_to_reference(closest_ref, test_gray)

    # 1. Derin özellik fark haritası (layer3 + layer4)
    features = result.evidence.get("features")
    if features and "layer3" in features and "layer4" in features:
        f3_diff = _feature_diff_map(features["layer3"], (h, w))
        f4_diff = _feature_diff_map(features["layer4"], (h, w))
        deep_diff = 0.65 * f3_diff + 0.35 * f4_diff
        if float(deep_diff.max()) > 1e-6:
            deep_diff = deep_diff / float(deep_diff.max())
    else:
        deep_diff = np.zeros((h, w), dtype=np.float32)

    # 2. Hizalanmış vuruş yoğunluğu farkı (mürekkep odağı sağlar)
    ref_mean_ink = np.mean([(255.0 - r.astype(np.float32)) / 255.0 for r in refs_gray], axis=0)
    test_ink = (255.0 - aligned_test.astype(np.float32)) / 255.0
    stroke_diff = np.abs(
        cv2.GaussianBlur(test_ink, (9, 9), 2.0) - cv2.GaussianBlur(ref_mean_ink, (9, 9), 2.0)
    )
    if float(stroke_diff.max()) > 1e-6:
        stroke_diff = stroke_diff / float(stroke_diff.max())

    # Birleştirme: özellik haritası varsa 70/30, yoksa sadece vuruş farkı
    if float(deep_diff.max()) > 1e-6:
        combined = 0.70 * deep_diff + 0.30 * stroke_diff
    else:
        combined = stroke_diff

    # Boş kağıt kenarlarındaki gürültüyü bastır (genişletilmiş mürekkep maskesi)
    ink_union = ((test_ink > 0.08) | (ref_mean_ink > 0.08)).astype(np.uint8)
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    focus_mask = cv2.dilate(ink_union, dilate_kernel).astype(np.float32)
    focus_mask = cv2.GaussianBlur(focus_mask, (15, 15), 4.0)

    heatmap = combined * np.clip(focus_mask + 0.10, 0.0, 1.0)
    heatmap = cv2.GaussianBlur(heatmap.astype(np.float32), (11, 11), 2.5)
    if float(heatmap.max()) > 1e-6:
        heatmap = heatmap / float(heatmap.max())

    regions = _extract_suspicious_regions(heatmap, max_regions=max_regions)
    overlay_rgb = _render_heatmap_overlay(aligned_test, heatmap, regions)
    alignment_rgb = _render_alignment_overlay(closest_ref, aligned_test)

    align_note = "ECC hizalama başarılı" if ecc_ok else "ECC yakınsamadı, doğrudan kıyaslandı"
    notes = (
        f"Karar destek amaçlı görsel ipucu ({align_note}; en yakın referans: #{closest_idx + 1}). "
        "Adli veya bilirkişi incelemesinin yerine geçmez."
    )

    return ExplanationResult(
        heatmap=heatmap,
        aligned_test=aligned_test,
        overlay_rgb=overlay_rgb,
        alignment_overlay_rgb=alignment_rgb,
        suspicious_regions=regions,
        notes=notes,
    )
