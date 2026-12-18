"""Signature-ML FastAPI REST API (M6 — React/Vite Frontend için Backend).

Çalıştırma:
    uvicorn src.api:app --reload --port 8000
"""

from __future__ import annotations

import base64
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.dataset import BHSig260Dataset, CEDARDataset
from src.explain import explain
from src.inference import SignatureVerifier
from src.preprocess import read_image_unicode

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "runs" / "m3_resnet18" / "best.pt"
DEFAULT_CALIBRATION = PROJECT_ROOT / "runs" / "calibration.json"

app = FastAPI(
    title="Signature-ML API",
    description="Yazardan bağımsız offline imza doğrulama ve görsel açıklanabilirlik servisi.",
    version="0.6.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_verifier() -> SignatureVerifier:
    if not DEFAULT_CHECKPOINT.exists():
        raise RuntimeError(f"Model checkpoint bulunamadı: {DEFAULT_CHECKPOINT}")
    cal = DEFAULT_CALIBRATION if DEFAULT_CALIBRATION.exists() else None
    return SignatureVerifier(DEFAULT_CHECKPOINT, cal, device="cpu")


@lru_cache(maxsize=1)
def get_demo_catalog() -> dict[str, dict[str, dict[str, list[str]]]]:
    catalog: dict[str, dict[str, dict[str, list[str]]]] = {}

    bhsig_dir = PROJECT_ROOT / "data" / "BHSig260"
    split_file = PROJECT_ROOT / "splits" / "bhsig260_v1_seed42.json"
    if bhsig_dir.exists() and split_file.exists():
        splits = json.loads(split_file.read_text(encoding="utf-8"))
        samples = BHSig260Dataset(bhsig_dir, writer_ids=splits["test"]).load_samples()
        by_w: dict[str, dict[str, list[str]]] = {}
        for s in samples:
            entry = by_w.setdefault(s.writer_id, {"genuine": [], "forgery": []})
            entry["genuine" if s.is_genuine else "forgery"].append(str(s.path))
        catalog["bhsig260_test"] = by_w

    cedar_dir = PROJECT_ROOT / "data" / "CEDAR"
    if cedar_dir.exists():
        samples = CEDARDataset(cedar_dir).load_samples()
        by_w = {}
        for s in samples:
            entry = by_w.setdefault(s.writer_id, {"genuine": [], "forgery": []})
            entry["genuine" if s.is_genuine else "forgery"].append(str(s.path))
        catalog["cedar"] = by_w

    return catalog


def _encode_png_data_url(img: np.ndarray) -> str:
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise ValueError("PNG kodlama hatası.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _encode_heatmap_color_data_url(heatmap_01: np.ndarray) -> str:
    hm_u8 = np.clip(heatmap_01 * 255.0, 0, 255).astype(np.uint8)
    hm_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_TURBO)
    # RGBA üret: düşük ısı (<0.20) şeffaf kalsın ki frontend sürgüsüyle temiz bindirilsin
    alpha = np.clip((heatmap_01 - 0.18) / 0.82, 0.0, 1.0) * 255.0
    rgba = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = alpha.astype(np.uint8)
    ok, buf = cv2.imencode(".png", rgba)
    if not ok:
        raise ValueError("Heatmap PNG kodlama hatası.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _run_pipeline(
    ref_arrays: list[np.ndarray],
    ref_labels: list[str],
    test_array: np.ndarray,
    ground_truth: str | None = None,
) -> dict[str, Any]:
    verifier = get_verifier()
    result = verifier.verify(ref_arrays, test_array, return_features=True)
    explanation = explain(ref_arrays, test_array, result, max_regions=3)

    cal = result.evidence["calibration"]
    per_ref = [
        {
            "index": i + 1,
            "label": ref_labels[i],
            "distance": result.distances[f"ref_{i + 1}"],
        }
        for i in range(len(ref_arrays))
    ]

    return {
        "decision": result.decision.value,
        "score": result.score,
        "raw_score": result.distances["raw_score"],
        "threshold": cal["upper_threshold"],
        "similarity_pct": result.evidence["similarity_pct"],
        "d_intra": result.d_intra,
        "d_eff": result.distances["d_eff"],
        "alpha": cal["alpha"],
        "k_refs": len(ref_arrays),
        "elapsed_ms": result.evidence["elapsed_ms"],
        "ground_truth": ground_truth,
        "per_ref_distances": per_ref,
        "suspicious_regions": explanation.suspicious_regions,
        "notes": explanation.notes,
        "disclaimer": "Bu çıktı yalnızca karar destek amaçlıdır; adli inceleme veya bilirkişi değerlendirmesinin yerine geçmez.",
        "images": {
            "overlay_png": _encode_png_data_url(explanation.overlay_rgb),
            "aligned_test_png": _encode_png_data_url(explanation.aligned_test),
            "heatmap_rgba_png": _encode_heatmap_color_data_url(explanation.heatmap),
            "alignment_overlay_png": _encode_png_data_url(explanation.alignment_overlay_rgb),
            "ref_preprocessed_pngs": [
                _encode_png_data_url(img) for img in result.evidence["ref_preprocessed"]
            ],
            "test_preprocessed_png": _encode_png_data_url(result.evidence["test_preprocessed"]),
        },
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    verifier = get_verifier()
    bundle = verifier.calibration_bundle or {}
    return {
        "status": "ok",
        "device": str(verifier.device),
        "checkpoint": str(verifier.checkpoint_path.name),
        "calibrations_by_k": bundle.get("calibrations_by_k", {}),
        "cpu_latency_ms_k3": bundle.get("cpu_latency_ms_k3"),
    }


@app.get("/api/demo/catalog")
def demo_catalog() -> dict[str, Any]:
    catalog = get_demo_catalog()
    datasets = []
    labels = {
        "bhsig260_test": "BHSig260 Test (Görmediği Yazarlar)",
        "cedar": "CEDAR Zero-Shot (Latin Alfabesi)",
    }
    for key, by_w in catalog.items():
        writers = [
            {
                "writer_id": w,
                "genuine_count": len(v["genuine"]),
                "forgery_count": len(v["forgery"]),
            }
            for w, v in sorted(by_w.items())
        ]
        datasets.append({"id": key, "label": labels.get(key, key), "writers": writers})
    return {"datasets": datasets}


class DemoVerifyRequest(BaseModel):
    dataset: str = "bhsig260_test"
    writer_id: str
    k_refs: int = 5
    test_kind: str = "forgery"  # "genuine" | "forgery"
    test_index: int = 0


@app.post("/api/demo/verify")
def demo_verify(req: DemoVerifyRequest) -> dict[str, Any]:
    catalog = get_demo_catalog()
    if req.dataset not in catalog or req.writer_id not in catalog[req.dataset]:
        raise HTTPException(status_code=404, detail="Seçilen veri seti veya yazar bulunamadı.")

    w_data = catalog[req.dataset][req.writer_id]
    k = max(1, min(5, req.k_refs))
    gen_paths = w_data["genuine"]
    forg_paths = w_data["forgery"]

    ref_paths = gen_paths[:k]
    if req.test_kind == "genuine":
        remaining = gen_paths[k:]
        if not remaining:
            raise HTTPException(status_code=400, detail="Yeterli gerçek test imzası yok.")
        test_path = remaining[req.test_index % len(remaining)]
        gt = "Gerçek (Genuine)"
    else:
        if not forg_paths:
            raise HTTPException(status_code=400, detail="Sahte test imzası bulunamadı.")
        test_path = forg_paths[req.test_index % len(forg_paths)]
        gt = "Sahte (Skilled Forgery)"

    ref_arrays = [read_image_unicode(p) for p in ref_paths]
    ref_labels = [f"Ref #{i + 1} ({Path(p).name})" for i, p in enumerate(ref_paths)]
    test_array = read_image_unicode(test_path)
    return _run_pipeline(ref_arrays, ref_labels, test_array, ground_truth=gt)


@app.post("/api/verify")
async def verify_uploaded(
    refs: list[UploadFile] = File(...),
    test: UploadFile = File(...),
) -> dict[str, Any]:
    if len(refs) < 1 or len(refs) > 5:
        raise HTTPException(status_code=400, detail="1 ile 5 arasında referans imza yüklemelisiniz.")

    ref_arrays: list[np.ndarray] = []
    ref_labels: list[str] = []
    for idx, f in enumerate(refs):
        raw = await f.read()
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise HTTPException(status_code=400, detail=f"Referans görüntü okunamadı: {f.filename}")
        ref_arrays.append(img)
        ref_labels.append(f"Ref #{idx + 1} ({f.filename or 'image'})")

    test_raw = await test.read()
    test_img = cv2.imdecode(np.frombuffer(test_raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if test_img is None:
        raise HTTPException(status_code=400, detail=f"Test görüntüsü okunamadı: {test.filename}")

    return _run_pipeline(ref_arrays, ref_labels, test_img, ground_truth=None)


# Production build (web/dist) mevcutsa tek sunucudan servis et
WEB_DIST = PROJECT_ROOT / "web" / "dist"
if WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIST), html=True), name="static")
