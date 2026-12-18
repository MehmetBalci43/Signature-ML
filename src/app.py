"""Signature-ML Fonksiyonel Karar Destek Arayüzü (Streamlit — M6 + Görsel Açıklanabilirlik).

Çalıştırma:
    streamlit run src/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import BHSig260Dataset, CEDARDataset  # noqa: E402
from src.explain import explain  # noqa: E402
from src.inference import Decision, SignatureVerifier  # noqa: E402
from src.preprocess import read_image_unicode  # noqa: E402

DEFAULT_CHECKPOINT = PROJECT_ROOT / "runs" / "m3_resnet18" / "best.pt"
DEFAULT_CALIBRATION = PROJECT_ROOT / "runs" / "calibration.json"


@st.cache_resource(show_spinner="Model ve kalibrasyon yükleniyor...")
def _load_verifier(ckpt_path: str, cal_path: str) -> SignatureVerifier:
    cal = cal_path if Path(cal_path).exists() else None
    return SignatureVerifier(ckpt_path, cal, device="cpu")


@st.cache_data(show_spinner=False)
def _load_demo_catalog() -> dict[str, dict[str, dict[str, list[str]]]]:
    """BHSig260 Test ve CEDAR yazarlarından tek tıkla demo örnekleri hazırlar."""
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
        catalog["BHSig260 (Test — Görmediği Yazarlar)"] = by_w

    cedar_dir = PROJECT_ROOT / "data" / "CEDAR"
    if cedar_dir.exists():
        samples = CEDARDataset(cedar_dir).load_samples()
        by_w = {}
        for s in samples:
            entry = by_w.setdefault(s.writer_id, {"genuine": [], "forgery": []})
            entry["genuine" if s.is_genuine else "forgery"].append(str(s.path))
        catalog["CEDAR (Zero-Shot — Latin Alfabesi)"] = by_w

    return catalog


def _decode_uploaded_file(uploaded: Any) -> np.ndarray:
    data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Görüntü çözümlenemedi: {uploaded.name}")
    return img


def main() -> None:
    st.set_page_config(
        page_title="Signature-ML — İmza Doğrulama Karar Destek",
        page_icon="✍️",
        layout="wide",
    )

    st.title("✍️ Signature-ML — Offline İmza Doğrulama & Görsel Analiz")
    st.warning(
        "**Önemli Uyarı:** Bu sistem yalnızca **karar destek** niteliğindedir; "
        "adli inceleme veya bilirkişi değerlendirmesinin yerine geçmez."
    )

    # Kenar çubuğu: Model & Kaynak Seçimi
    with st.sidebar:
        st.header("Ayarlar & Model")
        ckpt_str = st.text_input("Model Checkpoint (.pt)", value=str(DEFAULT_CHECKPOINT))
        cal_str = st.text_input("Kalibrasyon (.json)", value=str(DEFAULT_CALIBRATION))

        if not Path(ckpt_str).exists():
            st.error(f"Model dosyası bulunamadı: `{ckpt_str}`")
            st.stop()

        verifier = _load_verifier(ckpt_str, cal_str)
        st.success("Model CPU üzerinde hazır!")

        st.divider()
        mode = st.radio(
            "Giriş Modu",
            options=["Hazır Veri Setinden Hızlı Test", "Kendi İmzalarını Yükle"],
            index=0,
        )

    ref_arrays: list[np.ndarray] = []
    ref_labels: list[str] = []
    test_array: np.ndarray | None = None
    test_ground_truth: str | None = None

    if mode == "Hazır Veri Setinden Hızlı Test":
        catalog = _load_demo_catalog()
        if not catalog:
            st.info("Yerel veri seti bulunamadı. Soldan 'Kendi İmzalarını Yükle' modunu seçin.")
            st.stop()

        c1, c2, c3, c4 = st.columns([2, 1.5, 1, 1.5])
        with c1:
            ds_label = st.selectbox("Veri Seti", list(catalog.keys()))
        writers = sorted(catalog[ds_label].keys())
        with c2:
            writer_id = st.selectbox("Yazar", writers)
        with c3:
            k_refs = st.slider("Referans Sayısı (k)", min_value=3, max_value=5, value=5)
        with c4:
            test_kind = st.radio(
                "Test İmzası Tipi",
                options=["Gerçek (Genuine)", "Sahte (Skilled Forgery)"],
                horizontal=True,
            )

        w_data = catalog[ds_label][writer_id]
        gen_paths = w_data["genuine"]
        forg_paths = w_data["forgery"]

        ref_paths = gen_paths[:k_refs]
        if test_kind.startswith("Gerçek"):
            test_idx = st.slider("Gerçek Test Örneği #", 0, max(0, len(gen_paths) - k_refs - 1), 0)
            test_path = gen_paths[k_refs + test_idx]
            test_ground_truth = "Gerçek (Genuine)"
        else:
            test_idx = st.slider("Sahte Test Örneği #", 0, max(0, len(forg_paths) - 1), 0)
            test_path = forg_paths[test_idx]
            test_ground_truth = "Sahte (Skilled Forgery)"

        ref_arrays = [read_image_unicode(p) for p in ref_paths]
        ref_labels = [f"Ref #{i + 1} ({Path(p).name})" for i, p in enumerate(ref_paths)]
        test_array = read_image_unicode(test_path)

    else:
        col_ref, col_test = st.columns(2)
        with col_ref:
            st.subheader("1. Referans İmzalar (3–5 adet)")
            uploaded_refs = st.file_uploader(
                "Aynı kişiye ait gerçek referans imzaları yükleyin",
                type=["png", "jpg", "jpeg", "tif", "tiff"],
                accept_multiple_files=True,
            )
        with col_test:
            st.subheader("2. Test İmzası (1 adet)")
            uploaded_test = st.file_uploader(
                "Doğrulanacak test imzasını yükleyin",
                type=["png", "jpg", "jpeg", "tif", "tiff"],
                accept_multiple_files=False,
            )

        if uploaded_refs and uploaded_test:
            ref_arrays = [_decode_uploaded_file(f) for f in uploaded_refs[:5]]
            ref_labels = [f"Ref #{i + 1} ({f.name})" for i, f in enumerate(uploaded_refs[:5])]
            test_array = _decode_uploaded_file(uploaded_test)
        else:
            st.info("Devam etmek için en az 3 referans imza ve 1 test imzası yükleyin.")
            st.stop()

    assert test_array is not None and len(ref_arrays) >= 1

    # Doğrulama + Görsel Açıklanabilirlik
    result = verifier.verify(ref_arrays, test_array, return_features=True)
    explanation = explain(ref_arrays, test_array, result, max_regions=3)

    st.divider()

    # Karar ve Ana Metrikler
    cal = result.evidence["calibration"]
    sim_pct = result.evidence["similarity_pct"]
    elapsed_ms = result.evidence["elapsed_ms"]

    if result.decision == Decision.ACCEPT:
        st.success(f"### Karar: KABUL (ACCEPT) — Benzerlik Göstergesi: %{sim_pct:.1f}")
    elif result.decision == Decision.REJECT:
        st.error(f"### Karar: RET (REJECT — Şüpheli/Sahte) — Benzerlik Göstergesi: %{sim_pct:.1f}")
    else:
        st.warning(f"### Karar: İNCELEME (REVIEW) — Benzerlik Göstergesi: %{sim_pct:.1f}")

    if test_ground_truth is not None:
        st.caption(f"Demo doğrulama etiketi (gerçek durum): **{test_ground_truth}**")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Kalibre Uyumsuzluk Skoru", f"{result.score:.3f}", help="Düşük skor = referanslara daha yakın")
    m2.metric("Karar Eşiği (Val)", f"{cal['upper_threshold']:.3f}", help="Skor ≤ eşik ise KABUL")
    m3.metric("Referans İçi Tutarlılık (d_intra)", f"{result.d_intra:.4f}", help="Kişinin kendi imzalarının değişkenliği")
    m4.metric("CPU Süresi", f"{elapsed_ms:.0f} ms")

    # Görsel Analiz Sekmeleri
    tab_heat, tab_align, tab_prep = st.tabs(
        [
            "🔍 Şüpheli Bölge Isı Haritası",
            "📐 Hizalanmış Vuruş Karşılaştırması",
            "🧪 Ön İşleme & Referans Kırılımı",
        ]
    )

    with tab_heat:
        col_left, col_right = st.columns([1.4, 1.0])
        with col_left:
            st.image(
                explanation.overlay_rgb,
                caption="Test İmzası Üzerinde Şüpheli Bölge Isı Haritası ve Odak Kutuları",
                use_container_width=True,
            )
            st.caption(explanation.notes)
        with col_right:
            st.subheader("Tespit Edilen Şüpheli Bölgeler")
            if explanation.suspicious_regions:
                for reg in explanation.suspicious_regions:
                    st.markdown(f"- **{reg['summary']}**")
            else:
                st.success("Belirgin bir bölgesel tutarsızlık yoğunlaşması tespit edilmedi.")

            st.divider()
            st.subheader("Her Referansla Mesafe Kırılımı")
            ref_rows = {
                ref_labels[i]: result.distances[f"ref_{i + 1}"]
                for i in range(len(ref_arrays))
            }
            st.bar_chart(ref_rows)

    with tab_align:
        st.image(
            explanation.alignment_overlay_rgb,
            caption="Mavi = En Yakın Referans İmza | Kırmızı = Hizalanmış Test İmzası | Koyu Mor = Örtüşen Vuruşlar",
            use_container_width=True,
        )

    with tab_prep:
        st.subheader("Ön İşleme Sonrası (128×256 Maskeli Gri Ton)")
        cols = st.columns(len(ref_arrays) + 1)
        for i, pre_img in enumerate(result.evidence["ref_preprocessed"]):
            cols[i].image(pre_img, caption=ref_labels[i], use_container_width=True)
        cols[-1].image(
            result.evidence["test_preprocessed"],
            caption="Test İmzası (Ön İşlenmiş)",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
