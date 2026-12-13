"""Signature-ML Yerel Demo Arayüzü (Streamlit — M0 İskeleti, M6'da doldurulacak).

Çalıştırma:
    streamlit run src/app.py
"""

from __future__ import annotations


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="Signature-ML Demo", layout="wide")
    st.title("Signature-ML — Offline İmza Doğrulama (Faz 1)")
    st.warning(
        "Bu çıktı karar destek niteliğindedir; bilirkişi incelemesinin yerine geçmez."
    )

    col_ref, col_test = st.columns(2)
    with col_ref:
        st.subheader("1. Referans İmzalar (3–5 adet)")
        st.file_uploader(
            "Aynı kişiye ait gerçek referans imzaları yükleyin",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            accept_multiple_files=True,
        )

    with col_test:
        st.subheader("2. Test İmzası (1 adet)")
        st.file_uploader(
            "Doğrulanacak test imzasını yükleyin",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            accept_multiple_files=False,
        )

    st.divider()
    st.subheader("3. Doğrulama Sonucu (M6'da aktif edilecek)")
    st.info(
        "Benzerlik skoru, karar etiketi (ACCEPT/REVIEW/REJECT) ve referans içi tutarlılık "
        "(d_intra) burada gösterilecektir."
    )

    with st.expander("Görsel Fark Haritası / Şüpheli Bölge İşaretleme (Faz 2 Hook)"):
        st.caption(
            "Faz 2'de `src/explain.py` aktif olduğunda, modelin imzanın hangi bölgelerini "
            "tutarsız veya şüpheli gördüğü doğrudan imza görseli üzerinde ısı haritası ve "
            "kutularla işaretlenecektir."
        )


if __name__ == "__main__":
    main()
