"""
Home -- Stock Prediction Dashboard

Jalankan dari root folder proyek:
    streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src import config
from dashboard.components.theme import apply_theme, hero

st.set_page_config(
    page_title="Stock Prediction Dashboard",
    layout="wide",
)
apply_theme()

# ---------------------------------------------------------------------------
# Hero section
# ---------------------------------------------------------------------------
hero(
    " Stock Prediction Dashboard",
    "Prediksi harga penutupan saham syariah untuk beberapa hari ke depan menggunakan "
    "Long Short-Term Memory (LSTM), lengkap dengan estimasi akurasi (MAPE) tiap horizon.",
    badge="LSTM • STREAMLIT • YAHOO FINANCE",
)

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Tentang Aplikasi")
    st.markdown(
        """
        Dashboard ini memprediksi **harga penutupan (Close Price)** hari
        perdagangan berikutnya untuk sejumlah saham syariah di Bursa Efek
        Indonesia, menggunakan model **LSTM (Long Short-Term Memory)** yang
        dilatih pada data historis 5 tahun terakhir.

        Data historis diambil **otomatis dan real-time** dari Yahoo Finance
        setiap kali halaman prediksi dibuka -- dashboard ini tidak melatih
        ulang model, hanya melakukan *inference* dengan model yang sudah
        dilatih sebelumnya.
        """
    )

    st.subheader("Metode: LSTM")
    st.markdown(
        """
        **LSTM (Long Short-Term Memory)** adalah varian dari Recurrent
        Neural Network (RNN) yang dirancang untuk mempelajari pola jangka
        panjang pada data sekuensial/time series, seperti pergerakan harga
        saham dari hari ke hari.

        Setiap saham memiliki **model dan scaler tersendiri**, karena
        karakteristik pergerakan harga tiap saham berbeda-beda.
        """
    )

    st.subheader("Prediksi Multi-Horizon + Estimasi Akurasi")
    st.markdown(
        f"""
        Model dilatih untuk memprediksi **1 hari perdagangan ke depan**.
        Untuk melihat prediksi yang lebih jauh ({", ".join(config.HORIZON_OPTIONS.keys())}),
        dashboard menjalankan model secara **rekursif** (prediksi hari ini
        dipakai sebagai bagian input untuk memprediksi hari berikutnya).
        """
    )

with col2:
    st.subheader("Daftar Saham")
    for code, ticker in config.TICKERS.items():
        name = config.STOCK_NAMES.get(code, "")
        with st.container(border=True):
            st.markdown(f"**{code}** &nbsp;·&nbsp; `{ticker}`")
            st.caption(name)

    st.subheader("Ringkasan Model")
    with st.container(border=True):
        st.markdown(
            f"""
            - Arsitektur: LSTM {config.NUM_LAYERS} layer, {config.HIDDEN_SIZE} hidden units
            - Window size: {config.WINDOW_SIZE} hari perdagangan
            - Fitur input: {", ".join(config.FEATURE_COLS)}
            - Target: {config.TARGET_COL} hari berikutnya
            - Scaler: MinMaxScaler (0-1)
            - Horizon tersedia: {", ".join(config.HORIZON_OPTIONS.keys())}
            """
        )

st.divider()
st.markdown(
    " Buka halaman **Prediction** di sidebar kiri untuk melihat prediksi "
    "harga hari berikutnya, atau **Historical Data** untuk menelusuri data "
    "historis masing-masing saham."
)

st.caption(
    "⚠️ Prediksi yang ditampilkan bersifat estimatif berdasarkan pola data "
    "historis dan **bukan merupakan rekomendasi atau nasihat investasi**. "
    "Selalu lakukan riset mandiri sebelum mengambil keputusan finansial."
)
