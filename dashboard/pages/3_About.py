"""About -- penjelasan metode, sumber data, dan identitas pengembang."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src import config
from dashboard.components.theme import apply_theme, hero

st.set_page_config(page_title="About | Stock Dashboard", page_icon="ℹ️", layout="wide")
apply_theme()

def hero(title, subtitle):
    st.markdown(
        f"""
        <div style="padding:20px;border-left:4px solid #00C853;background:#f8f9fa;border-radius:8px;">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.subheader("Metode: Long Short-Term Memory (LSTM)")
st.markdown(
    """
    **LSTM (Long Short-Term Memory)** adalah salah satu arsitektur *Recurrent
    Neural Network* (RNN) yang dirancang khusus untuk mempelajari pola pada
    data sekuensial / *time series*, seperti pergerakan harga saham dari
    waktu ke waktu.

    Berbeda dengan RNN biasa yang cenderung "lupa" informasi dari langkah
    waktu yang jauh (*vanishing gradient*), LSTM memiliki mekanisme *gate*
    (input gate, forget gate, output gate) yang memungkinkannya menyimpan
    atau membuang informasi jangka panjang secara selektif. Karakteristik
    ini membuat LSTM cocok untuk memodelkan tren dan pola historis harga
    saham yang berlangsung selama puluhan hari perdagangan.

    **Alur kerja model pada proyek ini:**
    """
)

st.markdown(
    f"""
    1. Data historis `{", ".join(config.FEATURE_COLS)}` diambil dari Yahoo Finance.
    2. Data dinormalisasi ke rentang 0-1 menggunakan `MinMaxScaler`.
    3. Data dibentuk menjadi sequence sliding-window sepanjang
       **{config.WINDOW_SIZE} hari perdagangan** sebagai input model.
    4. Model LSTM ({config.NUM_LAYERS} layer, {config.HIDDEN_SIZE} hidden units)
       memprediksi harga **Close** hari berikutnya.
    5. Hasil prediksi (masih dalam skala 0-1) dikembalikan ke skala harga
       asli (invers dari `MinMaxScaler`).
    """
)

st.divider()

st.subheader("Prediksi Multi-Horizon (Rekursif) & MAPE")
st.markdown(
    f"""
    Model hanya dilatih untuk memprediksi **1 hari perdagangan ke depan**.
    Untuk pilihan horizon lain di halaman **Prediction**
    ({", ".join(config.HORIZON_OPTIONS.keys())}), dashboard menjalankan
    model secara **rekursif**: prediksi Close hari ke-t dipakai sebagai
    bagian dari input sequence untuk memprediksi hari ke-(t+1), dan
    seterusnya. Karena Open/High/Low/Volume hari ke-t yang sebenarnya
    belum diketahui, dashboard memakai asumsi sederhana: Open = High = Low
    = Close = harga prediksi, dan Volume mengikuti nilai terakhir yang
    diketahui.

    Konsekuensinya, **error cenderung terakumulasi semakin jauh
    horizonnya**. Karena itu, setiap horizon dievaluasi ulang lewat
    *backtest* pada data historis (test set 15% terakhir, tidak pernah
    dipakai untuk training) untuk menghasilkan **MAPE (Mean Absolute
    Percentage Error)** -- ditampilkan di halaman Prediction supaya kamu
    tahu seberapa reliabel prediksi untuk horizon yang dipilih.
    """
)

st.divider()

st.subheader("Sumber Data")
st.markdown(
    """
    Seluruh data harga saham diambil dari **Yahoo Finance** melalui pustaka
    Python [`yfinance`](https://pypi.org/project/yfinance/). Data yang
    digunakan mencakup kolom `Date`, `Open`, `High`, `Low`, `Close`, dan
    `Volume`.

    - Data pelatihan model: 5 tahun terakhir per saham.
    - Data pada halaman **Prediction** & **Historical Data**: diambil
      *real-time* setiap kali halaman dibuka -- dashboard tidak menyimpan
      salinan harian ke database.
    """
)

st.divider()

st.subheader("Daftar Saham")
for code, ticker in config.TICKERS.items():
    st.markdown(f"- **{code}** ({ticker}) -- {config.STOCK_NAMES.get(code, '')}")

st.divider()

st.subheader("Batasan & Disclaimer")
st.warning(
    """
    - Prediksi model bersifat **estimasi statistik** berdasarkan pola data
      historis, dan **tidak memperhitungkan** berita, sentimen pasar,
      kebijakan perusahaan, kondisi makroekonomi, maupun faktor fundamental
      lainnya.
    - Performa model di masa lalu (pada data historis / test set) **tidak
      menjamin** akurasi prediksi di masa depan.
    - Dashboard ini dibuat untuk **tujuan edukasi/riset** dan bukan
      merupakan rekomendasi maupun nasihat investasi. Selalu lakukan riset
      mandiri dan konsultasikan keputusan finansial dengan ahli yang
      berkompeten.
    """
)

st.divider()

st.subheader(" Identitas Pengembang")

st.markdown("""
Dashboard ini dikembangkan sebagai bagian dari proyek Praktik Kerja Lapangan (PKL)
mengenai **Prediksi Harga Saham menggunakan Long Short-Term Memory (LSTM)** berbasis
**Streamlit**.

### Pengembang
- **Nama:** Dwi Fajar Novianto
- **Program Studi:** Matematika
- **Institusi:** Universitas Negeri Yogyakarta

### Kontak
- 🌐 **GitHub:** https://github.com/Bigg-2025
- 💼 **LinkedIn:** https://www.linkedin.com/in/dwi-fajar-novianto
""")
