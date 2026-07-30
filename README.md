# Stock Prediction Dashboard

Dashboard prediksi harga saham menggunakan **Long Short-Term Memory (LSTM)**
berbasis **Streamlit**, dengan tampilan modern (tema custom, hero banner,
kartu metrik) dan prediksi **multi-horizon** (1 hari s/d 3 bulan) lengkap
dengan estimasi akurasi **MAPE** per horizon. Data historis diambil otomatis
dari Yahoo Finance.

##  Fitur Utama

- **Prediksi multi-horizon** -- 1 Hari, 3 Hari, 1 Minggu, 2 Minggu, hingga
  1 Bulan. Untuk horizon > 1 hari, model (yang hanya dilatih 1-hari-ke-depan)
  dipakai secara **rekursif**: prediksi hari ke-t jadi bagian input untuk
  memprediksi hari ke-(t+1).
- **MAPE per horizon** -- setiap horizon dievaluasi lewat *backtest* pada
  test set historis (data yang tidak dipakai training), jadi kamu bisa
  lihat langsung seberapa reliabel prediksi untuk horizon yang dipilih
  (semakin jauh horizon, MAPE biasanya semakin besar -- ini ditampilkan
  apa adanya, bukan disembunyikan).
- **Tampilan modern ala aplikasi trading saham** -- terinspirasi Stockbit:
  header bersih dengan aksen hijau, kartu "quote" harga besar + pill
  hijau/merah untuk naik/turun (bukan `st.metric` yang bisa terpotong),
  layout memakai lebar layar penuh di desktop (`dashboard/assets/style.css`
  + `dashboard/components/theme.py`).

## Catatan Penyesuaian dari Rencana Awal

Dokumen rencana proyek menyebutkan saham **BREN, BYAN, TLKM** dan model
berbasis **TensorFlow/Keras (.keras)**. File yang diunggah (`Dashboard.zip`)
ternyata berisi model dan scaler yang sudah dilatih untuk saham berbeda,
menggunakan framework berbeda:

| Rencana awal | Yang tersedia di `Dashboard.zip` |
|---|---|
| BREN, BYAN, TLKM | **TLKM, BYAN, ASII** |
| Model `.keras` (TensorFlow) | Model `.pt` (**PyTorch**, `state_dict`) |

Dashboard ini dibangun mengikuti **artefak yang benar-benar tersedia**
(TLKM, BYAN, ASII / PyTorch), karena itulah model yang sudah dilatih dan bisa
langsung dipakai untuk inference. Menambahkan saham **BREN** sangat mudah
kalau modelnya sudah dilatih -- lihat bagian [Menambah Saham Baru](#menambah-saham-baru).

Satu file model punya salah ketik dari sumber aslinya
(`best_lstm_ASSI.pt` -> seharusnya "ASII"); di proyek ini sudah
diganti namanya menjadi `best_lstm_ASII.pt` agar konsisten dengan
`scaler_ASII.pkl` dan kode saham `ASII`.

## Struktur Proyek

```
stock_prediction_dashboard/
├── .streamlit/
│   └── config.toml            # tema warna native Streamlit
│
├── data/
│   ├── raw/                   # cache CSV historis (hasil src/download_data.py)
│   └── processed/             # (opsional) data hasil preprocessing untuk training
│
├── models/                    # model LSTM terlatih (.pt), satu per saham
├── scalers/                   # MinMaxScaler terlatih (.pkl), satu per saham
├── notebooks/                  # notebook eksperimen asli (referensi/dokumentasi)
│
├── src/
│   ├── config.py               # path, daftar saham, hyperparameter, HORIZON_OPTIONS
│   ├── model.py                 # arsitektur LSTMRegressor + load_model()
│   ├── download_data.py         # unduh data training dari Yahoo Finance
│   ├── preprocess.py            # scaling, sliding-window sequence, inverse-transform
│   ├── train.py                  # training pipeline (offline, tidak dipanggil dashboard)
│   └── predict.py                # forecast() rekursif multi-horizon + backtest_mape()
│
├── dashboard/
│   ├── app.py                    # Home
│   ├── pages/
│   │   ├── 1_Prediction.py        # pilih horizon, prediksi + MAPE
│   │   ├── 2_Historical_Data.py
│   │   └── 3_About.py
│   ├── components/
│   │   ├── charts.py               # line, candlestick, volume, forecast path, MAPE bar
│   │   ├── formatting.py           # format Rupiah, persen, tanggal Indonesia
│   │   └── theme.py                 # apply_theme(), hero(), accuracy_pill()
│   └── assets/
│       └── style.css                # CSS tema modern (gradient, kartu, badge)
│
├── requirements.txt
└── README.md
```

## Instalasi

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Menjalankan Dashboard

```bash
streamlit run dashboard/app.py
```

Dashboard **tidak melakukan training** saat dijalankan -- ia hanya memuat
model & scaler yang sudah ada di `models/` dan `scalers/`, lalu:

```
Yahoo Finance -> download data terbaru -> preprocessing -> load scaler
              -> load model -> prediksi -> visualisasi
```

Setiap kali halaman **Prediction** atau **Historical Data** dibuka, data
terbaru diambil langsung dari Yahoo Finance (di-cache 5 menit lewat
`st.cache_data` agar tidak membebani API saat navigasi berulang).

### Halaman

- **Home** -- deskripsi aplikasi, metode LSTM, daftar saham, info proyek.
- **Prediction** -- pilih saham & horizon (1 Hari s/d 1 Bulan), ambil data
  terbaru, tampilkan harga terakhir, harga prediksi, persentase perubahan,
  tanggal target, **MAPE & RMSE (test set)** untuk horizon terpilih, grafik
  perbandingan MAPE di semua horizon, serta grafik historis + lintasan
  prediksi.
- **Historical Data** -- data historis dalam line chart, candlestick chart,
  volume perdagangan, dan tabel data (bisa diunduh sebagai CSV).
- **About** -- penjelasan metode LSTM, sumber data, dan identitas
  pengembang (silakan sesuaikan bagian identitas di
  `dashboard/pages/3_About.py`).


## Menambah Saham Baru

1. Tambahkan barisnya di `src/config.py`:
   ```python
   TICKERS = {
       ...,
       "BREN": "BREN.JK",
   }
   STOCK_NAMES = {
       ...,
       "BREN": "PT Barito Renewables Energy Tbk",
   }
   ```
2. Jalankan `python -m src.download_data BREN` lalu `python -m src.train BREN`.
3. Selesai -- dropdown saham di dashboard otomatis menampilkan BREN.

## Model

- Arsitektur: LSTM 2 layer (64 hidden units) + fully-connected head
  (`Linear(64,32) -> ReLU -> Dropout -> Linear(32,1)`), lihat `src/model.py`.
- Window size: 60 hari perdagangan.
- Fitur input: `Open, High, Low, Close, Volume`.
- Target: `Close` hari perdagangan berikutnya.
- Setiap saham punya model (`.pt`) dan scaler (`.pkl`) sendiri, karena
  karakteristik pergerakan harga tiap saham berbeda.

## Cara Kerja Prediksi Multi-Horizon (Penting)

Model LSTM (`src/model.py`) hanya dilatih untuk memprediksi **Close 1 hari
ke depan** dari 60 hari OHLCV historis. Untuk horizon lebih panjang, dipakai
strategi **rekursif** (`src/predict.py -> recursive_forecast_batch`):

1. Prediksi Close hari ke-1 dari 60 hari data historis nyata.
2. Bentuk "hari sintetis" untuk hari ke-1: `Open = High = Low = Close =
   harga prediksi`, `Volume = volume terakhir yang diketahui`.
3. Geser window (buang hari terlama, tambahkan hari sintetis), lalu
   prediksi hari ke-2. Ulangi sampai horizon tercapai.

Ini adalah pendekatan standar untuk model 1-step-ahead yang dipakai
multi-step, tapi **error bisa terakumulasi** semakin jauh horizonnya --
karena itu setiap horizon punya MAPE sendiri dari backtest, bukan angka
tunggal yang diklaim berlaku untuk semua horizon. Selalu perhatikan nilai
MAPE yang ditampilkan sebelum menginterpretasikan hasil prediksi horizon
panjang.

## Disclaimer

Prediksi yang ditampilkan bersifat estimatif berdasarkan pola data historis
dan **bukan merupakan rekomendasi atau nasihat investasi**. Selalu lakukan
riset mandiri sebelum mengambil keputusan finansial.
