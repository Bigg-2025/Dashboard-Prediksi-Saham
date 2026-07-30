"""
Konfigurasi pusat untuk Stock Prediction Dashboard.

Semua path, daftar saham, dan hyperparameter model didefinisikan di sini
agar training pipeline (src/train.py) dan dashboard (dashboard/app.py)
selalu konsisten satu sama lain.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Path dasar proyek
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
SCALERS_DIR = BASE_DIR / "scalers"

for _dir in (DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, SCALERS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Daftar saham
# ---------------------------------------------------------------------------
# key   -> kode saham yang ditampilkan di dashboard
# value -> ticker Yahoo Finance (Bursa Efek Indonesia = akhiran .JK)
#
# Catatan: paket model yang tersedia saat ini dilatih untuk TLKM, BYAN, dan
# ASII (bukan BREN). Jika model BREN sudah dilatih, cukup tambahkan barisnya
# di sini dan letakkan best_lstm_BREN.pt / scaler_BREN.pkl di folder yang
# sesuai -- tidak ada kode lain yang perlu diubah.
TICKERS = {
    "TLKM": "TLKM.JK",
    "BYAN": "BYAN.JK",
    "ASII": "ASII.JK",
}

STOCK_NAMES = {
    "TLKM": "PT Telkom Indonesia Tbk",
    "BYAN": "PT Bayan Resources Tbk",
    "ASII": "PT Astra International Tbk",
}

# Nama file model per kode saham (relatif terhadap MODELS_DIR / SCALERS_DIR)
MODEL_FILENAMES = {code: f"best_lstm_{code}.pt" for code in TICKERS}
SCALER_FILENAMES = {code: f"scaler_{code}.pkl" for code in TICKERS}

# ---------------------------------------------------------------------------
# Fitur & preprocessing (harus SAMA PERSIS dengan proses training)
# ---------------------------------------------------------------------------
FEATURE_COLS = ["Open", "High", "Low", "Close", "Volume"]
TARGET_COL = "Close"
TARGET_IDX = FEATURE_COLS.index(TARGET_COL)

WINDOW_SIZE = 60          # jumlah hari perdagangan yang dipakai sebagai input sequence
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.85          # kumulatif: 70% train, 15% val, 15% test

# Periode data historis yang diambil dari Yahoo Finance
TRAIN_PERIOD = "5y"
# Untuk inference kita hanya butuh sedikit lebih dari WINDOW_SIZE hari kerja,
# tapi diminta lebih longgar supaya tetap cukup walau ada hari libur bursa.
INFERENCE_LOOKBACK_PERIOD = "6mo"

# ---------------------------------------------------------------------------
# Arsitektur & training hyperparameters (harus SAMA PERSIS dengan model.py
# yang dipakai saat training, karena disimpan sebagai state_dict PyTorch)
# ---------------------------------------------------------------------------
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2

EPOCHS = 150
PATIENCE = 15
LEARNING_RATE = 1e-3
BATCH_SIZE = 32
SEED = 42


# ---------------------------------------------------------------------------
# Horizon prediksi multi-hari
# ---------------------------------------------------------------------------
# Model dilatih untuk memprediksi HANYA 1 hari ke depan. Untuk horizon > 1,
# dashboard melakukan forecasting rekursif: hasil prediksi hari ke-t dipakai
# sebagai bagian dari input untuk memprediksi hari ke-(t+1), dst. Error bisa
# terakumulasi semakin jauh horizonnya -- karena itu tiap horizon punya nilai
# MAPE (dari backtest) masing-masing yang ditampilkan ke pengguna.
#
# Nilai = jumlah HARI PERDAGANGAN (bukan hari kalender).
HORIZON_OPTIONS = {
    "1 Hari": 1,
    "3 Hari": 3,
    "1 Minggu": 7,
    "2 Minggu": 10,
    "1 Bulan": 22,
}
DEFAULT_HORIZON_LABEL = "1 Hari"

# Batas maksimum jumlah sample backtest per horizon (agar tetap responsif)
MAX_BACKTEST_SAMPLES = 300


def model_path(stock_code: str) -> Path:
    return MODELS_DIR / MODEL_FILENAMES[stock_code]


def scaler_path(stock_code: str) -> Path:
    return SCALERS_DIR / SCALER_FILENAMES[stock_code]


def raw_data_path(stock_code: str) -> Path:
    return DATA_RAW_DIR / f"{stock_code}.csv"
