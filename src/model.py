"""
Arsitektur model LSTM.

PENTING: kelas ini harus sama persis dengan arsitektur yang dipakai saat
melatih file .pt di folder models/ (lihat notebooks/*.ipynb). Jika arsitektur
di sini diubah, model lama tidak akan bisa di-load lagi via load_state_dict.
"""

import torch
import torch.nn as nn

from . import config


class LSTMRegressor(nn.Module):
    """LSTM sederhana untuk regresi harga Close hari berikutnya."""

    def __init__(
        self,
        input_size: int = len(config.FEATURE_COLS),
        hidden_size: int = config.HIDDEN_SIZE,
        num_layers: int = config.NUM_LAYERS,
        dropout: float = config.DROPOUT,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_step = out[:, -1, :]
        return self.fc(last_step)


def load_model(stock_code: str, device: torch.device = None) -> LSTMRegressor:
    """Muat model LSTM terlatih untuk satu kode saham."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMRegressor().to(device)
    state_dict = torch.load(config.model_path(stock_code), map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model
