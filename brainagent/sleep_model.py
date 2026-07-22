from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class SleepStageNet(nn.Module):
    """Architecture used by the EEGAgent two-channel Sleep-EDF checkpoint."""

    def __init__(self, n_channels: int = 2, n_classes: int = 5):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(n_channels, 24, kernel_size=31, stride=1),
            nn.LayerNorm(170),
            nn.ReLU(),
            nn.AvgPool1d(5),
            nn.Conv1d(24, 64, kernel_size=5, stride=1),
            nn.LayerNorm(30),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.gru = nn.GRU(
            input_size=64,
            hidden_size=32,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Sequential(nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, total_len = x.shape
        sec_len = total_len // 15
        x = x.view(batch_size, 15, channels, sec_len).flatten(0, 1)
        x = self.cnn(x).reshape(batch_size, 15, -1)
        x, _ = self.gru(x)
        return self.fc(x[:, -1, :])


def load_sleep_model(checkpoint: str | Path, device: str = "cpu") -> SleepStageNet:
    path = Path(checkpoint)
    if not path.exists():
        raise FileNotFoundError(
            f"Sleep checkpoint is missing: {path}. Run `python scripts/bootstrap_assets.py`."
        )
    model = SleepStageNet()
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model
