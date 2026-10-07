"""1D-CNN + LSTM fall detector (registry name: 1dcnn_lstm)."""
import torch
import torch.nn as nn

from config import MODEL_CONFIGS
from models.common import build_cnn_frontend, build_fc_head


class CNN1D_LSTM_FallDetector(nn.Module):
    """CNN frontend -> unidirectional LSTM -> last timestep -> fc.

    Input (B, 150, 56) -> logits (B,).
    Same readout as the baseline GRU (lstm_out[:, -1, :]).
    """

    def __init__(self, model_config=None):
        super().__init__()
        cfg = model_config if model_config is not None else MODEL_CONFIGS["1dcnn_lstm"]

        hidden = cfg["rnn_hidden_size"]
        num_layers = cfg["rnn_num_layers"]
        dropout_rate = cfg["dropout_rate"]

        self.conv_block = build_cnn_frontend(cfg)
        self.lstm = nn.LSTM(
            input_size=cfg["conv_channels"][-1],
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0.0,
        )
        self.fc = build_fc_head(hidden, cfg["fc_hidden_size"], dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block(x.transpose(1, 2))
        x = x.transpose(1, 2)
        lstm_out, _ = self.lstm(x)
        logits = self.fc(lstm_out[:, -1, :])
        return logits.squeeze(-1)
