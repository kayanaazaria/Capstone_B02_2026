"""1D-CNN + bidirectional GRU fall detector (registry name: 1dcnn_bigru)."""
import torch
import torch.nn as nn

from config import MODEL_CONFIGS
from models.common import (
    bidirectional_last_hidden,
    build_cnn_frontend,
    build_fc_head,
)


class CNN1D_BiGRU_FallDetector(nn.Module):
    """CNN frontend -> BiGRU -> concat(forward h_n, backward h_n) -> fc.

    Input (B, 150, 56) -> logits (B,).
    Readout uses h_n instead of gru_out[:, -1] because the backward
    direction has only seen one timestep at the last index.
    """

    def __init__(self, model_config=None):
        super().__init__()
        cfg = model_config if model_config is not None else MODEL_CONFIGS["1dcnn_bigru"]

        hidden = cfg["rnn_hidden_size"]
        num_layers = cfg["rnn_num_layers"]
        dropout_rate = cfg["dropout_rate"]

        self.conv_block = build_cnn_frontend(cfg)
        self.gru = nn.GRU(
            input_size=cfg["conv_channels"][-1],
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate if num_layers > 1 else 0.0,
        )
        self.fc = build_fc_head(2 * hidden, cfg["fc_hidden_size"], dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block(x.transpose(1, 2))  # (B, 128, 37)
        x = x.transpose(1, 2)                   # (B, 37, 128)
        _, h_n = self.gru(x)
        logits = self.fc(bidirectional_last_hidden(h_n))
        return logits.squeeze(-1)
