"""Transformer encoder fall detector (registry name: transformer)."""
import math

import torch
import torch.nn as nn

from config import MODEL_CONFIGS
from models.common import build_fc_head


def sinusoidal_positional_encoding(max_len, d_model):
    position = torch.arange(max_len).unsqueeze(1).float()
    div_term = torch.exp(
        torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class Transformer_FallDetector(nn.Module):
    """Linear projection + sinusoidal PE -> pre-norm Transformer encoder -> mean pool -> fc.

    Input (B, 150, 56) -> logits (B,).
    Readout: mean over all tokens (no CLS token).
    """

    def __init__(self, model_config=None):
        super().__init__()
        cfg = model_config if model_config is not None else MODEL_CONFIGS["transformer"]

        d_model = cfg["d_model"]
        dropout_rate = cfg["dropout_rate"]
        self.max_len = cfg["max_len"]

        self.input_proj = nn.Linear(cfg["in_channels"], d_model)
        self.register_buffer(
            "pos_encoding",
            sinusoidal_positional_encoding(self.max_len, d_model),
            persistent=False,
        )
        self.input_dropout = nn.Dropout(dropout_rate)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=cfg["nhead"],
            dim_feedforward=cfg["dim_feedforward"],
            dropout=dropout_rate,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=cfg["num_layers"],
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d_model)
        self.fc = build_fc_head(d_model, cfg["fc_hidden_size"], dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        assert T <= self.max_len, f"Sequence length {T} > max_len {self.max_len}"

        x = self.input_proj(x) + self.pos_encoding[:T]
        x = self.input_dropout(x)
        x = self.norm(self.encoder(x))
        logits = self.fc(x.mean(dim=1))
        return logits.squeeze(-1)
