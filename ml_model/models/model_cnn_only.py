"""1D-CNN only fall detector, no recurrent layer (registry name: cnn_only)."""
import torch
import torch.nn as nn

from config import MODEL_CONFIGS
from models.common import build_cnn_frontend, build_fc_head


class CNN1D_Only_FallDetector(nn.Module):
    """CNN frontend -> global average pool -> fc.

    Input (B, 150, 56) -> logits (B,).
    Ablation of the baseline: measures what the GRU adds.
    """

    def __init__(self, model_config=None):
        super().__init__()
        cfg = model_config if model_config is not None else MODEL_CONFIGS["cnn_only"]

        self.conv_block = build_cnn_frontend(cfg)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = build_fc_head(
            cfg["conv_channels"][-1], cfg["fc_hidden_size"], cfg["dropout_rate"]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block(x.transpose(1, 2))  # (B, 128, 37)
        logits = self.fc(self.pool(x).squeeze(-1))
        return logits.squeeze(-1)
