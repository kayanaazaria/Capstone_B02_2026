"""1D-CNN + BiGRU + attention pooling (registry name: 1dcnn_bigru_attention)."""
import torch
import torch.nn as nn

from config import MODEL_CONFIGS
from models.common import AttentionPooling, build_cnn_frontend, build_fc_head


class CNN1D_BiGRU_Attention_FallDetector(nn.Module):
    """CNN frontend -> BiGRU (full sequence) -> attention pooling -> fc.

    Input (B, 150, 56) -> logits (B,).
    Readout: additive attention over all 37 BiGRU output steps.
    """

    def __init__(self, model_config=None):
        super().__init__()
        cfg = (
            model_config
            if model_config is not None
            else MODEL_CONFIGS["1dcnn_bigru_attention"]
        )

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
        self.attention = AttentionPooling(2 * hidden, cfg["attention_hidden_size"])
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = build_fc_head(2 * hidden, cfg["fc_hidden_size"], dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block(x.transpose(1, 2))
        x = x.transpose(1, 2)        # (B, 37, 128)
        gru_out, _ = self.gru(x)     # (B, 37, 2H)
        pooled = self.dropout(self.attention(gru_out))
        logits = self.fc(pooled)
        return logits.squeeze(-1)
