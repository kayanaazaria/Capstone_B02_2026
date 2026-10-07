"""BiLSTM + attention pooling on raw CSI (registry name: bilstm_attention)."""
import torch
import torch.nn as nn

from config import MODEL_CONFIGS
from models.common import AttentionPooling, build_fc_head


class BiLSTM_Attention_FallDetector(nn.Module):
    """BiLSTM over all 150 raw timesteps -> attention pooling -> fc.

    Input (B, 150, 56) -> logits (B,).
    Readout: additive attention over every BiLSTM output step, so the
    model can focus on the impact moment anywhere in the window.
    """

    def __init__(self, model_config=None):
        super().__init__()
        cfg = model_config if model_config is not None else MODEL_CONFIGS["bilstm_attention"]

        hidden = cfg["rnn_hidden_size"]
        num_layers = cfg["rnn_num_layers"]
        dropout_rate = cfg["dropout_rate"]

        self.lstm = nn.LSTM(
            input_size=cfg["in_channels"],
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
        lstm_out, _ = self.lstm(x)  # (B, 150, 2H)
        pooled = self.dropout(self.attention(lstm_out))
        logits = self.fc(pooled)
        return logits.squeeze(-1)
