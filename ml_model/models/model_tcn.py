"""Temporal Convolutional Network fall detector (registry name: tcn)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import MODEL_CONFIGS
from models.common import build_fc_head


class TemporalBlock(nn.Module):
    """[causal pad -> Conv1d -> BN -> ReLU -> Dropout] x2 + residual -> ReLU."""

    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout_rate):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)

        self.downsample = (
            nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dropout(self.relu(self.bn1(self.conv1(F.pad(x, (self.pad, 0))))))
        out = self.dropout(self.relu(self.bn2(self.conv2(F.pad(out, (self.pad, 0))))))
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCN_FallDetector(nn.Module):
    """Stack of dilated causal TemporalBlocks -> global average pool -> fc.

    Input (B, 150, 56) -> logits (B,).
    Readout: global average pooling over time, because the receptive
    field (125 steps) is shorter than the 150-step window.
    """

    def __init__(self, model_config=None):
        super().__init__()
        cfg = model_config if model_config is not None else MODEL_CONFIGS["tcn"]

        channels = cfg["tcn_channels"]
        dropout_rate = cfg["dropout_rate"]

        blocks = []
        prev = cfg["in_channels"]
        for d in cfg["dilations"]:
            blocks.append(
                TemporalBlock(prev, channels, cfg["kernel_size"], d, dropout_rate)
            )
            prev = channels
        self.tcn = nn.Sequential(*blocks)

        self.fc = build_fc_head(channels, cfg["fc_hidden_size"], dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.tcn(x.transpose(1, 2))  # (B, C, 150)
        pooled = x.mean(dim=-1)
        logits = self.fc(pooled)
        return logits.squeeze(-1)
