"""1D ResNet fall detector (registry name: resnet1d)."""
import torch
import torch.nn as nn

from config import MODEL_CONFIGS
from models.common import build_fc_head


class BasicBlock1d(nn.Module):
    """conv3-BN-ReLU-conv3-BN + shortcut, then ReLU."""

    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU()

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class ResNet1D_FallDetector(nn.Module):
    """Stem conv -> 3 residual stages -> global average pool -> fc.

    Input (B, 150, 56) -> logits (B,).
    Readout: AdaptiveAvgPool1d(1) over time.
    """

    def __init__(self, model_config=None):
        super().__init__()
        cfg = model_config if model_config is not None else MODEL_CONFIGS["resnet1d"]

        stem = cfg["stem_channels"]
        k = cfg["stem_kernel_size"]
        dropout_rate = cfg["dropout_rate"]

        self.stem = nn.Sequential(
            nn.Conv1d(cfg["in_channels"], stem, k, padding=k // 2, bias=False),
            nn.BatchNorm1d(stem),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

        blocks = []
        prev = stem
        for i, ch in enumerate(cfg["stage_channels"]):
            blocks.append(BasicBlock1d(prev, ch, stride=1 if i == 0 else 2))
            prev = ch
        self.stages = nn.Sequential(*blocks)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = build_fc_head(prev, cfg["fc_hidden_size"], dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stages(self.stem(x.transpose(1, 2)))
        pooled = self.dropout(self.pool(x).squeeze(-1))
        logits = self.fc(pooled)
        return logits.squeeze(-1)
