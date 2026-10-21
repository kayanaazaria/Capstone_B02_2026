"""1D-CNN fall detector WITHOUT the GRU (pure CNN baseline).

Companion to model.py (CNN-GRU). Same two 1D-conv blocks (64 then 128 channels,
BatchNorm + ReLU + MaxPool + Dropout), but instead of feeding the temporal
sequence into a GRU, it global-average-pools over time and classifies with the
same 32-unit head. This isolates the GRU's contribution: identical convolutional
feature extractor, no recurrence.

Global average pooling over the time axis (rather than flatten) keeps the head
small and the architecture length-robust, and makes the pure-NumPy deployment
forward pass simple and exact.
"""

import torch
import torch.nn as nn

from config import MODEL_CONFIG


class CNN1D_FallDetector(nn.Module):
    def __init__(self, model_config=MODEL_CONFIG):
        super().__init__()
        in_channels = model_config["in_channels"]
        conv_channels = model_config["conv_channels"]
        kernel_sizes = model_config["kernel_sizes"]
        pooling = model_config["pooling"]
        fc_hidden_size = model_config["fc_hidden_size"]
        dropout_rate = model_config["dropout_rate"]

        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels, conv_channels[0], kernel_size=kernel_sizes[0],
                      stride=1, padding=2),
            nn.BatchNorm1d(conv_channels[0]),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=pooling[0]),
            nn.Dropout(dropout_rate),

            nn.Conv1d(conv_channels[0], conv_channels[1], kernel_size=kernel_sizes[1],
                      stride=1, padding=1),
            nn.BatchNorm1d(conv_channels[1]),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=pooling[1]),
            nn.Dropout(dropout_rate),
        )

        # No GRU. Global average pool over time -> (B, conv_channels[1]).
        self.fc = nn.Sequential(
            nn.Linear(conv_channels[1], fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(fc_hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (Batch, Timesteps, Channels) -> (Batch, Channels, Timesteps)
        x = x.transpose(1, 2)
        x = self.conv_block(x)          # (B, 128, T')
        x = x.mean(dim=2)               # global average pool over time -> (B, 128)
        logits = self.fc(x)
        return logits.squeeze(-1)
