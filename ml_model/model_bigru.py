"""1D-CNN + Bidirectional GRU fall detector.

Variant of model.py (CNN-GRU, unidirectional). Identical two conv blocks, but
the GRU reads the sequence in BOTH directions, so each decision sees temporal
context before and after. The classifier head takes the concatenated final
forward state and final backward state (2 * hidden_size).

Kept separate from model.py so the unidirectional baseline and its exporter
stay untouched; this model has its own training (train_bigru.py), NumPy
inference (live_continuous/model_bigru.py) and exporter (export_bigru.py).
"""

import torch
import torch.nn as nn

from config import MODEL_CONFIG


class CNN1D_BiGRU_FallDetector(nn.Module):
    def __init__(self, model_config=MODEL_CONFIG):
        super().__init__()
        in_channels = model_config["in_channels"]
        conv_channels = model_config["conv_channels"]
        kernel_sizes = model_config["kernel_sizes"]
        pooling = model_config["pooling"]
        gru_hidden_size = model_config["gru_hidden_size"]
        gru_num_layers = model_config["gru_num_layers"]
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

        self.gru = nn.GRU(
            input_size=conv_channels[1],
            hidden_size=gru_hidden_size,
            num_layers=gru_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate if gru_num_layers > 1 else 0.0,
        )

        # Bidirectional -> concatenated forward+backward final states = 2*hidden.
        self.fc = nn.Sequential(
            nn.Linear(gru_hidden_size * 2, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(fc_hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)           # (B, C, T)
        x = self.conv_block(x)
        x = x.transpose(1, 2)           # (B, T', C')
        gru_out, _ = self.gru(x)        # (B, T', 2*hidden)
        # Final forward state = last timestep's first `hidden` units;
        # final backward state = first timestep's last `hidden` units.
        h = self.gru.hidden_size
        forward_last = gru_out[:, -1, :h]
        backward_last = gru_out[:, 0, h:]
        combined = torch.cat([forward_last, backward_last], dim=1)
        logits = self.fc(combined)
        return logits.squeeze(-1)
