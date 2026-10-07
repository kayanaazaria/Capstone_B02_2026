"""Original 1D-CNN + GRU fall detector (moved verbatim from model.py).

Registry name: 1dcnn_gru (default). Input (B, 150, 56) -> logits (B,).
"""
import torch
import torch.nn as nn

from config import MODEL_CONFIG

class CNN1D_GRU_FallDetector(nn.Module):
    def __init__(
        self,
        model_config=MODEL_CONFIG,
    ):
        super().__init__()

        in_channels = model_config["in_channels"]
        conv_channels = model_config["conv_channels"]
        kernel_sizes = model_config["kernel_sizes"]
        pooling = model_config["pooling"]
        gru_hidden_size = model_config["gru_hidden_size"]
        gru_num_layers = model_config["gru_num_layers"]
        dropout_rate = model_config["dropout_rate"]
        fc_hidden_size = model_config["fc_hidden_size"]

        # 1. Feature Extractor (1D-CNN)
        self.conv_block = nn.Sequential(
            nn.Conv1d(
                in_channels,
                conv_channels[0],
                kernel_size=kernel_sizes[0],
                stride=1,
                padding=2,
            ),
            nn.BatchNorm1d(conv_channels[0]),
            nn.ReLU(),
            nn.MaxPool1d(
                kernel_size=pooling[0]
            ),
            nn.Dropout(dropout_rate),

            nn.Conv1d(
                conv_channels[0],
                conv_channels[1],
                kernel_size=kernel_sizes[1],
                stride=1,
                padding=1,
            ),
            nn.BatchNorm1d(conv_channels[1]),
            nn.ReLU(),
            nn.MaxPool1d(
                kernel_size=pooling[1]
            ),
            nn.Dropout(dropout_rate),
        )

        # 2. Sequence Modeling (GRU)
        self.gru = nn.GRU(
            input_size=conv_channels[1],
            hidden_size=gru_hidden_size,
            num_layers=gru_num_layers,
            batch_first=True,
            bidirectional=model_config["bidirectional"],
            dropout=dropout_rate
            if gru_num_layers > 1
            else 0.0,
        )

        # 3. Classifier Fully Connected
        self.fc = nn.Sequential(
            nn.Linear(
                gru_hidden_size,
                fc_hidden_size,
            ),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(
                fc_hidden_size,
                1,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x input shape: (Batch, 150, 56)

        # Transpose to (Batch, 56, 150) for Conv1d
        x = x.transpose(1, 2)

        # Extract features via CNN
        x = self.conv_block(x)

        # Transpose back to (Batch, 37, 128) for GRU
        x = x.transpose(1, 2)

        # Sequence modeling via GRU
        gru_out, _ = self.gru(x)

        # Take the output from the last timestep
        last_timestep = gru_out[:, -1, :]

        # Forward to classifier
        logits = self.fc(last_timestep)

        return logits.squeeze(-1)   