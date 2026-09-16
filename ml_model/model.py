import torch
import torch.nn as nn


class CNN1D_GRU_FallDetector(nn.Module):
    def __init__(
        self,
        in_channels: int = 56,
        conv_filters: int = 64,
        gru_hidden_size: int = 64,
        gru_num_layers: int = 1,
        dropout_rate: float = 0.3,
    ):
        super().__init__()

        # 1. Feature Extractor (1D-CNN)
        self.conv_block = nn.Sequential(
            nn.Conv1d(
                in_channels, conv_filters, kernel_size=5, stride=1, padding=2
            ),
            nn.BatchNorm1d(conv_filters),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout_rate),
            nn.Conv1d(
                conv_filters,
                conv_filters * 2,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm1d(conv_filters * 2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout_rate),
        )

        # 2. Sequence Modeling (GRU)
        self.gru = nn.GRU(
            input_size=conv_filters * 2,
            hidden_size=gru_hidden_size,
            num_layers=gru_num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout_rate if gru_num_layers > 1 else 0.0,
        )

        # 3. Classifier Fully Connected
        self.fc = nn.Sequential(
            nn.Linear(gru_hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, 1),  # Single binary output logit
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x input shape: (Batch, 150, 56)

        # Transpose to (Batch, 56, 150) for Conv1d
        x = x.transpose(1, 2)

        # Extract features via CNN
        x = self.conv_block(x)  # Shape: (Batch, 128, 37)

        # Transpose back to (Batch, 37, 128) for GRU
        x = x.transpose(1, 2)

        # Sequence modeling via GRU
        gru_out, _ = self.gru(x)  # Shape: (Batch, 37, hidden_size)

        # Take the output from the last timestep
        last_timestep = gru_out[:, -1, :]  # Shape: (Batch, hidden_size)

        # Forward to classifier
        logits = self.fc(last_timestep)  # Shape: (Batch, 1)
        return logits.squeeze(-1)  # Shape: (Batch,)


if __name__ == "__main__":
    # Test model instantiation and random data flow
    dummy_input = torch.randn(32, 150, 56)
    model = CNN1D_GRU_FallDetector()
    output = model(dummy_input)

    print("--- MODEL ARCHITECTURE TEST ---")
    print(f"Input Shape  : {dummy_input.shape}")
    print(f"Output Shape : {output.shape}")
    print(
        f"Total Model Parameters : "
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,} parameters"
    )