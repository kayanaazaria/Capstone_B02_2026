"""Shared building blocks for the model variants.

The original 1dcnn_gru model does NOT use these helpers so it stays
identical to the pre-refactor model.py.
"""
import torch
import torch.nn as nn


def build_cnn_frontend(cfg):
    """Same layer layout as the baseline conv_block.

    Input (B, in_channels, T) -> (B, conv_channels[-1], T // 4) for the
    default two pooling-by-2 stages (150 -> 75 -> 37).
    """
    in_channels = cfg["in_channels"]
    conv_channels = cfg["conv_channels"]
    kernel_sizes = cfg["kernel_sizes"]
    pooling = cfg["pooling"]
    dropout_rate = cfg["dropout_rate"]

    layers = []
    prev = in_channels
    for out_ch, k, p in zip(conv_channels, kernel_sizes, pooling):
        layers += [
            nn.Conv1d(prev, out_ch, kernel_size=k, stride=1, padding=k // 2),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=p),
            nn.Dropout(dropout_rate),
        ]
        prev = out_ch

    return nn.Sequential(*layers)


def build_fc_head(in_features, fc_hidden_size, dropout_rate):
    """Linear -> ReLU -> Dropout -> Linear(., 1), as in the baseline."""
    return nn.Sequential(
        nn.Linear(in_features, fc_hidden_size),
        nn.ReLU(),
        nn.Dropout(dropout_rate),
        nn.Linear(fc_hidden_size, 1),
    )


class AttentionPooling(nn.Module):
    """Additive attention pooling over time.

    Input (B, T, dim) -> (B, dim).
    """

    def __init__(self, dim, hidden):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(x), dim=1)  # (B, T, 1)
        return (weights * x).sum(dim=1)


def bidirectional_last_hidden(h_n: torch.Tensor) -> torch.Tensor:
    """Concatenate last layer's forward and backward final states.

    h_n: (num_layers * 2, B, H) -> (B, 2H). Equivalent to
    cat(out[:, -1, :H], out[:, 0, H:]) of the top layer.
    """
    return torch.cat([h_n[-2], h_n[-1]], dim=-1)
