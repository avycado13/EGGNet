"""EEGNet model architecture."""

import torch
import torch.nn as nn


class EEGNet(nn.Module):
    """Convolutional neural network for EEG classification.

    Architecture:
    - 3 Conv1d blocks with BatchNorm, ReLU, Dropout, and MaxPool
    - Final adaptive average pooling
    - Linear classifier head

    Args:
        n_channels: Number of input channels (default: 7 for DSI-VR300)
        n_classes: Number of output classes (default: 4 for B/M/R/T)
    """

    def __init__(self, n_channels: int = 7, n_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, 32, 7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.7),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 7, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, time, channels)

        Returns:
            Logits of shape (batch, n_classes)
        """
        # x: (batch, time, channels)
        x = x.permute(0, 2, 1)
        x = self.net(x).squeeze(-1)
        return self.fc(x)
