"""Training loop for EEGNet."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Tuple


class Trainer:
    """Handles training and validation of EEGNet model."""

    def __init__(
        self,
        model: nn.Module,
        device: str,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
    ):
        """Initialize trainer.
        
        Args:
            model: EEGNet model instance
            device: 'cpu' or 'cuda'
            learning_rate: Adam learning rate
            weight_decay: L2 regularization
        """
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """Run one training epoch.
        
        Returns:
            (avg_loss, accuracy)
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x, y = x.to(self.device), y.to(self.device)

            self.optimizer.zero_grad()
            pred = self.model(x)
            loss = self.criterion(pred, y)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * x.size(0)
            correct += (pred.argmax(1) == y).sum().item()
            total += x.size(0)

        return total_loss / total, correct / total

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """Run validation.
        
        Returns:
            (avg_loss, accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in val_loader:
            x, y = x.to(self.device), y.to(self.device)
            pred = self.model(x)
            loss = self.criterion(pred, y)

            total_loss += loss.item() * x.size(0)
            correct += (pred.argmax(1) == y).sum().item()
            total += x.size(0)

        return total_loss / total, correct / total

    def save_checkpoint(self, path: str) -> None:
        """Save model weights."""
        torch.save(self.model.state_dict(), path)

    def get_learning_rate(self) -> float:
        """Get current learning rate."""
        return self.optimizer.param_groups[0]["lr"]
