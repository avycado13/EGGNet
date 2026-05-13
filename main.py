"""Train EEGNet model on EEG data."""

import sys
import torch
from torch.utils.data import DataLoader, random_split

from eggnet import EEGNet
from eggnet.config import (
    BATCH_SIZE,
    EPOCHS,
    EARLY_STOPPING_PATIENCE,
    LR_SCHEDULER_PATIENCE,
    LR_SCHEDULER_FACTOR,
    BEST_MODEL_PATH,
    FINAL_MODEL_PATH,
    TRAIN_SPLIT,
    WINDOW_SIZE,
)
from eggnet.trainer import Trainer
from eggnet.dataset import EEGDataset


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <data_dir>")
        sys.exit(1)

    data_dir = sys.argv[1]

    # Device setup
    device = (
        torch.accelerator.current_accelerator().type
        if torch.accelerator.is_available()
        else "cpu"
    )
    print(f"Using {device} device")

    # Load dataset
    dataset = EEGDataset(data_dir, window_size=WINDOW_SIZE)

    # Split into train/val
    n_train = int(len(dataset) * TRAIN_SPLIT)
    n_val = len(dataset) - n_train
    train_set, val_set = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)

    # Initialize model and trainer
    model = EEGNet()
    trainer = Trainer(model, device)

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        trainer.optimizer,
        patience=LR_SCHEDULER_PATIENCE,
        factor=LR_SCHEDULER_FACTOR,
    )

    best_val_acc = 0.0
    patience_counter = 0

    # Training loop
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = trainer.train_epoch(train_loader)
        val_loss, val_acc = trainer.validate(val_loader)

        scheduler.step(val_loss)

        # Checkpoint best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            trainer.save_checkpoint(BEST_MODEL_PATH)
            patience_counter = 0
        else:
            patience_counter += 1

        print(
            f"Epoch {epoch:>2}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2%} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2%} | "
            f"LR: {trainer.get_learning_rate():.2e}"
        )

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

    # Save final model
    trainer.save_checkpoint(FINAL_MODEL_PATH)
    print(f"Model saved to {FINAL_MODEL_PATH}")


if __name__ == "__main__":
    main()
