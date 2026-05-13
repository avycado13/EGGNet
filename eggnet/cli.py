"""Command-line interface for EGGNet."""

import sys
import argparse
import torch
from torch.utils.data import DataLoader, random_split

from .model import EEGNet
from .config import (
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
from .trainer import Trainer
from .dataset import EEGDataset, load_eeg_csv, LABEL_MAP


def train_command(args):
    """Train the model."""
    data_dir = args.data_dir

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


def infer_command(args):
    """Run inference on a CSV file."""
    csv_file = args.csv_file

    # Invert label mapping
    inv_labels = {v: k for k, v in LABEL_MAP.items()}

    # Load model
    model = EEGNet()
    model.load_state_dict(torch.load(FINAL_MODEL_PATH, map_location="cpu"))
    model.eval()

    # Load and prepare data
    data = load_eeg_csv(csv_file)  # (time, 7)
    windows = data.unfold(0, WINDOW_SIZE, WINDOW_SIZE).permute(0, 2, 1)
    # (N, window, 7)

    # Inference
    with torch.no_grad():
        logits = model(windows)
        preds = logits.argmax(1)

    # Per-window predictions
    print("Per-window predictions:", [inv_labels[p.item()] for p in preds])
    # Majority vote
    print("File label:", inv_labels[preds.mode().values.item()])


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="eggnet",
        description="EEGNet - EEG classification with deep learning",
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument("data_dir", help="Directory containing training CSV files")
    train_parser.set_defaults(func=train_command)

    # Infer command
    infer_parser = subparsers.add_parser("infer", help="Run inference on a CSV file")
    infer_parser.add_argument("csv_file", help="CSV file to classify")
    infer_parser.set_defaults(func=infer_command)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
