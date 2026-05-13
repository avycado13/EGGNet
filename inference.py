"""Inference script for EEGNet model."""

import sys
import torch
from eggnet import EEGNet
from eggnet.config import WINDOW_SIZE, FINAL_MODEL_PATH
from eggnet.dataset import load_eeg_csv, LABEL_MAP


def main():
    if len(sys.argv) < 2:
        print("Usage: python inference.py <csv_file>")
        sys.exit(1)

    # Invert label mapping
    inv_labels = {v: k for k, v in LABEL_MAP.items()}

    # Load model
    model = EEGNet()
    model.load_state_dict(torch.load(FINAL_MODEL_PATH, map_location="cpu"))
    model.eval()

    # Load and prepare data
    data = load_eeg_csv(sys.argv[1])  # (time, 7)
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


if __name__ == "__main__":
    main()
