import csv
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset

LABEL_MAP = {"B": 0, "M": 1, "R": 2, "T": 3}
EEG_CHANNELS = ["LE", "Fz", "Pz", "P3", "PO8", "PO7", "Oz"]


def load_eeg_csv(filepath: Path) -> torch.Tensor:
    """Load a DSI-VR300 CSV and return a (time, 7) tensor of EEG channel data in µV."""
    rows = []
    with open(filepath, newline="") as f:
        reader = csv.reader(f)
        header = None
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            if header is None:
                header = row
                col_indices = [header.index(ch) for ch in EEG_CHANNELS]
                continue
            rows.append([float(row[i]) for i in col_indices])
    return torch.tensor(rows, dtype=torch.float32)


def extract_label(filepath: Path) -> int:
    """Extract label from filename like P001_B_filtered.csv -> 'B' -> 0."""
    parts = filepath.stem.split("_")
    for part in parts:
        if part in LABEL_MAP:
            return LABEL_MAP[part]
    raise ValueError(f"No valid label (B/M/R/T) found in filename: {filepath.name}")


class EEGDataset(Dataset):
    """Loads EEG CSVs from a directory, windows them into fixed-length epochs.

    Args:
        data_dir: Directory containing *_B|M|R|T_*.csv files.
        window_size: Number of samples per epoch (default 500 = ~1.67s at 300Hz).
        stride: Step between windows (default = window_size, no overlap).
    """

    def __init__(
        self,
        data_dir: str | Path,
        window_size: int = 500,
        stride: int | None = None,
    ):
        self.window_size = window_size
        self.stride = stride or (window_size + int(window_size // 2))
        self.epochs: list[torch.Tensor] = []
        self.labels: list[int] = []

        data_dir = Path(data_dir)
        csv_files = sorted(data_dir.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {data_dir}")

        for fp in csv_files:
            try:
                label = extract_label(fp)
            except ValueError:
                continue

            data = load_eeg_csv(fp)  # (time, 7)
            n_samples = data.shape[0]

            for start in range(0, n_samples - window_size + 1, self.stride):
                window = data[start : start + window_size]
                self.epochs.append(window)
                self.labels.append(label)

        if not self.epochs:
            raise ValueError(f"No valid epochs created from files in {data_dir}")

        print(
            f"Loaded {len(self.epochs)} epochs from {len(csv_files)} file(s) "
            f"(window={window_size}, stride={self.stride})"
        )
        dist = Counter(self.labels)

        print(f"Class distribution: {dict(dist)}")

    def __len__(self) -> int:
        return len(self.epochs)

    def __getitem__(self, index: int):
        x = self.epochs[index]
        y = self.labels[index]

        # normalize each channel
        x = (x - x.mean(dim=0)) / (x.std(dim=0) + 1e-6)
        
        # Data augmentation: random jitter & scaling
        if torch.rand(1).item() < 0.5:
            x = x + torch.randn_like(x) * 0.05  # small noise
        if torch.rand(1).item() < 0.5:
            x = x * (0.9 + 0.2 * torch.rand(1).item())  # scale 0.9-1.1

        return x, y
