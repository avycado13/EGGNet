"""EGGNet - EEG classification with deep learning."""

from .model import EEGNet
from .config import *
from .trainer import Trainer
from .dataset import EEGDataset

__version__ = "0.1.0"
__all__ = ["EEGNet", "Trainer", "EEGDataset"]
