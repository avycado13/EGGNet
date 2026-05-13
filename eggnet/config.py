"""Configuration constants for EEGNet training and inference."""

# Model architecture
N_CHANNELS = 7
N_CLASSES = 4

# Training hyperparameters
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
WINDOW_SIZE = 500

# Data split
TRAIN_SPLIT = 0.8

# Early stopping
EARLY_STOPPING_PATIENCE = 15
LR_SCHEDULER_PATIENCE = 5
LR_SCHEDULER_FACTOR = 0.5

# Model checkpoints
BEST_MODEL_PATH = "eegnet_best.pth"
FINAL_MODEL_PATH = "eegnet.pth"
