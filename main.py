import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from dataset import EEGDataset

DATA_DIR = "."
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3
WINDOW_SIZE = 500
TRAIN_SPLIT = 0.8


class EEGNet(nn.Module):
    def __init__(self, n_channels=7, n_classes=4):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels=n_channels,
            out_channels=32,
            kernel_size=64,
            padding=32,
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(32, n_classes)

    def forward(self, x):
        # x: (batch, time, channels)
        x = x.permute(0, 2, 1)
        x = torch.relu(self.conv1(x))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


def main():
    device = (
        torch.accelerator.current_accelerator().type
        if torch.accelerator.is_available()
        else "cpu"
    )
    print(f"Using {device} device")

    dataset = EEGDataset(DATA_DIR, window_size=WINDOW_SIZE)

    n_train = int(len(dataset) * TRAIN_SPLIT)
    n_val = len(dataset) - n_train
    train_set, val_set = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)

    model = EEGNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = criterion(pred, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x.size(0)
            train_correct += (pred.argmax(1) == y).sum().item()
            train_total += x.size(0)

        # Validate
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                loss = criterion(pred, y)

                val_loss += loss.item() * x.size(0)
                val_correct += (pred.argmax(1) == y).sum().item()
                val_total += x.size(0)

        print(
            f"Epoch {epoch:>2}/{EPOCHS} | "
            f"Train Loss: {train_loss / train_total:.4f} Acc: {train_correct / train_total:.2%} | "
            f"Val Loss: {val_loss / val_total:.4f} Acc: {val_correct / val_total:.2%}"
        )

    torch.save(model.state_dict(), "eegnet.pth")
    print("Model saved to eegnet.pth")


if __name__ == "__main__":
    main()
