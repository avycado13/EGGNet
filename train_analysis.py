import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset import EEGDataset
import sys
import json
from pathlib import Path
from datetime import datetime

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data/"
BATCH_SIZE = 32
EPOCHS = 100
LR = 1e-3
WINDOW_SIZE = 500
TRAIN_SPLIT = 0.8
NUM_RUNS = 5


class EEGNet(nn.Module):
    def __init__(self, n_channels=7, n_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, 32, 7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 7, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.net(x).squeeze(-1)
        return self.fc(x)


def train_one_epoch(model, train_loader, criterion, optimizer, device):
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
    
    return train_loss / train_total, train_correct / train_total


def validate(model, val_loader, criterion, device):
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
    
    return val_loss / val_total, val_correct / val_total


def train_run(run_num, device):
    """Single training run - returns dict of metrics"""
    dataset = EEGDataset(DATA_DIR, window_size=WINDOW_SIZE)
    
    n_train = int(len(dataset) * TRAIN_SPLIT)
    n_val = len(dataset) - n_train
    train_set, val_set = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)

    model = EEGNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )

    best_val_acc = 0.0
    patience_counter = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    
    print(f"\n{'='*60}")
    print(f"RUN {run_num}/{NUM_RUNS}")
    print(f"{'='*60}")

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        
        scheduler.step(val_loss)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d} | "
                f"TL: {train_loss:.4f} TA: {train_acc:.2%} | "
                f"VL: {val_loss:.4f} VA: {val_acc:.2%} | "
                f"Gap: {train_acc - val_acc:.2%}"
            )

        if patience_counter >= 15:
            print(f"Early stop at epoch {epoch}")
            break

    return {
        "run": run_num,
        "final_epoch": epoch,
        "best_val_acc": best_val_acc,
        "final_train_acc": history["train_acc"][-1],
        "final_val_acc": history["val_acc"][-1],
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "overfit_gap": history["train_acc"][-1] - history["val_acc"][-1],
        "history": history,
    }


def analyze_runs(results):
    """Analyze patterns across multiple runs"""
    print(f"\n{'='*60}")
    print("ANALYSIS SUMMARY")
    print(f"{'='*60}\n")

    accs = [r["best_val_acc"] for r in results]
    gaps = [r["overfit_gap"] for r in results]

    print(f"Val Accuracy:  {min(accs):.2%} → {max(accs):.2%}  (avg: {sum(accs)/len(accs):.2%})")
    print(f"Overfit Gap:   {min(gaps):.2%} → {max(gaps):.2%}  (avg: {sum(gaps)/len(gaps):.2%})")
    
    avg_gap = sum(gaps) / len(gaps)
    
    print("\nDiagnosis:")
    if avg_gap > 0.15:
        print("  ⚠️  OVERFITTING: Large train-val gap")
        print("     → Increase dropout (0.3 → 0.5)")
        print("     → More data augmentation")
        print("     → Reduce model size")
    elif avg_gap < 0.02:
        print("  ⚠️  UNDERFITTING: Train ≈ Val (no learning)")
        print("     → Increase model capacity")
        print("     → Reduce dropout")
        print("     → Lower learning rate")
    else:
        print("  ✓ Good fit (train slightly better than val)")
    
    if sum(accs) / len(accs) < 0.75:
        print("\n  ⚠️  LOW ACCURACY: Model struggling")
        print("     → Check data quality")
        print("     → Try different architecture")
        print("     → Need more training data")
    elif sum(accs) / len(accs) > 0.85:
        print("\n  ✓ Good accuracy")
    
    print("\nPer-run breakdown:")
    for r in results:
        status = "✓" if r["best_val_acc"] > 0.80 else "✗" if r["best_val_acc"] < 0.75 else "~"
        print(
            f"  {status} Run {r['run']}: VA={r['best_val_acc']:.2%} "
            f"(gap={r['overfit_gap']:.2%}, epoch={r['final_epoch']})"
        )


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device\n")

    results = []
    for i in range(1, NUM_RUNS + 1):
        result = train_run(i, device)
        results.append(result)

    analyze_runs(results)
    
    # Save results
    output_file = f"training_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")
