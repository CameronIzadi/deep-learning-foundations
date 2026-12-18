import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from torchvision import datasets
import time
import wandb
import argparse

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--no_bn", action="store_true")
args = parser.parse_args()

train = datasets.CIFAR10(root='data', train=True, download=True)
X = torch.tensor(train.data)
X = X.permute(0, 3, 1, 2)
X = X.float() / 255
y = torch.tensor(train.targets)

test = datasets.CIFAR10(root='data', train=False, download=True)
X_test = torch.tensor(test.data)
X_test = X_test.permute(0, 3, 1, 2) # CIFAR stored channels last (N, H, W, C) so permute to (B, C, H, W)
X_test = X_test.float() / 255
y_test = torch.tensor(test.targets)

X_train = X[:45000]
y_train = y[:45000]
X_val = X[45000:]
y_val = y[45000:]

mean = X_train.mean(dim=(0, 2, 3)).reshape(1, 3, 1, 1)
std = X_train.std(dim=(0, 2, 3)).reshape(1, 3, 1, 1) # Broadcasting since mean is shape (3,)
#                                                      Lets it line up with (B, C, H, W)

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

train_ds = TensorDataset(X_train, y_train)
val_ds = TensorDataset(X_val, y_val)
test_ds = TensorDataset(X_test, y_test)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

model = nn.Sequential(
    nn.Conv2d(3, 64, 3, padding=1),
    nn.Identity() if args.no_bn else nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(64, 128, 3, padding=1),
    nn.Identity() if args.no_bn else nn.BatchNorm2d(128),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(128, 256, 3, padding=1),
    nn.Identity() if args.no_bn else nn.BatchNorm2d(256),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Flatten(),
    nn.Linear(4096, 10),
)
model.to(device)

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        pred = logits.argmax(dim=1)
        correct += (pred == yb).sum().item()
        total += len(yb)
    return correct / total

opt = torch.optim.Adam(model.parameters(), lr=args.lr)
epochs = 10
best_val = 0.0
wandb.init(project="cifar-day9", name=f"lr{args.lr}_nobn{args.no_bn}",
           config={"lr": 0.001, "epochs": epochs,
                   "batch_size": 128})
start = time.time()
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for xb, yb in train_loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        opt.zero_grad()
        loss.backward()
        total_loss += loss.item()
        opt.step()
    val_acc = evaluate(model, val_loader)
    avg_loss = total_loss / len(train_loader)
    print(epoch, avg_loss, val_acc, time.time() - start)

    wandb.log({
        "train_loss": avg_loss, "val_acc": val_acc,}, 
        step = epoch)

    if val_acc > best_val:
        best_val = val_acc
        torch.save(model.state_dict(), "week2/day9/best.pt")

model.load_state_dict(torch.load("week2/day9/best.pt"))
test_acc = evaluate(model, test_loader)
print(test_acc)
wandb.summary["best_val"] = best_val
wandb.summary["test_acc"] = test_acc
wandb.finish()

# Results (10 epochs, Adam, batch 128, best epoch picked on val, test run once)
# run               best_val   test_acc
# BN, lr 0.001      0.7958     0.7798
# no BN, lr 0.001   0.7780     0.7563
# BN, lr 0.01       0.7722     0.7588
# no BN, lr 0.01    0.4660     0.4618
# test 95% interval: about +/- 0.8 points for the ~0.76-0.78 rows, +/- 1.0 for 0.46
# what it shows: at lr 0.001 BN adds ~2 points; at lr 0.01 BN loses 2 points while
#   no BN collapses by ~29, so BN's main effect is tolerating a large learning rate
# limitations: one seed per row (no run-to-run spread), 10 epochs, no augmentation
