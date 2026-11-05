import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torchvision import datasets
from dataclasses import dataclass, asdict
import argparse
import wandb
torch.manual_seed(0)

@dataclass
class Config:
    lr: float = 0.001
    dropout: float = 0.0
    epochs: int = 3
    weight_decay: float = 0.0
    patience: int = 3
    sched: str = "none"
    resume: bool = False
    crash_after: int = -1

parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--dropout", type=float, default=0.0)
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--weight_decay", type=float, default=0.0)
parser.add_argument("--patience", type=int, default=3)
parser.add_argument("--sched", type=str, default="none")
parser.add_argument("--resume", action="store_true")
parser.add_argument("--crash_after", type=int, default=-1)
args = parser.parse_args()

cfg = Config(
    lr=args.lr, dropout=args.dropout, 
    epochs=args.epochs, weight_decay=args.weight_decay,
    patience=args.patience, sched=args.sched,
    resume=args.resume, crash_after=args.crash_after
             )

wandb.init(project="mnist-day6", config=asdict(cfg), name=f'lr{cfg.lr}_do{cfg.dropout}_{cfg.sched}')

class MNISTDatasets(Dataset):
    def __init__(self, X, y):
        super().__init__()
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]
    

def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb)
            pred = logits.argmax(dim=1)
            correct += (pred == yb).sum().item() 
            total += len(yb)
        return correct / total

train = datasets.MNIST(root='data', train=True, download=True)
X = train.data.float() / 255
X = X.reshape(-1, 784)  # Can use -1 instead. Means whatever makes the total right. 
y = train.targets

X_train = X[:55000] #End at row 55000
y_train = y[:55000]
X_val = X[55000:] # Start at 55000
y_val = y[55000:]

test = datasets.MNIST(root='data', train=False, download=True)
X_test = test.data.float() / 255
X_test = X_test.reshape(-1, 784)
y_test = test.targets

train_ds = MNISTDatasets(X_train, y_train)
val_ds = MNISTDatasets(X_val, y_val)
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
test_ds = MNISTDatasets(X_test, y_test)
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

model = nn.Sequential( #Replaces MLP(nn.Module), when logits = model(xb) needs forward, will look at parent of Sequential
    nn.Linear(784, 128), # Which then looks at nn.Module which has __call__ which will call Sequential's forward
    nn.ReLU(),
    nn.Dropout(p=cfg.dropout),
    nn.Linear(128, 10),
)

opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

if cfg.sched == "step":
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.1)
elif cfg.sched == "cos":
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
else:
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=1)

best_val, bad = 0.0, 0
start_epoch = 0

if cfg.resume:
    ckpt = torch.load("week1/day6/ckpt.pt")
    model.load_state_dict(ckpt["model"])
    opt.load_state_dict(ckpt["opt"])
    sched.load_state_dict(ckpt["sched"])
    best_val = ckpt["best_val"]
    bad = ckpt["bad"]
    start_epoch = ckpt["epoch"] + 1
    torch.set_rng_state(ckpt["rng"])

for epoch in range(start_epoch, cfg.epochs):
    model.train()
    total_loss = 0
    for xb, yb in train_loader:
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        opt.zero_grad()
        loss.backward()
        total_loss += loss.item() # Get loss per epoch instead of batch like before
        opt.step()
    val_acc = evaluate(model, val_loader)
    avg_loss = total_loss / len(train_loader)
    print(epoch, avg_loss, val_acc, sched.get_last_lr()[0])

    wandb.log({
        "train_loss": avg_loss, "val_acc": val_acc, 
        "lr": sched.get_last_lr()[0],}, step=epoch)

    if val_acc > best_val:
        best_val = val_acc
        bad = 0
        torch.save(model.state_dict(), "week1/day6/best.pt")
    else:
        bad += 1
        if bad == cfg.patience:
            break
    sched.step()
    torch.save({
        "model": model.state_dict(), "opt": opt.state_dict(), 
        "sched": sched.state_dict(), "epoch": epoch,
        "best_val": best_val, "bad": bad,
        "rng": torch.get_rng_state(),
        }, "week1/day6/ckpt.pt")
    if epoch == cfg.crash_after:
        break

model.load_state_dict(torch.load("week1/day6/best.pt"))
test_acc = evaluate(model, test_loader)
print(test_acc)
wandb.summary["best_val"] = best_val
wandb.summary["test_acc"] = test_acc
wandb.finish()