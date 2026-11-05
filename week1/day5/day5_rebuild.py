import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torchvision import datasets
torch.manual_seed(0)

class MNISTDatasets(Dataset):
    def __init__(self, X, y):
        super().__init__()
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]
    

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        logits = self.fc2(h)
        return logits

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

model = MLP()
opt = torch.optim.Adam(model.parameters(), lr=0.001)
for epoch in range(3):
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
    print(epoch, avg_loss, val_acc)
test_acc = evaluate(model, test_loader)
print(test_acc)