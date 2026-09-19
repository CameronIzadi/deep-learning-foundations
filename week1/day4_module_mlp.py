import torch
import torch.nn as nn
import torch.nn.functional as F
from data import get_loaders

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        h = torch.relu(self.fc1(x)) #Same thing as relu(xb @ W1 + b1)
        logits = self.fc2(h) # same thing as h @ W2 + b2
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

model = MLP()
train_loader, val_loader, test_loader = get_loaders(64)
#opt = torch.optim.SGD(model.parameters(), lr=0.1)
opt = torch.optim.Adam(model.parameters(), lr=0.001)
for epoch in range(3):
    model.train()
    for xb, yb in train_loader:
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    val_acc = evaluate(model, val_loader)
    print(epoch, loss.item(), val_acc)
test_acc = evaluate(model, test_loader)
print(test_acc)
