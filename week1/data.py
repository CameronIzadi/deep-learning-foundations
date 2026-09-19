import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torch.utils.data import Dataset

class MNISTDataset(Dataset):
    def __init__(self, X, y):
        super().__init__()
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]

def get_loaders(batch_size):
    train = datasets.MNIST(root='data', train=True, download=True)
    X = train.data.float() / 255
    X = X.reshape(60000, 784)
    y = train.targets
    X_train = X[:55000]
    y_train = y[:55000]
    X_val = X[55000:]
    y_val = y[55000:]
    train_ds = MNISTDataset(X_train, y_train)
    val_ds = MNISTDataset(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
