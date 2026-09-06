import torch

X = torch.arange(100, 1300, 100).reshape(6,2)

print(X[2:4], X[::2].shape, X[1].shape, X[1:2].shape)

for k in range(3):
    print(X[k*2:(k+1)*2]) # X[k*B:(k+1)*B] is batch k of size B.