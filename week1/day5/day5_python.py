import torch.nn as nn

model = nn.Linear(784, 128)

# write below

n_params = sum([p.numel() for p in model.parameters()]) #Counts model params
print(n_params)
