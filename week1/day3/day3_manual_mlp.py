import torch
import torch.nn.functional as F
# Linear Regression 
torch.manual_seed(0)
lr = 0.01
lr2 = 0.1

N = 100
x = torch.rand(N) * 10
y_true = 3 * x + 2 + torch.randn(N) * 0.5 # 0.5 being noise

y_cls = (x > 5).float() # turns probabilities into 0/1 predictions

w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
w2 = torch.tensor(0.0, requires_grad=True)
b2 = torch.tensor(0.0, requires_grad=True)

for step in range(200):
    pred = w * x + b
    loss = ((pred - y_true) ** 2).mean()
    #if step % 20 == 0:
        #print(step, loss.item())
    loss.backward()
    
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
        w.grad.zero_()
        b.grad.zero_()
        
#print (w, b)

# Logistic Regression
for step in range(200):
    z = w2 * x + b2
    p = torch.sigmoid(z)
    loss_i = -(y_cls * torch.log(p) + (1-y_cls) * torch.log(1-p))
    loss = loss_i.mean()
    loss.backward()

    with torch.no_grad():
        w2 -= lr2 * w2.grad
        b2 -= lr2 * b2.grad
        w2.grad.zero_()
        b2.grad.zero_()

guess = (p > 0.5).float()
acc = (guess == y_cls).float().mean() # turns true/false into 1/0 averages.

#print(loss.item(), w2, b2)
#print(acc)

# MNIST MLP
from torchvision import datasets
train = datasets.MNIST(root='data', train=True, download=True)
test = datasets.MNIST(root='data', train=False, download=True)
X_train = train.data.float() / 255
y_train = train.targets
X_test = test.data.float() / 255
y_test = test.targets
print(X_train.shape, X_train.dtype, y_train.shape, y_train.dtype)
 
X_train = X_train.reshape(60000, 784)
X_test = X_test.reshape(10000, 784)
print(X_train.shape, X_train[0].shape)

W1 = (torch.randn(784, 128) * 0.01).requires_grad_()
b1 = torch.zeros(128, requires_grad=True)
W2 = (torch.randn(128, 10) * 0.01).requires_grad_()
b2 = torch.zeros(10, requires_grad=True)

xb = X_train[0:64]
h = torch.relu(xb @ W1 + b1)
logits = h @ W2 + b2
#print(logits.shape, logits[0].shape)

yb = y_train[0:64]
loss = F.cross_entropy(logits, yb) #(64,10) and (64,)

lr3 = 0.5
losses = []                         # accumulator, one loss per batch, for the plot
for epoch in range(3):
    for k in range(60000 // 64):
        xb = X_train[k*64:(k+1)*64]          # batch k of X_train, from the Python block
        yb = y_train[k*64:(k+1)*64]    # the same slice of y_train
        if (k == 0 and epoch == 0):
            print(xb.shape)      
        h = torch.relu(xb @ W1 + b1) # layer 1 with relu
        logits = h @ W2 + b2         # layer 2
        loss = F.cross_entropy(logits, yb) # cross-entropy
        losses.append(loss.item())
        loss.backward()
        with torch.no_grad():
            W1 -= lr3 * W1.grad
            W2 -= lr3 * W2.grad
            b1 -= lr3 * b1.grad
            b2 -= lr3 * b2.grad
            W1.grad.zero_()
            W2.grad.zero_()
            b1.grad.zero_()
            b2.grad.zero_()  # update all four knobs, then zero all four grads
    print(epoch, loss.item())

with torch.no_grad():
    logits_test = (torch.relu(X_test @ W1 + b1)) @ W2 + b2
    pred = logits_test.argmax(dim=1)
    test_acc = (pred == y_test).float().mean()
print(test_acc.item())

import matplotlib.pyplot as plt
plt.plot(losses)
plt.xlabel('batch')
plt.ylabel('train loss')
plt.savefig('week1/day3/day3_loss.png')
plt.show()