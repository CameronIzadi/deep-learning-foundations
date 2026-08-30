import torch

a = torch.tensor([[100,200,300,400],
                 [500,600,700,800],
                 [900,1000,1100,1200]])

#print(a.stride(), a.storage_offset(), a.is_contiguous())

#b=a.t()
#print(b.stride(), b.is_contiguous(), b.storage_offset())

#c = a[1]
#print(c.shape, c.stride(), c.storage_offset())

# def loss(w):
#    return (w * 2 - 10)**2

#print(f"{loss = } {loss(3.001)}")
#print((loss(3.001)- loss(3.0))/ 0.001)
#print((loss(1.001)- loss(1.0))/ 0.001)

w = torch.tensor(3.0, requires_grad=True)
x = torch.tensor(2.0)
target = torch.tensor(10)

pred = w * x
loss = (pred - target) ** 2
loss.backward()
#print(loss)
#print(w.grad)
#print(pred.grad_fn)
#print(w.grad_fn)

with torch.no_grad():
    pred2 = w * x
print(pred2.grad_fn, pred2.requires_grad)

pred3 = pred.detach()
print(pred3, pred3.grad_fn, pred3.requires_grad)