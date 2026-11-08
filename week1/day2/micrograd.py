class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self._prev = set(_children)
        self._op = _op
        self.grad = 0.0
        def _do_nothing():
            pass
        self._backward = _do_nothing

    def __repr__(self): # Reformats Value data from an object to values
        return f"Value(data={self.data})"


    def __add__(self, other):
        out =  Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += 1 * out.grad
            other.grad += 1 * out.grad
        out._backward = _backward
        return out

    def __sub__(self, other):
        out = Value(self.data - other.data, (self, other), '-')
        def _backward():
            self.grad += 1 * out.grad
            other.grad += -1 * out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        out =  Value(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad += other.data * out.grad # If not += and instead = You get Karpathy bug micrograd
            other.grad += self.data * out.grad # ^ This is for unique case where same object is pushed
        out._backward = _backward 
        return out

    def __pow__(self, other):
        out = Value(self.data ** other, (self,), f'**{other}')
        def _backward():
            self.grad += other * self.data ** (other - 1) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo = [] #topological
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for p in v._prev:
                    build_topo(p)
                topo.append(v)
        build_topo(self)

        self.grad = 1.0 #Loss derivative with respect to itself
        for v in reversed(topo):
                v._backward() # _backward means to push slope to parents

w2 = Value(3.0)
x2 = Value(2.0)
target = Value(10.0)

pred2 = w2 * x2
loss = (pred2 - target) ** 2
loss.backward()
print(loss.data, w2.grad, pred2.grad, x2.grad)

#a = Value(2.0)
#b = Value(3.0)
#c = a + b
#x = Value(2.0)
#w = Value(3.0)
#bias = Value(1.0)

#pred = w * x
#out = pred + bias
#out.backward()
#Needs to be in topological order
# out.grad = 1.0 Manual
#out._backward() Manual - push out's slope into pred and bias
#pred._backward() Manual - push pred's slope into w and x = w.grad =+ 2 * 1 = 2, x.grad += 3 *1 = 3
#print(w.grad, x.grad, bias.grad, pred.grad)

#a = Value(3.0)
#f = a * a
#f.backward()
#print(a.grad)

#base = Value(4.0)
#g = base ** 2
#g.backward()
#print(base.grad)   # this is where the 8.0 lives


import torch

tw = torch.tensor(3.0, requires_grad=True)
tx = torch.tensor(2.0)
tt = torch.tensor(10.0)
tloss = (tw * tx - tt) ** 2
tloss.backward()
print("mine:", w2.grad, " torch:", tw.grad.item())
assert w2.grad == tw.grad.item(), "engine disagrees with torch!"
print("PASS")

# Checking hand-done work of forward and backward pass
x  = Value(2.0)
w1 = Value(0.5); b1 = Value(1.0)
w2 = Value(3.0); b2 = Value(-1.0)

h    = w1 * x + b1
pred = w2 * h + b2
loss = (pred - Value(10.0)) ** 2
loss.backward()
print(w1.grad, b1.grad, w2.grad, b2.grad)