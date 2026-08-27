from math import prod
class T:
    def __init__(self, storage, shape, stride, offset=0):
        self.storage = storage
        self.shape = shape
        self.stride = stride
        self.offset = offset

    def __getitem__(self, idx):
        i, j = idx
        return self.storage[self.offset + i * self.stride[0] + j * self.stride[1]]

    def is_contiguous(self):
        return self.stride == contig_strides(self.shape)

    def view(self, new_shape):
        if prod(self.shape) != prod(new_shape):
            raise RuntimeError("view: wrong number of elements")
        if not (self.is_contiguous()):
            raise RuntimeError("view: not contiguous")
        return T(self.storage, new_shape, contig_strides(new_shape), self.offset)

def contig_strides(shape):
    stride = []
    val = 1
    for s in reversed(shape):
        stride.append(val)
        val *= s
    return tuple(stride[::-1])


b = T([100, 200, 300, 400], (3,4), (0,1))
print(b[1,2])
print(b[2,2])
print(b.is_contiguous())

#print(contig_strides((2,3,4)))
#print(contig_strides((3,4)))
#storage = list(range(12))
#x = T(storage, (3,4), (4,1))
#y = x.view((2,6))
#print(y[1,2])
#print(y.shape, y.stride, y.offset)
#print(contig_strides((2,6)))
#print(x.is_contiguous())
#xT = T(storage, (4,3), (1,4))
#xT.view((2,6))
#print(xT.is_contiguous())
#storage[8] = 99
#print(x[2,0])
#print(y[1,2])
        

                