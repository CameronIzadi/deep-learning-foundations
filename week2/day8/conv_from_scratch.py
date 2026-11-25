import torch
import torch.nn.functional as F

def conv2d_single(x, w, P=0, S=1):
    H, W = x.shape
    K = w.shape[0]
    xp = torch.zeros(H + 2*P, W + 2*P)
    xp[P:P+H, P:P+W] = x
    H_out = (((H + 2*P) - K) // S) + 1
    W_out = (((W + 2*P) - K) // S) + 1 
    out = torch.zeros(H_out, W_out)
    for i in range(H_out):
        for j in range(W_out):
            window = xp[i*S:i*S+K, j*S:j*S+K]
            out[i, j] = (window * w).sum()
    return out 

def conv2d_multi(x, w, P=0, S=1):
    C, H, W = x.shape
    K = w.shape[-1]
    xp = torch.zeros(C, H + 2*P, W + 2*P)
    xp[:, P:P+H, P:P+W] = x
    H_out = (((H + 2*P) - K) // S) + 1
    W_out = (((W + 2*P) - K) // S) + 1 
    out = torch.zeros(H_out, W_out)
    for i in range(H_out):
        for j in range(W_out):
            window = xp[:, i*S:i*S+K, j*S:j*S+K]
            out[i, j] = (window * w).sum()
    return out 

def conv2d(x, w, bias, P=0, S=1):
    B, C, H, W = x.shape
    C_out = w.shape[0]
    K = w.shape[-1]
    H_out = (((H + 2*P) - K) // S) + 1
    W_out = (((W + 2*P) - K) // S) + 1 
    out = torch.zeros(B, C_out, H_out, W_out)
    for b in range(B):
        for co in range(C_out):
            out[b, co] = (conv2d_multi(x[b], w[co], P, S)) + bias[co]
    return out

def conv2d_unfold(x, w, bias, P=0, S=1):
    B, C, H, W = x.shape
    C_out = w.shape[0]
    K = w.shape[-1]
    H_out = (((H + 2*P) - K) // S) + 1
    W_out = (((W + 2*P) - K) // S) + 1
    cols = F.unfold(x, kernel_size=K, padding=P, stride=S)
    w_rows = w.reshape(C_out, -1)
    out = w_rows @ cols
    out = out + bias.reshape(1, C_out, 1)
    return out.reshape(B, C_out, H_out, W_out)

def maxpool2d(x, K, S):
    B, C, H, W = x.shape
    H_out = ((H  - K) // S) + 1
    W_out = ((W  - K) // S) + 1
    out = torch.zeros(B, C, H_out, W_out)
    for i in range(H_out):
        for j in range(W_out):
            window = x[:, :, i*S:i*S+K, j*S:j*S+K]
            out[:, :, i, j] = window.amax(dim=(2, 3))
    return out