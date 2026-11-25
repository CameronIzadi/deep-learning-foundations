import torch
from conv_from_scratch import conv2d_single, conv2d, conv2d_unfold, maxpool2d
import torch.nn.functional as F

def test_divide_back():
    x = torch.randn(2, 3, 5, 7)
    ours = (x * 3) / 3
    theirs = x
    assert ours.shape == (2, 3, 5, 7)
    assert torch.allclose(ours, theirs)

def test_single_hand_example():
    x = torch.tensor([[0., 0., 90., 90.],
                     [0., 0., 90., 90.],
                     [0., 0., 90., 90.]])
    w = torch.tensor([[-1., 1.],
                     [-1., 1.]])
    expected = torch.tensor([[0., 180., 0.],
                             [0., 180., 0.]])
    ours = conv2d_single(x, w)
    assert ours.shape == (2, 3)
    assert torch.allclose(ours, expected)

def test_single_matches_torch():
    x = torch.randn(5, 7)
    w = torch.randn(3, 3)
    ours = conv2d_single(x, w)
    # F.conv2d takes input (B, C, H, W) and weight (C_out, C_in, K, K), 
    # so a single 2D grid needs reshape(1, 1, H, W) before it goes in
    theirs = F.conv2d(x.reshape(1, 1, 5, 7), w.reshape(1, 1, 3, 3))
    assert theirs.shape == (1, 1, 3, 5)
    assert torch.allclose(ours, theirs[0, 0], atol=1e-5)

def test_padding_matches_torch():
    x = torch.randn(5, 7)
    w = torch.randn(3, 3)
    for P in [1, 2]:
        ours = conv2d_single(x, w, P)
        theirs = F.conv2d(x.reshape(1, 1, 5, 7), w.reshape(1, 1, 3, 3), padding=P)
        assert ours.shape == theirs[0, 0].shape
        assert torch.allclose(ours, theirs[0, 0], atol=1e-5)

def test_configs_match_torch():
    configs = [
        #H, W, K, P, S, H_out, W_out
        (5, 7, 3, 0, 1, 3, 5),
        (5, 7, 3, 1, 2, 3, 4),
        (8, 6, 2, 0, 2, 4, 3),
        (7, 9, 5, 2, 1, 7, 9),
        (10, 7, 3, 1, 3, 4, 3),
        (9, 11, 4, 1, 2, 4, 5)
    ]
    for H, W, K, P, S, H_out, W_out in configs:
        x = torch.randn(H, W)
        w = torch.randn(K, K)
        ours = conv2d_single(x, w, P, S)
        theirs = F.conv2d(x.reshape(1, 1, H, W), w.reshape(1, 1, K, K), padding=P, stride=S)
        assert ours.shape == (H_out, W_out), f"H={H} W={W} K={K} P={P} S={S}"
        assert torch.allclose(ours, theirs[0, 0], atol=1e-5)

def test_conv2d_matches_torch():
    x = torch.randn(2, 3, 5, 7)
    w = torch.randn(4, 3, 3, 3)
    bias = torch.randn(4)
    ours = conv2d(x, w, bias, 1, 2)
    theirs = F.conv2d(x, w, bias, padding=1, stride=2)
    assert ours.shape == theirs.shape
    assert torch.allclose(ours, theirs, atol=1e-5)

def test_conv2d_unfold_matches_torch():
    x = torch.randn(2, 3, 5, 7)
    w = torch.randn(4, 3, 3, 3)
    bias = torch.randn(4)
    ours = conv2d_unfold(x, w, bias, 1, 2)
    theirs = F.conv2d(x, w, bias, padding=1, stride=2)
    assert ours.shape == theirs.shape
    assert torch.allclose(ours, theirs, atol=1e-5)

def test_maxpool_matches_torch():
    x = torch.randn(2, 3, 9, 11)
    for K, S in [(2, 2), (3, 2), (3, 1)]:
        ours = maxpool2d(x, K, S)
        theirs = F.max_pool2d(x, kernel_size=K, stride=S)
        assert ours.shape == theirs.shape
        assert torch.allclose(ours, theirs)