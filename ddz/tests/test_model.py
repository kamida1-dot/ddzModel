"""验收测试：Q 网络（model.py）。

运行（在 ddz/ 目录下）：python -m pytest tests/test_model.py -q
"""
import torch

from encoding import ACTION_DIM, STATE_DIM
from model import INPUT_DIM, QNet


def test_input_dim():
    assert INPUT_DIM == STATE_DIM + ACTION_DIM   # 445 + 90 = 535


def test_forward_shape():
    net = QNet()
    y = net(torch.randn(8, INPUT_DIM))          # 一批 8 个样本
    assert y.shape == (8, 1)                    # 每个样本 1 个 Q 值


def test_single_sample_and_finite():
    net = QNet()
    y = net(torch.randn(1, INPUT_DIM))
    assert y.shape == (1, 1)
    assert torch.isfinite(y).all()


def test_param_count():
    net = QNet()
    n = sum(p.numel() for p in net.parameters())
    assert 700_000 < n < 900_000                # 约 80.0 万（输入 535 维）


def test_backward_flows():
    net = QNet()
    loss = net(torch.randn(4, INPUT_DIM)).sum()
    loss.backward()                             # 反向传播能跑通（阶段 3 靠它学习）
    assert all(p.grad is not None for p in net.parameters())