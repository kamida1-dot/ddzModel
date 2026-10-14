"""验收测试：训练更新（MSE 回归 + 梯度下降）。

运行（在 ddz/ 目录下）：python -m pytest tests/test_trainer.py -q
说明：Trainer.update 未实现时应为全红。
"""
import math
import random

import torch

from encoding import ACTION_DIM, STATE_DIM
from model import QNet
from train.buffer import Buffer
from train.config import Config
from train.trainer import Trainer


def make_buffer(n, seed=0):
    """造一缓冲区的合成样本（不依赖 collector，方便单独验证 trainer）。"""
    rng = random.Random(seed)
    buf = Buffer(capacity=n + 10, seed=seed)
    buf.add([
        ([rng.random() for _ in range(STATE_DIM)],
         [rng.random() for _ in range(ACTION_DIM)],
         rng.uniform(-1.0, 1.0))
        for _ in range(n)
    ])
    return buf


def make_trainer(n=512, batch_size=64):
    torch.manual_seed(0)
    net = QNet()
    cfg = Config(batch_size=batch_size)
    return Trainer(net, make_buffer(n), cfg, device=torch.device("cpu")), net


def test_update_returns_finite_loss():
    trainer, _ = make_trainer()
    loss = trainer.update()
    assert loss is not None
    assert math.isfinite(loss)


def test_update_changes_parameters():
    trainer, net = make_trainer()
    before = [p.detach().clone() for p in net.parameters()]
    trainer.update()
    after = list(net.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after))


def test_update_computes_gradients():
    trainer, net = make_trainer()
    trainer.update()
    assert all(p.grad is not None for p in net.parameters())


def test_loss_decreases_on_fixed_batch():
    """同一批数据反复更新，loss 应明显下降（证明梯度方向是对的）。"""
    torch.manual_seed(0)
    net = QNet()
    buf = make_buffer(64)
    cfg = Config(batch_size=64, lr=1e-3)
    trainer = Trainer(net, buf, cfg, device=torch.device("cpu"))

    states, actions, targets = buf.sample(64)
    x = torch.cat([states, actions], dim=1)
    target = targets.unsqueeze(1)

    first = None
    for _ in range(300):
        trainer.update()
        with torch.no_grad():
            loss = torch.nn.functional.mse_loss(net(x), target).item()
        if first is None:
            first = loss
    assert loss < first * 0.7                       # 至少降 30%


def test_insufficient_samples_returns_none():
    torch.manual_seed(0)
    net = QNet()
    cfg = Config(batch_size=256)
    trainer = Trainer(net, make_buffer(3), cfg, device=torch.device("cpu"))
    assert trainer.update() is None
