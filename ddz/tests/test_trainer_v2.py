"""v2 训练器 / 缓冲区验收。

运行（在 ddz/ 目录下）：python -m pytest tests/test_trainer_v2.py -q
"""
import torch

from encoding_v2 import FRAME_DIM, STATIC_DIM
from encoding import ACTION_DIM
from model_v2 import LSTMQNet
from train.buffer_v2 import SeqBuffer
from train.collector_v2 import collect_episode_lstm
from train.config import ConfigV2
from train.trainer_v2 import SeqTrainer

GAMMA = 0.99


def make_net():
    torch.manual_seed(0)
    net = LSTMQNet(hidden=32, lstm_hidden=16)
    net.eval()
    return net


def make_buffer(net, episodes=2):
    buffer = SeqBuffer(10_000, seed=0)
    for seed in range(episodes):
        buffer.add(collect_episode_lstm(net, torch.device("cpu"), 0.0, GAMMA, seed=seed))
    return buffer


def make_cfg(**over):
    cfg = ConfigV2()
    cfg.hidden, cfg.lstm_hidden = 32, 16
    cfg.batch_size = 8
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def test_sample_pads_and_masks():
    """变长序列补齐成 [B, T, 93]：T = 批内最长，每行前端是有效帧、后面 mask = 0。"""
    net = make_net()
    buffer = make_buffer(net)
    n = len(buffer)
    static, frames, mask, actions, targets = buffer.sample(n, torch.device("cpu"))
    assert n == static.shape[0]                      # 取满 = 全取，结果确定（不靠随机）
    assert static.shape[1] == STATIC_DIM
    assert actions.shape == (n, ACTION_DIM)
    assert targets.shape == (n,)
    assert frames.shape == (n, frames.shape[1], FRAME_DIM)
    assert mask.shape == frames.shape[:2]

    lengths = [int(mask[i].sum()) for i in range(n)]
    assert min(lengths) == 0                          # 开局第一步：历史为空，整行 mask 全 0
    for i in range(n):                                # 每行必须是 "前 n 个 1、后面全 0"
        assert bool(mask[i, :lengths[i]].all())
        assert not bool(mask[i, lengths[i]:].any())


def test_update_changes_params():
    net = make_net()
    buffer = make_buffer(net)
    trainer = SeqTrainer(net, buffer, make_cfg(), device=torch.device("cpu"))
    before = [p.detach().clone() for p in net.parameters()]
    loss = trainer.update()
    assert isinstance(loss, float)
    assert any(not torch.equal(b, a) for b, a in zip(before, net.parameters()))


def test_insufficient_samples_returns_none():
    net = make_net()
    buffer = make_buffer(net, episodes=1)
    trainer = SeqTrainer(net, buffer, make_cfg(batch_size=10_000), device=torch.device("cpu"))
    assert trainer.update() is None


def test_optimizer_state_persists_across_updates():
    """优化器只在 __init__ 建一次：Adam 的 step 计数必须持续累加（动量不清零）。

    注意 .item()：state["step"] 是张量，optimizer 是**原地**自增的，
    不立刻取值的话前后两次读到的会是同一个张量对象。
    """
    net = make_net()
    buffer = make_buffer(net)
    trainer = SeqTrainer(net, buffer, make_cfg(), device=torch.device("cpu"))
    trainer.update()
    step1 = next(iter(trainer.optimizer.state.values()))["step"].item()
    trainer.update()
    step2 = next(iter(trainer.optimizer.state.values()))["step"].item()
    assert step2 > step1
