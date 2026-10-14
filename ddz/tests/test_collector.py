"""验收测试：自博弈采集（含回报折算的正确性）。

运行（在 ddz/ 目录下）：python -m pytest tests/test_collector.py -q
说明：collect_episode 未实现时应为全红。
"""
import torch
import pytest

from agents.ai_agent import AIAgent
from env.game import Game
from model import QNet
from train.collector import collect_episode

GAMMA = 0.99


def make_net():
    torch.manual_seed(0)
    return QNet()


def test_episode_produces_samples():
    net = make_net()
    samples = collect_episode(net, torch.device("cpu"), 0.0, GAMMA, seed=0)
    assert len(samples) > 20                        # 一局至少几十步
    for s_vec, a_vec, g in samples:
        assert len(s_vec) == 169
        assert len(a_vec) == 30
        assert isinstance(g, float)


def test_returns_are_gamma_powers():
    """核心数学：|G_i| 必须精确等于 γ^(N-1-i)（因为 |z| = 1）。"""
    net = make_net()
    samples = collect_episode(net, torch.device("cpu"), 0.0, GAMMA, seed=3)
    n = len(samples)
    for i, (_, _, g) in enumerate(samples):
        assert abs(g) == pytest.approx(GAMMA ** (n - 1 - i))


def test_last_sample_is_undiscounted():
    """时间顺序最后一条对应终局那一步，不打折 → 绝对值必须是 1.0。"""
    net = make_net()
    samples = collect_episode(net, torch.device("cpu"), 0.0, GAMMA, seed=5)
    assert abs(samples[-1][2]) == pytest.approx(1.0)


def test_playback_sign_and_length():
    """ε=0 时策略是确定的：用同样 seed 重放，核对样本数与回报符号。

    这是最强的检查 —— 回报符号必须等于「该步玩家自己」的终局得分。
    符号搞反（比如给农民喂地主的 +1）是这类项目最致命的 bug。
    """
    net = make_net()
    device = torch.device("cpu")
    samples = collect_episode(net, device, 0.0, GAMMA, seed=7)

    game = Game(seed=7)
    agent = AIAgent(net, device=device, epsilon=0.0, seed=7)
    players = []
    while not game.is_over():
        players.append(game.current_player())
        game.step(agent.choose(game))
    z = game.payoffs()

    assert len(samples) == len(players)
    for i, (_, _, g) in enumerate(samples):
        assert (g > 0) == (z[players[i]] > 0)


def test_collection_does_not_train():
    """采集是纯推理：不应改动网络参数，也不该留下梯度。"""
    net = make_net()
    before = [p.detach().clone() for p in net.parameters()]
    collect_episode(net, torch.device("cpu"), 0.1, GAMMA, seed=11)
    after = list(net.parameters())
    assert all(torch.equal(b, a) for b, a in zip(before, after))
    assert all(p.grad is None for p in after)
