"""验收测试：自博弈采集（含回报折算的正确性、对手池）。

运行（在 ddz/ 目录下）：python -m pytest tests/test_collector.py -q
"""
import random

import torch
import pytest

from agents.ai_agent import AIAgent
from encoding import ACTION_DIM, STATE_DIM
from env.game import Game
from model import QNet
from train.collector import OpponentPool, collect_episode

GAMMA = 0.99


def make_net():
    torch.manual_seed(0)
    return QNet()


def test_episode_produces_samples():
    net = make_net()
    samples = collect_episode(net, torch.device("cpu"), 0.0, GAMMA, seed=0)
    assert len(samples) > 20                        # 一局至少几十步
    for s_vec, a_vec, g in samples:
        assert len(s_vec) == STATE_DIM
        assert len(a_vec) == ACTION_DIM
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


# ============ 对手池 ============

def test_pool_keeps_only_latest_snapshots():
    """池子按容量淘汰：存了 1.0/2.0/3.0 三份、容量 2 → 只剩后两份。"""
    key = "net.0.weight"
    net = make_net()
    pool = OpponentPool(capacity=2)
    for value in (1.0, 2.0, 3.0):
        with torch.no_grad():
            net.state_dict()[key].fill_(value)
        pool.snapshot(net)
    assert len(pool) == 2

    rng = random.Random(0)
    kept = sorted({pool.sample(rng)[0][key].flatten()[0].item() for _ in range(30)})
    assert kept == [2.0, 3.0]                       # 快照是拷出来的，之后改 net 也不会变


def test_pool_remembers_snapshot_epsilon():
    """快照必须连"它那一刻的 ε"一起冻住 —— 否则"固定靶"会跟着全局 ε 漂。"""
    net = make_net()
    pool = OpponentPool(capacity=4)
    pool.snapshot(net, 0.15)
    pool.snapshot(net, 0.02)

    rng = random.Random(0)
    seen = {round(pool.sample(rng)[1], 4) for _ in range(40)}
    assert seen == {0.15, 0.02}                     # 两份各带自己的 ε，互不串味

    state, eps = pool.sample(rng)
    assert isinstance(state, dict) and state       # 仍然返回可直接 load 的 state_dict
    assert eps in (0.15, 0.02)


def test_empty_pool_sample_returns_none_pair():
    """池子为空时 sample 必须返回 (None, None)，调用侧才能安全退化。"""
    assert OpponentPool().sample(random.Random(0)) == (None, None)


def test_opponent_epsilon_actually_used():
    """快照记录的 ε 必须**真被用到**：同一 seed 下 ε=0 与 ε=0.5 的对手局必须不同。"""
    net = make_net()
    probe = QNet()
    with torch.no_grad():
        for p in probe.parameters():
            p.zero_()                               # 全 0 网络：贪心时所有候选同分

    pool_a = OpponentPool()
    pool_a.snapshot(probe, 0.0)
    pool_b = OpponentPool()
    pool_b.snapshot(probe, 0.5)

    a = collect_episode(net, torch.device("cpu"), 0.0, GAMMA, seed=31,
                        pool=pool_a, opponent_prob=1.0)
    b = collect_episode(net, torch.device("cpu"), 0.0, GAMMA, seed=31,
                        pool=pool_b, opponent_prob=1.0)
    assert [x[1] for x in a] != [x[1] for x in b]   # 对手的 ε 真改了行牌


def test_episode_with_opponent_pool_is_valid():
    """对手局同样要满足：样本维度对、回报是精确的 γ 幂。"""
    net = make_net()
    pool = OpponentPool(capacity=4)
    pool.snapshot(net)
    samples = collect_episode(net, torch.device("cpu"), 0.0, GAMMA, seed=13,
                              pool=pool, opponent_prob=1.0)
    n = len(samples)
    assert n > 20
    for i, (s_vec, a_vec, g) in enumerate(samples):
        assert len(s_vec) == STATE_DIM
        assert len(a_vec) == ACTION_DIM
        assert abs(g) == pytest.approx(GAMMA ** (n - 1 - i))


def test_empty_pool_falls_back_to_selfplay():
    """池子还没攒出快照时，行为必须与纯自博弈逐位一致（不能有额外随机性）。"""
    net = make_net()
    with_pool = collect_episode(net, torch.device("cpu"), 0.0, GAMMA, seed=3,
                                pool=OpponentPool(), opponent_prob=1.0)
    plain = collect_episode(net, torch.device("cpu"), 0.0, GAMMA, seed=3)
    assert with_pool == plain


def test_pool_snapshot_really_sits_in_seat():
    """池里的快照真被派上场：对手换成"全 0 网络"，牌局就不可能和纯自博弈一样。"""
    net = make_net()
    dummy = QNet()
    with torch.no_grad():
        for p in dummy.parameters():
            p.zero_()                               # 全 0 网络：所有候选同分 → 永远选第一个动作
    pool = OpponentPool()
    pool.snapshot(dummy)

    plain_actions = [a for _, a, _ in
                     collect_episode(net, torch.device("cpu"), 0.0, GAMMA, seed=21)]
    pool_actions = [a for _, a, _ in
                    collect_episode(net, torch.device("cpu"), 0.0, GAMMA, seed=21,
                                    pool=pool, opponent_prob=1.0)]
    assert pool_actions != plain_actions
