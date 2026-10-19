"""v2 采集验收：样本结构、γ 幂、序列长度 == 步序、对手池、采集不改参数。

运行（在 ddz/ 目录下）：python -m pytest tests/test_collector_v2.py -q
"""
import math

import numpy as np
import pytest
import torch

from agents.lstm_agent import LSTMAgent
from encoding import ACTION_DIM
from encoding_v2 import OPP_AT, SEQ_STEP_DIM, STATIC_DIM
from env.game import Game
from model_v2 import LSTMQNet
from train.collector import OpponentPool
from train.collector_v2 import collect_episode_lstm, lambda_targets

GAMMA = 0.99


def make_net(hidden=32, lstm_hidden=16):
    torch.manual_seed(0)
    net = LSTMQNet(hidden=hidden, lstm_hidden=lstm_hidden)
    net.eval()
    return net


def test_sample_shape_and_seq_lengths():
    """第 i 条样本的历史长度必须正好是 i 手（决策发生在第 i 步之前）。"""
    net = make_net()
    samples = collect_episode_lstm(net, torch.device("cpu"), 0.0, GAMMA, seed=0)
    assert len(samples) > 20
    for i, (static, recs, action, g) in enumerate(samples):
        assert static.shape == (STATIC_DIM,)
        assert action.shape == (ACTION_DIM,)
        assert recs.shape == (i, SEQ_STEP_DIM)
        assert static.dtype == np.float32 and recs.dtype == np.float32
        assert isinstance(g, float)


def test_lambda_one_is_pure_monte_carlo():
    """λ=1 必须**逐位**退化成原来的纯 MC：|G_i| 精确等于 γ^(N-1-i)。

    这条是本次改成 λ-return 之后的安全网：只要它过，λ=1 的语义就和历史行为一致。
    """
    net = make_net()
    samples = collect_episode_lstm(net, torch.device("cpu"), 0.0, GAMMA, seed=3, lam=1.0)
    n = len(samples)
    for i, (_, _, _, g) in enumerate(samples):
        assert abs(g) == pytest.approx(GAMMA ** (n - 1 - i))


def test_lambda_below_one_actually_bootstraps():
    """λ<1 必须真的把目标改掉（否则自举根本没接线）。"""
    net = make_net()
    mc = [g for _, _, _, g in
          collect_episode_lstm(net, torch.device("cpu"), 0.0, GAMMA, seed=7, lam=1.0)]
    td = [g for _, _, _, g in
          collect_episode_lstm(net, torch.device("cpu"), 0.0, GAMMA, seed=7, lam=0.0)]
    assert len(mc) == len(td) > 0                 # 同一 seed，链条长度一样
    assert mc != td                               # 目标被自举改写过了


def test_lambda_targets_stay_finite():
    """自举链不能炸：全谱 λ 下目标都必须是有限实数。"""
    net = make_net()
    for lam in (0.0, 0.3, 0.7, 1.0):
        samples = collect_episode_lstm(net, torch.device("cpu"), 0.1, GAMMA, seed=9, lam=lam)
        assert samples
        for _, _, _, g in samples:
            assert isinstance(g, float) and math.isfinite(g)


def test_last_sample_is_undiscounted():
    net = make_net()
    samples = collect_episode_lstm(net, torch.device("cpu"), 0.0, GAMMA, seed=5)
    assert abs(samples[-1][3]) == pytest.approx(1.0)


def test_collection_does_not_train():
    net = make_net()
    before = [p.detach().clone() for p in net.parameters()]
    collect_episode_lstm(net, torch.device("cpu"), 0.1, GAMMA, seed=11)
    after = list(net.parameters())
    assert all(torch.equal(b, a) for b, a in zip(before, after))
    assert all(p.grad is None for p in after)


def test_opponent_snapshot_changes_play():
    """对手池里的快照真被派上场：换一个"全 0 网络"当对手，牌局就不可能一样。"""
    net = make_net()
    dummy = LSTMQNet(hidden=32, lstm_hidden=16)
    with torch.no_grad():
        for p in dummy.parameters():
            p.zero_()
    pool = OpponentPool()
    pool.snapshot(dummy)

    plain = [a for _, _, a, _ in
             collect_episode_lstm(net, torch.device("cpu"), 0.0, GAMMA, seed=21)]
    with_pool = [a for _, _, a, _ in
                 collect_episode_lstm(net, torch.device("cpu"), 0.0, GAMMA, seed=21,
                                      pool=pool, opponent_prob=1.0)]
    assert plain != with_pool


def _same_samples(a, b):
    """逐条比较样本（里面是 numpy 数组，不能用 == 直接比）。"""
    if len(a) != len(b):
        return False
    for (s1, r1, a1, g1), (s2, r2, a2, g2) in zip(a, b):
        if not (np.array_equal(s1, s2) and np.array_equal(r1, r2)
                and np.array_equal(a1, a2) and g1 == g2):
            return False
    return True


def test_empty_pool_falls_back_to_selfplay():
    net = make_net()
    with_pool = collect_episode_lstm(net, torch.device("cpu"), 0.0, GAMMA, seed=3,
                                     pool=OpponentPool(), opponent_prob=1.0)
    plain = collect_episode_lstm(net, torch.device("cpu"), 0.0, GAMMA, seed=3)
    assert _same_samples(with_pool, plain)


# ---------- λ-return 必须按座位分链（回归：曾把三家的 V 按时间序串成一条链）----------

def _chain_samples(vs):
    """造三条座位交错的样本：vs[k] = 第 k 手样本的 V；static/recs/action 用 None 占位。"""
    return [(step, None, None, None, step % 3, v) for step, v in enumerate(vs)]


def test_lambda_chains_stay_within_seat_hand_computed():
    """手算的三家交错小例子（γ=1, λ=0.5）：每条链只在自己座位上递推。"""
    samples = _chain_samples([0.2, -0.5, 0.3, 0.4, -0.1, 0.9])
    # 时间序座位：0,1,2,0,1,2；总手数 6；座位 0 赢，z=(1,-1,-1)
    targets = lambda_targets(samples, total_steps=6, payoffs=(1.0, -1.0, -1.0),
                             gamma=1.0, lam=0.5)
    # 链 p0：idx3 尾 = 1；idx0 = .5·V3 + .5·1 = .7
    # 链 p1：idx4 尾 = -1；idx1 = .5·(-.1) + .5·(-1) = -.55
    # 链 p2：idx5 尾 = -1；idx2 = .5·.9 + .5·(-1) = -.05
    assert targets == pytest.approx([0.7, -0.55, -0.05, 1.0, -1.0, -1.0])


def test_lambda_chains_discount_with_real_gamma():
    """同一例子换成 γ=0.9：每段 n 手的 γ^n 必须精确计入。"""
    samples = _chain_samples([0.2, -0.5, 0.3, 0.4, -0.1, 0.9])
    targets = lambda_targets(samples, total_steps=6, payoffs=(1.0, -1.0, -1.0),
                             gamma=0.9, lam=0.5)
    # p0：尾 0.9^2=0.81；idx0 = 0.9^3·(.5·.4+.5·.81) = 0.441045
    # p1：尾 .9·(-1)=-.9；idx1 = .729·(.5·(-.1)+.5·(-.9)) = -.3645
    # p2：尾 -1；idx2 = .729·(.5·.9-.5) = -.03645
    assert targets == pytest.approx([0.441045, -0.3645, -0.03645, 0.81, -0.9, -1.0])


def test_bootstrap_value_of_other_seat_must_not_enter_my_target():
    """隔离性：改**别的座位**后继点的 V，我的目标一个都不许变。

    旧实现按时间序串链时，idx2（座位2）的目标会吃进 idx3（座位0）的 V —— 零和下
    那是敌方视角的价值。这个扰动测试把那条错误通路钉死。
    """
    base = _chain_samples([0.2, -0.5, 0.3, 0.4, -0.1, 0.9])
    perturbed = _chain_samples([0.2, -0.5, 0.3, -0.8, -0.1, 0.9])   # 只改 idx3（座位0）的 V
    t0 = lambda_targets(base, 6, (1.0, -1.0, -1.0), 1.0, 0.5)
    t1 = lambda_targets(perturbed, 6, (1.0, -1.0, -1.0), 1.0, 0.5)
    # 只有座位0链上 idx3 的前驱（idx0）可变；idx3 是链尾，其自身目标只由 z 决定
    assert t0[0] != t1[0]
    assert t0[1] == t1[1] and t0[2] == t1[2]
    assert t0[3:] == t1[3:]


def test_agent_scoring_uses_opp_frozen_flag():
    """决策打分时的静态向量必须带 opp_frozen —— 不能训练样本见 1、决策永远见 0。"""
    net = make_net()
    agent = LSTMAgent(net, device=torch.device("cpu"), epsilon=0.0, seed=0, opp_frozen=1.0)
    seen = {}
    raw_encode = agent._encode

    def spy(game, player, **ctx):
        seen.update(ctx)
        return raw_encode(game, player, **ctx)

    agent._encode = spy
    agent.choose(Game(seed=0))
    assert seen.get("opp_frozen") == 1.0


def test_opponent_episode_samples_carry_flag():
    """对手局只收 learner 一家的样本，入库静态块的对手身份位必须全为 1。"""
    net = make_net()
    dummy = LSTMQNet(hidden=32, lstm_hidden=16)
    with torch.no_grad():
        for p in dummy.parameters():
            p.zero_()
    pool = OpponentPool()
    pool.snapshot(dummy)
    samples = collect_episode_lstm(net, torch.device("cpu"), 0.0, GAMMA, seed=21,
                                   pool=pool, opponent_prob=1.0)
    assert samples
    assert all(static[OPP_AT] == 1.0 for static, _, _, _ in samples)
