"""验收测试：AI 玩家（打分 + ε-greedy 选动作）。

运行（在 ddz/ 目录下）：python -m pytest tests/test_ai_agent.py -q
"""
import math

import torch

from agents.ai_agent import AIAgent
from encoding import STATE_DIM, encode_state
from env.game import Game
from model import QNet


def make_agent(epsilon=0.0, seed=0):
    torch.manual_seed(0)                            # 固定网络初始权重，让结果可复现
    net = QNet()
    return AIAgent(net, device=torch.device("cpu"), epsilon=epsilon, seed=seed)


def test_score_shape_and_range():
    agent = make_agent()
    game = Game(seed=0)
    s_vec = encode_state(game, game.current_player())
    actions = game.legal()
    qs = agent.score(s_vec, actions)
    assert len(qs) == len(actions)                  # 每个候选一个分数
    assert all(math.isfinite(q) for q in qs)


def test_score_empty_actions():
    agent = make_agent()
    assert agent.score([0.0] * STATE_DIM, []) == []


def test_choose_returns_legal_action():
    agent = make_agent()
    for seed in range(12):
        game = Game(seed=seed)
        actions = game.legal()
        assert agent.choose(game) in actions


def test_epsilon_zero_picks_argmax():
    agent = make_agent(epsilon=0.0)
    game = Game(seed=1)
    s_vec = encode_state(game, game.current_player())
    actions = game.legal()
    qs = agent.score(s_vec, actions)
    assert agent.choose(game) == actions[qs.index(max(qs))]


def test_epsilon_one_explores_randomly():
    agent = make_agent(epsilon=1.0)
    game = Game(seed=2)
    actions = game.legal()
    assert agent.choose(game) in actions             # 仍然是合法动作


def test_single_action_shortcut():
    """只有一个合法动作时直接返回，不需要编码、也不查网络。"""
    agent = make_agent()

    class _FakeGame:
        def legal(self):
            return [([1] + [0] * 14, (1, 3, 1))]     # 只有一张单牌可选

        def current_player(self):
            raise AssertionError("不该走到这里：应当直接返回唯一动作")

    assert agent.choose(_FakeGame()) == ([1] + [0] * 14, (1, 3, 1))
