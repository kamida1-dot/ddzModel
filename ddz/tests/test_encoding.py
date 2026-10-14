"""验收测试：encoding（状态 169 维 / 动作 30 维）。

运行（在 ddz/ 目录下）：python -m pytest tests/test_encoding.py -q
说明：现在应有 4 个红——对应 encode_state 里 4 处 TODO（块 2/3/5/6）；
      把它们实现后应全绿。
"""
import copy
import random

from encoding import (
    ACTION_DIM, BOTTOM_DIM, HAND_DIM, PLAYED_DIM, STATE_DIM,
    encode_action, encode_state,
)
from env.card_type import ComboType
from env.game import Game


def hand(spec):
    """{点数索引: 张数} → 计数数组。"""
    c = [0] * 15
    for r, n in spec.items():
        c[r] = n
    return c


# ============ 动作编码（示例部分，应立刻全绿）============

def test_action_dim_and_range():
    vec = encode_action(hand({5: 1}), (ComboType.SINGLE, 8, 1))
    assert len(vec) == ACTION_DIM
    assert all(0.0 <= v <= 1.0 for v in vec)


def test_action_one_hot():
    vec = encode_action(hand({5: 1}), (ComboType.SINGLE, 8, 1))
    assert vec[ComboType.SINGLE] == 1.0             # 牌型 one-hot
    assert sum(vec[:14]) == 1.0
    assert vec[14 + 5] == 1.0                       # 主点数 8 → 索引 5
    assert sum(vec[14:14 + 15]) == 1.0
    assert vec[14 + 15] == 1 / 12                   # 长度参数 1 → 1/12


def test_action_pass_and_joker():
    vec = encode_action([0] * 15, (ComboType.PASS, 0, 0))
    assert vec[ComboType.PASS] == 1.0
    assert sum(vec[14:14 + 15]) == 0.0              # PASS 没有主点数
    assert vec[14 + 15] == 0.0

    vec = encode_action(hand({14: 1}), (ComboType.SINGLE, 17, 1))
    assert vec[14 + 14] == 1.0                      # 大王 → 索引 14


def test_action_length_param():
    vec = encode_action(hand({0: 2}), (ComboType.PAIR_STRAIGHT, 5, 3))
    assert vec[14 + 2] == 1.0                       # 主点数 5 → 索引 2
    assert vec[14 + 15] == 3 / 12


# ============ 状态编码 ============

def test_state_dim_and_range():
    game = Game(seed=0)
    vec = encode_state(game, game.current_player())
    assert len(vec) == STATE_DIM
    assert all(0.0 <= v <= 1.0 for v in vec)


def test_state_reproducible():
    game = Game(seed=3)
    p = game.current_player()
    assert encode_state(game, p) == encode_state(game, p)


def test_state_hand_block():
    game = Game(seed=0)
    p = game.current_player()
    vec = encode_state(game, p)
    for r in range(15):                             # 手牌的 15x4 排列（示例块）
        n = game.hands[p][r]
        assert vec[r * 4:(r + 1) * 4] == [1.0] * n + [0.0] * (4 - n)


def test_state_played_block():
    game = Game(seed=0)
    rng = random.Random(0)
    for _ in range(6):                              # 先打几步，攒出牌记录
        if game.is_over():
            break
        game.step(rng.choice(game.legal()))
    p = game.current_player()
    vec = encode_state(game, p)

    played = [0] * 15                               # 测试侧独立累加 history
    for _, counts in game.history:
        for r in range(15):
            played[r] += counts[r]
    expected = []
    for n in played:
        expected += [1.0] * n + [0.0] * (4 - n)
    assert vec[HAND_DIM:HAND_DIM + PLAYED_DIM] == expected


def test_state_bottom_block():
    game = Game(seed=0)
    vec = encode_state(game, game.current_player())
    start = HAND_DIM + PLAYED_DIM
    assert vec[start:start + BOTTOM_DIM] == [n / 4.0 for n in game.bottom]


def test_state_last_move_block():
    game = Game(seed=0)
    vec = encode_state(game, game.current_player())
    start = HAND_DIM + PLAYED_DIM + BOTTOM_DIM
    assert vec[start:start + ACTION_DIM] == encode_action([0] * 15, (ComboType.PASS, 0, 0))


def test_state_last_move_follows_play():
    game = Game(seed=0)
    game.step(random.Random(0).choice(game.legal()))
    vec = encode_state(game, game.current_player())
    start = HAND_DIM + PLAYED_DIM + BOTTOM_DIM
    assert vec[start:start + ACTION_DIM] == encode_action([0] * 15, game.last_move)


def test_state_counts_block():
    game = Game(seed=0)
    p = (game.landlord + 1) % 3                     # 从农民视角，三家数值不同更好查
    vec = encode_state(game, p)
    start = HAND_DIM + PLAYED_DIM + BOTTOM_DIM + ACTION_DIM
    down, up = (p + 1) % 3, (p + 2) % 3
    assert vec[start:start + 3] == [
        sum(game.hands[p]) / 20.0,
        sum(game.hands[down]) / 20.0,
        sum(game.hands[up]) / 20.0,
    ]


def test_state_role_block():
    game = Game(seed=0)
    assert encode_state(game, game.landlord)[-1] == 1.0
    assert encode_state(game, (game.landlord + 1) % 3)[-1] == 0.0


def test_state_no_cheating():
    """对手手牌的具体点数不应影响编码（只能看到"剩几张"）。"""
    game = Game(seed=0)
    p = game.current_player()
    before = encode_state(game, p)

    game2 = copy.deepcopy(game)
    opp = (p + 1) % 3
    r_from = next(r for r in range(15) if game2.hands[opp][r] > 0)
    r_to = next(r for r in range(15) if r != r_from and game2.hands[opp][r] < 4)
    game2.hands[opp][r_from] -= 1
    game2.hands[opp][r_to] += 1                     # 一张牌换个点数，张数不变
    assert encode_state(game2, p) == before