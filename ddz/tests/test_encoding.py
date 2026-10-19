"""验收测试：encoding（状态 445 维 / 动作 90 维）。

运行（在 ddz/ 目录下）：python -m pytest tests/test_encoding.py -q
"""
import copy
import random

from encoding import (
    ACTION_DIM, BOTTOM_DIM, COUNTS_DIM, HAND_DIM, MOVE_DIM, PLAYED_DIM,
    SEQ_LEN, SEQ_STEP_DIM, STATE_DIM,
    encode_action, encode_state,
)
from env.card_type import ComboType
from env.cards import NUM_RANKS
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


def test_action_encodes_exact_cards():
    """v2 的核心改动：同牌型同主点数，只要带的牌不同，动作向量就必须不同。

    v1 只用 (类型, 主点数, 长度)，"三带一 5 带 3" 和 "三带一 5 带 4" 编出来一模一样，
    网络被迫给两个不同动作同一个标签 —— 这是建模误差的根源。
    """
    a = encode_action(hand({5: 3, 3: 1}), (ComboType.TRIPLE_ONE, 5, 1))
    b = encode_action(hand({5: 3, 4: 1}), (ComboType.TRIPLE_ONE, 5, 1))
    assert a != b                                   # 前面 30 维相同，牌面块必须分开
    assert a[:MOVE_DIM] == b[:MOVE_DIM]

    card = a[MOVE_DIM:]                             # 牌面块：15x4 摊平（点数为主序）
    assert card[5 * 4:5 * 4 + 3] == [1.0, 1.0, 1.0]  # 三张 5
    assert card[3 * 4] == 1.0                       # 一张 3
    assert sum(card) == 4.0                         # 一位 1 就是一张牌


def test_action_card_block_is_zero_for_pass():
    vec = encode_action([0] * 15, (ComboType.PASS, 0, 0))
    assert vec[MOVE_DIM:] == [0.0] * (ACTION_DIM - MOVE_DIM)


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
    # 牌面要从 history 反查（last_move 本身只有类型/主点/长度）
    counts = next(c for _, c in reversed(game.history) if any(c))
    assert vec[start:start + ACTION_DIM] == encode_action(counts, game.last_move)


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


# ============ 块 6：出牌流水（保序）============

class _FakeGame:
    """只为了让 encode_state 能跑：手牌/底牌全 0，只喂 history。"""

    def __init__(self, history, landlord=0):
        self.hands = [[0] * 15 for _ in range(3)]
        self.bottom = [0] * 15
        self.last_move = None
        self.landlord = landlord
        self.history = history


SEQ_START = HAND_DIM + PLAYED_DIM + BOTTOM_DIM + ACTION_DIM + COUNTS_DIM


def test_state_seq_block_content():
    game = Game(seed=0)
    rng = random.Random(0)
    for _ in range(6):                              # 先打几步，攒出流水
        game.step(rng.choice(game.legal()))
    p = game.current_player()
    vec = encode_state(game, p)

    seq = game.history[-SEQ_LEN:]
    pad = SEQ_LEN - len(seq)
    assert len(seq) < SEQ_LEN                       # 这一步顺带确认补位分支被走到
    assert vec[SEQ_START:SEQ_START + pad * SEQ_STEP_DIM] == [0.0] * (pad * SEQ_STEP_DIM)
    for i, (pid, counts) in enumerate(seq):
        row = vec[SEQ_START + (pad + i) * SEQ_STEP_DIM:
                  SEQ_START + (pad + i + 1) * SEQ_STEP_DIM]
        assert row[:NUM_RANKS] == [n / 4.0 for n in counts]
        seat = [0.0] * 3
        seat[(pid - p) % 3] = 1.0                   # 相对座位：自己/下家/上家
        assert row[NUM_RANKS:] == seat


def test_state_seq_block_preserves_order():
    """同一次「已出牌累加」、只是顺序不同 → 编码必须不同（加法块看不出来）。"""
    moves = [(0, [1, 0, 0] + [0] * 12), (1, [0, 2, 0] + [0] * 12)]
    forward = encode_state(_FakeGame(list(moves)), 0)
    backward = encode_state(_FakeGame(list(reversed(moves))), 0)
    assert forward[SEQ_START:] != backward[SEQ_START:]
    assert forward[SEQ_START:SEQ_START + (SEQ_LEN - 2) * SEQ_STEP_DIM] == \
        [0.0] * ((SEQ_LEN - 2) * SEQ_STEP_DIM)               # 空窗在前面补 0

    tail = SEQ_START + (SEQ_LEN - 2) * SEQ_STEP_DIM
    end = SEQ_START + SEQ_LEN * SEQ_STEP_DIM
    tail_f = forward[tail:end]
    tail_b = backward[tail:end]
    assert tail_f != tail_b
    assert tail_f[:SEQ_STEP_DIM] == tail_b[SEQ_STEP_DIM:]   # 两手正好对调
    assert tail_f[SEQ_STEP_DIM:] == tail_b[:SEQ_STEP_DIM]


def test_state_seq_block_marks_pass_with_seat():
    """PASS 与"没记录"要能区分：PASS 的座位位是 1、计数全 0。"""
    history = [(2, [0] * 15)]
    vec = encode_state(_FakeGame(history), 0)
    row = vec[SEQ_START + (SEQ_LEN - 1) * SEQ_STEP_DIM:SEQ_START + SEQ_LEN * SEQ_STEP_DIM]
    assert row[:NUM_RANKS] == [0.0] * NUM_RANKS     # 没出牌
    assert row[NUM_RANKS:] == [0.0, 0.0, 1.0]       # 玩家 2 相对视角 0 是"上家"