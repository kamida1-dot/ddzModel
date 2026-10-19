"""v2 编码验收：静态块 169、动作帧 93、记录 ↔ 帧必须精确还原、不许作弊。

运行（在 ddz/ 目录下）：python -m pytest tests/test_encoding_v2.py -q
"""
import copy
import random

import numpy as np
import pytest

from encoding import ACTION_DIM, encode_action, encode_state
from encoding_v2 import (BELIEF_AT, BELIEF_DIM, FRAME_DIM, OPP_AT, OPP_DIM,
                         SEQ_STEP_DIM, STATIC_DIM, STATIC_DIM_BASE, STATIC_DIM_V21,
                         STRUCT_AT, STRUCT_DIM, TEMPO_AT, TEMPO_DIM, THREAT_AT,
                         THREAT_DIM, UNKNOWN_AT, UNKNOWN_DIM,
                         encode_static, encode_static_base, encoder_for,
                         frame_from_record, frames_from_records_np, record_of_move)
from env.card_type import ComboType
from env.game import Game
from env.cards import NUM_RANKS

V1_HAND = 60
V1_BOTTOM = slice(120, 135)
V1_LAST = slice(135, 135 + ACTION_DIM)
V1_COUNTS = slice(135 + ACTION_DIM, 138 + ACTION_DIM)


def _play_a_few(game, seed, steps=5):
    rng = random.Random(seed)
    for _ in range(steps):
        if game.is_over():
            break
        game.step(rng.choice(game.legal()))
    return game


def test_static_dim_and_range():
    game = Game(seed=0)
    vec = encode_static(game, game.current_player())
    assert len(vec) == STATIC_DIM
    assert all(0.0 <= v <= 1.0 for v in vec)


def test_static_is_v1_state_minus_seq_window():
    """基础块 = v1 的 encode_state 去掉「已出牌」和「流水窗口」两块，其余逐位对齐。"""
    game = _play_a_few(Game(seed=0), 0)
    p = game.current_player()
    v1, base = encode_state(game, p), encode_static_base(game, p)
    expected = (v1[:V1_HAND] + v1[V1_BOTTOM] + v1[V1_LAST]
                + v1[V1_COUNTS] + v1[-1:])           # 手牌 + 底牌 + 上家出牌 + 剩牌数 + 角色
    assert base == expected
    assert len(base) == STATIC_DIM_BASE          # 169


def test_extra_blocks_are_appended_before_role():
    """v2.1 追加特征插在基础块和角色位之间；v2.2 的信念块/对手位排在角色位**之后**。"""
    game = _play_a_few(Game(seed=0), 0)
    p = game.current_player()
    base, full = encode_static_base(game, p), encode_static(game, p)
    assert full[:len(base) - 1] == base[:-1]                     # 前 168 位完全一致
    assert full[STATIC_DIM_V21 - 1] == base[-1]                  # 角色位在 209，位置没被挤走
    assert len(full) == len(base) + UNKNOWN_DIM + THREAT_DIM + TEMPO_DIM + STRUCT_DIM \
        + BELIEF_DIM + OPP_DIM


def test_belief_block_splits_by_opponent_size():
    """信念块：未知牌按两家剩牌数加权分摊（剩牌 1:2 → 归属占比也是 1:2）。"""
    game = Game(seed=0)
    game.hands = [[0] * NUM_RANKS for _ in range(3)]
    game.hands[0] = [1] * NUM_RANKS                              # 自己每个点数各 1 张
    game.hands[0][13] = game.hands[0][14] = 0                    # 两张王都还在外面
    game.hands[1] = [0] * NUM_RANKS
    game.hands[1][3] = 1                                         # 下家只剩 1 张
    game.hands[2] = [0] * NUM_RANKS
    game.hands[2][5] = 2                                         # 上家还剩 2 张
    game.history = []                                            # 还没出过牌

    block = encode_static(game, 0)[BELIEF_AT:BELIEF_AT + BELIEF_DIM]
    down, up = block[:NUM_RANKS], block[NUM_RANKS:]
    # 普通点数外面还剩 3 张（全副 4 − 自己 1）→ 按 1:2 摊
    assert down[0] == pytest.approx((3 * (1 / 3)) / 4)
    assert up[0] == pytest.approx((3 * (2 / 3)) / 4)
    assert all(abs(up[r] - down[r] * 2) < 1e-9 for r in range(NUM_RANKS))   # 恒为 2 倍
    # 王各只有 1 张，外面还剩 1 张 → 同样按 1:2 摊
    assert down[13] == pytest.approx(1 / 3) and up[13] == pytest.approx(2 / 3)
    assert down[14] == pytest.approx(1 / 3) and up[14] == pytest.approx(2 / 3)


def test_opponent_flag_is_explicit_and_defaults_to_selfplay():
    """对手身份位：默认 0（纯自博弈）；显式传 1 时只有那一位变化。"""
    game = Game(seed=0)
    p = game.current_player()
    self_play = encode_static(game, p)
    with_opp = encode_static(game, p, opp_frozen=1.0)
    assert self_play[OPP_AT] == 0.0
    assert with_opp[OPP_AT] == 1.0
    assert self_play[:OPP_AT] == with_opp[:OPP_AT]                # 前面所有维度不受影响


def test_encoder_for_rejects_unknown_width():
    """权重宽度对不上编码器时要报错，不能静默用错的编码。"""
    class _Net:
        static_dim = 999

    with pytest.raises(ValueError):
        encoder_for(_Net())


def test_unknown_block_counts_outside_cards():
    """剩余未知牌 = 全副牌 − 自己手牌 − 已出牌（王各 1 张）。"""
    game = Game(seed=0)
    p = game.current_player()
    rng = random.Random(0)
    for _ in range(6):
        game.step(rng.choice(game.legal()))
    block = encode_static(game, p)[UNKNOWN_AT:UNKNOWN_AT + UNKNOWN_DIM]

    total = [4] * NUM_RANKS
    total[13] = total[14] = 1
    seen = [0] * NUM_RANKS
    for _, counts in game.history:
        for r in range(NUM_RANKS):
            seen[r] += counts[r]
    expected = [(total[r] - game.hands[p][r] - seen[r]) / total[r] for r in range(NUM_RANKS)]
    assert block == expected
    assert all(0.0 <= v <= 1.0 for v in block)


def test_threat_block_marks_level_and_teammate():
    """剩牌档位 + 队友标注：农民视角下另一个农民才是队友。"""
    game = Game(seed=0)
    game.hands = [[0] * NUM_RANKS for _ in range(3)]
    game.hands[0] = [1] + [0] * (NUM_RANKS - 1)      # 玩家 0 剩 1 张
    game.hands[1] = [1] * 4 + [0] * (NUM_RANKS - 4)  # 玩家 1 剩 4 张
    game.hands[2] = [1] * 7 + [0] * (NUM_RANKS - 7)  # 玩家 2 剩 7 张
    game.landlord = 2                                # 地主是玩家 2 → 0 的队友是 1

    block = encode_static(game, 0)[THREAT_AT:THREAT_AT + THREAT_DIM]
    rows = [block[i * 5:(i + 1) * 5] for i in range(3)]
    assert rows[0][:4] == [0, 0, 0, 1] and rows[0][4] == 0.0     # 自己剩 1 张（档位 3）
    assert rows[1][:4] == [0, 1, 0, 0] and rows[1][4] == 1.0     # 队友剩 4 张（档位 1）且是我队友
    assert rows[2][:4] == [1, 0, 0, 0] and rows[2][4] == 0.0     # 地主剩 7 张（档位 0）


def test_tempo_block_marks_lead_and_streak():
    """牌权：开局是我领出；PASS 后领出权状态跟着 last_move 走。"""
    game = Game(seed=0)
    block = encode_static(game, game.current_player())[TEMPO_AT:TEMPO_AT + TEMPO_DIM]
    assert block[0] == 1.0                                       # 开局 last_move 为 None → 领出
    assert block[1] == 0.0                                       # 还没人出过牌


def test_struct_block_counts_shapes():
    """手牌结构：单/对/三/炸数、最长连牌跨度、2 数与王数、控制牌数。"""
    game = Game(seed=0)
    game.hands[0] = [0] * NUM_RANKS
    for r in (0, 1, 2):                                          # 3-4-5 各一张 → 一个 3 连
        game.hands[0][r] = 1
    game.hands[0][5] = 2                                         # 8 一对
    game.hands[0][7] = 3                                         # 10 三张
    game.hands[0][12] = 2                                        # 2 两张
    game.hands[0][14] = 1                                        # 大王
    block = encode_static(game, 0)[STRUCT_AT:STRUCT_AT + STRUCT_DIM]
    assert block[0] == 4 / 20.0                                  # 单张 4 张（3/4/5 + 大王）
    assert block[1] == 2 / 20.0                                  # 对子 2 组（88、22）
    assert block[2] == 1 / 20.0                                  # 三张 1 组
    assert block[3] == 0.0                                       # 没炸
    assert block[4] == 3 / 12.0                                  # 最长连牌跨度 3
    assert block[5] == 2 / 4.0                                   # 2 的数量
    assert block[6] == 1 / 2.0                                   # 王的数量
    assert block[7] == (2 + 1) / 8.0                             # 控制牌 = 2 两张 + 大王


def test_static_does_not_cheat():
    """对手手牌的具体点数不能影响静态块（只能看到"剩几张"）。"""
    game = Game(seed=0)
    p = game.current_player()
    before = encode_static(game, p)
    game2 = copy.deepcopy(game)
    opp = (p + 1) % 3
    r_from = next(r for r in range(15) if game2.hands[opp][r] > 0)
    r_to = next(r for r in range(15) if r != r_from and game2.hands[opp][r] < 4)
    game2.hands[opp][r_from] -= 1
    game2.hands[opp][r_to] += 1
    assert encode_static(game2, p) == before


def test_record_shape_and_seat_is_landlord_relative():
    counts = [0] * 15
    counts[5], counts[3] = 3, 1
    info = (ComboType.TRIPLE_ONE, 5, 1)
    rec = record_of_move(0, counts, info, landlord=1)
    assert len(rec) == SEQ_STEP_DIM
    assert rec[:3] == [0.0, 0.0, 1.0]                # 玩家 0 相对地主 1 → (0-1)%3 = 2（上家）
    assert rec[3:18] == [float(n) for n in counts]
    assert rec[18:] == [float(ComboType.TRIPLE_ONE), 5.0, 1.0]


def test_record_to_frame_matches_encode_action():
    counts = [0] * 15
    counts[5], counts[3] = 3, 1
    info = (ComboType.TRIPLE_ONE, 5, 1)
    rec = record_of_move(0, counts, info, landlord=1)
    frame = frame_from_record(rec)
    assert len(frame) == FRAME_DIM
    assert frame[:ACTION_DIM] == encode_action(counts, info)
    assert frame[ACTION_DIM:] == rec[:3]
    np_frame = frames_from_records_np(np.asarray([rec], dtype=np.float32))
    assert np.allclose(np_frame[0], frame, atol=1e-6)


def test_pass_frame():
    """PASS 的帧：类型位是 PASS，牌面全 0，只有座位位有 1。"""
    rec = record_of_move(2, [0] * 15, (ComboType.PASS, 0, 0), landlord=2)
    frame = frame_from_record(rec)
    assert frame[ComboType.PASS] == 1.0
    assert sum(frame[:14]) == 1.0
    assert sum(frame[ACTION_DIM - 60:ACTION_DIM]) == 0.0     # 牌面块全 0
    assert frame[ACTION_DIM:] == [1.0, 0.0, 0.0]             # 相对地主 2 的玩家 2 = 地主位


def test_numpy_frames_match_reference_on_real_game():
    """向量化实现（生产走它）与可读参考实现必须逐位一致 —— 两条路不能悄悄分叉。"""
    game = Game(seed=3)
    rng = random.Random(3)
    recs = []
    while not game.is_over():
        p, action = game.current_player(), rng.choice(game.legal())
        counts, info = action
        recs.append(record_of_move(p, counts, info, game.landlord))
        game.step(action)

    np_frames = frames_from_records_np(np.asarray(recs, dtype=np.float32))
    ref = np.asarray([frame_from_record(r) for r in recs], dtype=np.float32)
    assert np_frames.shape == (len(recs), FRAME_DIM)
    assert np.allclose(np_frames, ref, atol=1e-6)
