"""验收测试：legal_moves 枚举。

运行（在 ddz/ 目录下）：python -m pytest tests -q
"""
from env.card_type import ComboType, classify, beats, legal_moves
from env.cards import counts_from_cards, JOKER_SMALL, JOKER_BIG


def hand(spec):
    """{点数索引: 张数} → 计数数组。

    索引对照：0:3  1:4  2:5  3:6  4:7  5:8  6:9  7:10
              8:J  9:Q  10:K 11:A 12:2 13:小王 14:大王
    """
    c = [0] * 15
    for r, n in spec.items():
        c[r] = n
    return c


def find(moves, spec):
    """在动作列表里找出指定出牌，返回其 classify 三元组；不存在返回 None。"""
    target = hand(spec)
    for counts, info in moves:
        if counts == target:
            return info
    return None


def has_pass(moves):
    """动作列表里是否包含 PASS。"""
    return any(info[0] == ComboType.PASS for _, info in moves)


# ============ 领出 / PASS 规则 ============

def test_leading_must_play_no_pass():
    moves = legal_moves(hand({5: 1}), None)
    assert has_pass(moves) is False
    assert len(moves) == 1
    assert find(moves, {5: 1}) == (ComboType.SINGLE, 8, 1)


def test_leading_multiples_of_a_rank():
    moves = legal_moves(hand({0: 4}), None)          # 手握 3333
    assert len(moves) == 4                           # 单、对、三张、炸弹
    assert find(moves, {0: 1}) == (ComboType.SINGLE, 3, 1)
    assert find(moves, {0: 2}) == (ComboType.PAIR, 3, 1)
    assert find(moves, {0: 3}) == (ComboType.TRIPLE, 3, 1)
    assert find(moves, {0: 4}) == (ComboType.BOMB, 3, 1)


def test_leading_rocket():
    moves = legal_moves(counts_from_cards([JOKER_SMALL, JOKER_BIG]), None)
    assert len(moves) == 3                           # 小王、大王、王炸
    assert find(moves, {13: 1, 14: 1}) == (ComboType.ROCKET, 17, 1)


# ============ 跟牌：压牌与 PASS ============

def test_follow_single_only_bigger():
    moves = legal_moves(hand({0: 1, 5: 1}), (ComboType.SINGLE, 3, 1))
    assert has_pass(moves) is True
    assert find(moves, {5: 1}) == (ComboType.SINGLE, 8, 1)
    assert find(moves, {0: 1}) is None               # 单 3 压不过单 3
    assert len(moves) == 2                           # 单 8 + PASS


def test_follow_pair_with_bomb_and_rocket():
    moves = legal_moves(hand({12: 4, 13: 1, 14: 1}), (ComboType.PAIR, 15, 1))
    assert find(moves, {12: 2}) is None              # 对 2 压不过对 2
    assert find(moves, {12: 4}) == (ComboType.BOMB, 15, 1)
    assert find(moves, {13: 1, 14: 1}) == (ComboType.ROCKET, 17, 1)
    assert len(moves) == 3                           # 炸弹、王炸、PASS


def test_smaller_bomb_cannot_beat_bigger():
    moves = legal_moves(hand({0: 4}), (ComboType.BOMB, 15, 1))
    assert len(moves) == 1 and has_pass(moves)


def test_rocket_cannot_beat_rocket():
    moves = legal_moves(hand({13: 1, 14: 1}), (ComboType.ROCKET, 17, 1))
    assert len(moves) == 1 and has_pass(moves)


# ============ 顺子 / 连对 ============

def test_straight_enumeration():
    moves = legal_moves(hand({r: 1 for r in range(6)}), None)
    assert len(moves) == 9                           # 6 张单牌 + 3 条顺子
    assert find(moves, {r: 1 for r in range(5)}) == (ComboType.STRAIGHT, 7, 5)
    assert find(moves, {r: 1 for r in range(1, 6)}) == (ComboType.STRAIGHT, 8, 5)
    assert find(moves, {r: 1 for r in range(6)}) == (ComboType.STRAIGHT, 8, 6)


def test_follow_straight_length_must_match():
    moves = legal_moves(hand({r: 1 for r in range(6)}), (ComboType.STRAIGHT, 7, 5))
    assert find(moves, {r: 1 for r in range(5)}) is None      # 主点数相同，压不过
    assert find(moves, {r: 1 for r in range(6)}) is None      # 6 张 ≠ 5 张
    assert find(moves, {r: 1 for r in range(1, 6)}) == (ComboType.STRAIGHT, 8, 5)
    assert len(moves) == 2                           # 顺子 + PASS


def test_straight_excludes_2_and_jokers():
    moves = legal_moves(hand({r: 1 for r in range(13)}), None)
    straights = [m for m in moves if m[1][0] == ComboType.STRAIGHT]
    assert len(straights) == 36                      # Σ(12-L+1)，L=5..12
    for counts, _ in straights:
        assert counts[12] == counts[13] == counts[14] == 0
    assert find(moves, {r: 1 for r in range(7, 13)}) is None  # 10JQKA2 不是顺子


def test_pair_straight_enumeration():
    moves = legal_moves(hand({r: 2 for r in range(4)}), None)
    assert len(moves) == 11                          # 4 单 + 4 对 + 3 条连对
    assert find(moves, {0: 2, 1: 2, 2: 2}) == (ComboType.PAIR_STRAIGHT, 5, 3)
    assert find(moves, {0: 2, 1: 2, 2: 2, 3: 2}) == (ComboType.PAIR_STRAIGHT, 6, 4)


# ============ 三带 / 飞机 ============

def test_triple_wings_any_single_or_pair():
    moves = legal_moves(hand({0: 3, 12: 1, 13: 1}), None)
    assert find(moves, {0: 3, 12: 1}) == (ComboType.TRIPLE_ONE, 3, 1)
    assert find(moves, {0: 3, 13: 1}) == (ComboType.TRIPLE_ONE, 3, 1)

    moves = legal_moves(hand({0: 3, 12: 2}), None)
    assert find(moves, {0: 3, 12: 2}) == (ComboType.TRIPLE_PAIR, 3, 1)


def test_plane_and_wings():
    moves = legal_moves(hand({0: 3, 1: 3, 2: 1, 3: 1}), None)
    assert find(moves, {0: 3, 1: 3}) == (ComboType.PLANE, 4, 2)
    assert find(moves, {0: 3, 1: 3, 2: 1, 3: 1}) == (ComboType.PLANE_SINGLE, 4, 2)


def test_plane_wings_allow_2_and_jokers():
    moves = legal_moves(hand({0: 3, 1: 3, 13: 1, 14: 1}), None)
    assert find(moves, {0: 3, 1: 3, 13: 1, 14: 1}) == (ComboType.PLANE_SINGLE, 4, 2)


def test_plane_pair_wings():
    moves = legal_moves(hand({0: 3, 1: 3, 2: 2, 12: 2}), None)
    assert find(moves, {0: 3, 1: 3, 2: 2, 12: 2}) == (ComboType.PLANE_PAIR, 4, 2)


# ============ 四带二 ============

def test_four_two_wing_forms():
    # 两单 / 恰好一对（算两张单）/ 双王
    moves = legal_moves(hand({0: 4, 1: 2}), None)
    assert find(moves, {0: 4, 1: 2}) == (ComboType.FOUR_TWO, 3, 1)

    moves = legal_moves(hand({0: 4, 1: 1, 2: 1}), None)
    assert find(moves, {0: 4, 1: 1, 2: 1}) == (ComboType.FOUR_TWO, 3, 1)

    moves = legal_moves(hand({0: 4, 13: 1, 14: 1}), None)
    assert find(moves, {0: 4, 13: 1, 14: 1}) == (ComboType.FOUR_TWO, 3, 1)


def test_four_two_two_pairs_and_length_match():
    moves = legal_moves(hand({0: 4, 1: 2, 2: 2}), None)
    assert find(moves, {0: 4, 1: 2, 2: 2}) == (ComboType.FOUR_TWO, 3, 2)

    # 跟"四带二对"：长度参数不同，两单形压不过
    moves = legal_moves(hand({0: 4, 11: 2}), (ComboType.FOUR_TWO, 6, 2))
    assert find(moves, {0: 4, 11: 2}) is None
    assert find(moves, {0: 4}) == (ComboType.BOMB, 3, 1)
    assert len(moves) == 2                           # 炸弹 + PASS


def test_four_plus_one_is_invalid():
    moves = legal_moves(hand({0: 4, 1: 1}), None)
    assert find(moves, {0: 4, 1: 1}) is None         # 4+1 不是任何牌型


# ============ 通用性质 ============

def test_no_duplicates_and_consistency():
    h = hand({0: 4, 1: 3, 2: 3, 3: 1, 6: 1})
    for last in (None, (ComboType.SINGLE, 5, 1), (ComboType.BOMB, 15, 1)):
        moves = legal_moves(h, last)
        keys = [tuple(c) for c, _ in moves]
        assert len(keys) == len(set(keys))           # 每手牌只出现一次
        assert has_pass(moves) == (last is not None)  # 只有跟牌能 PASS
        for counts, info in moves:
            assert all(a <= b for a, b in zip(counts, h))     # 不超出手牌
            if info[0] == ComboType.PASS:
                continue
            assert classify(counts) == info          # 与 classify 完全一致
            if last is not None:
                assert beats(info, last) is True