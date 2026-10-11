"""验收测试：classify 与 beats 的目标行为。

运行（在 ddz/ 目录下）：python -m pytest tests -q
全绿 = classify 与 beats 全部通过。legal_moves 的测试见 test_legal_moves.py。
"""
from env.card_type import ComboType, classify, beats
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


# ============ classify：识别 ============

def test_single():
    assert classify(hand({5: 1})) == (ComboType.SINGLE, 8, 1)      # 单张 8

def test_pair():
    assert classify(hand({2: 2})) == (ComboType.PAIR, 5, 1)        # 对 5

def test_triple():
    assert classify(hand({8: 3})) == (ComboType.TRIPLE, 11, 1)     # 三张 J

def test_triple_one():
    assert classify(hand({10: 3, 0: 1})) == (ComboType.TRIPLE_ONE, 13, 1)

def test_triple_pair():
    assert classify(hand({6: 3, 1: 2})) == (ComboType.TRIPLE_PAIR, 9, 1)

def test_straight_5():
    assert classify(hand({r: 1 for r in range(5)})) == (ComboType.STRAIGHT, 7, 5)

def test_straight_12_max():
    assert classify(hand({r: 1 for r in range(12)})) == (ComboType.STRAIGHT, 14, 12)

def test_straight_with_2_invalid():
    # 10 J Q K A 2 —— 2 不能进顺子
    assert classify(hand({r: 1 for r in range(7, 13)})) is None

def test_straight_4_invalid():
    assert classify(hand({r: 1 for r in range(4)})) is None        # 4 张构不成顺子

def test_pair_straight_3pairs():
    assert classify(hand({0: 2, 1: 2, 2: 2})) == (ComboType.PAIR_STRAIGHT, 5, 3)

def test_plane_2():
    assert classify(hand({0: 3, 1: 3})) == (ComboType.PLANE, 4, 2)

def test_plane_single():
    assert classify(hand({0: 3, 1: 3, 2: 1, 3: 1})) == (ComboType.PLANE_SINGLE, 4, 2)

def test_plane_pair():
    assert classify(hand({0: 3, 1: 3, 2: 2, 3: 2})) == (ComboType.PLANE_PAIR, 4, 2)

def test_plane_wings_can_include_2_and_joker():
    # 宽松规则：翅膀允许 2 和王
    assert classify(hand({0: 3, 1: 3, 12: 1, 13: 1})) == (ComboType.PLANE_SINGLE, 4, 2)

def test_four_two_singles():
    assert classify(hand({0: 4, 1: 1, 2: 1})) == (ComboType.FOUR_TWO, 3, 1)

def test_four_two_pairs():
    assert classify(hand({0: 4, 1: 2, 2: 2})) == (ComboType.FOUR_TWO, 3, 2)

def test_bomb_of_2():
    assert classify(hand({12: 4})) == (ComboType.BOMB, 15, 1)

def test_rocket():
    assert classify(counts_from_cards([JOKER_SMALL, JOKER_BIG])) == (ComboType.ROCKET, 17, 1)

def test_two_random_singles_invalid():
    assert classify(hand({0: 1, 2: 1})) is None

def test_triple_with_two_diff_singles_invalid():
    # 三张 + 两张不同单张，不是任何牌型
    assert classify(hand({0: 3, 1: 1, 2: 1})) is None

def test_empty_invalid():
    assert classify([0] * 15) is None


def test_four_two_pair_as_two_singles():
    # 四带二的"两单"可以恰好同点（算两张单，不是"两对"）
    assert classify(hand({0: 4, 1: 2})) == (ComboType.FOUR_TWO, 3, 1)


def test_two_quads_not_four_two_pair():
    # 两个炸弹不能拼成"四带二对"
    assert classify(hand({0: 4, 1: 4})) is None


def test_plane_wings_cannot_borrow_body_rank():
    # 翅膀不能借用机体内点数的第 4 张（3333+444+5 不合法）
    assert classify(hand({0: 4, 1: 3, 2: 1})) is None


def test_plane_pair_as_two_singles():
    # 飞机带单的翅膀恰好是一对：按两张单算
    assert classify(hand({0: 3, 1: 3, 2: 2})) == (ComboType.PLANE_SINGLE, 4, 2)


# ============ beats：比较 ============

def test_higher_pair_beats_lower():
    assert beats((ComboType.PAIR, 5, 1), (ComboType.PAIR, 4, 1)) is True
    assert beats((ComboType.PAIR, 3, 1), (ComboType.PAIR, 5, 1)) is False

def test_same_type_same_length_only():
    # 5 张顺子压不了 6 张顺子，即使主点数更大
    assert beats((ComboType.STRAIGHT, 14, 5), (ComboType.STRAIGHT, 7, 6)) is False

def test_straight_compare_by_main():
    assert beats((ComboType.STRAIGHT, 8, 5), (ComboType.STRAIGHT, 7, 5)) is True
    assert beats((ComboType.STRAIGHT, 7, 5), (ComboType.STRAIGHT, 8, 5)) is False

def test_triple_one_only_body_matters():
    # 三带一之间只比三张的点数
    assert beats((ComboType.TRIPLE_ONE, 13, 1), (ComboType.TRIPLE_ONE, 11, 1)) is True

def test_bomb_beats_normal():
    assert beats((ComboType.BOMB, 3, 1), (ComboType.TRIPLE_ONE, 14, 1)) is True
    assert beats((ComboType.TRIPLE_ONE, 14, 1), (ComboType.BOMB, 3, 1)) is False

def test_bomb_vs_bomb():
    assert beats((ComboType.BOMB, 15, 1), (ComboType.BOMB, 14, 1)) is True
    assert beats((ComboType.BOMB, 14, 1), (ComboType.BOMB, 15, 1)) is False

def test_rocket_top():
    assert beats((ComboType.ROCKET, 17, 1), (ComboType.BOMB, 15, 1)) is True
    assert beats((ComboType.BOMB, 15, 1), (ComboType.ROCKET, 17, 1)) is False
    assert beats((ComboType.ROCKET, 17, 1), (ComboType.ROCKET, 17, 1)) is False

def test_beats_pass():
    # 上家 PASS（新一轮领出）→ 任何合法牌都能出
    assert beats((ComboType.SINGLE, 3, 1), (ComboType.PASS, 0, 0)) is True
