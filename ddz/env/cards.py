"""牌的表示与工具函数（样板代码，直接使用，不需要改）。

约定：
- 一张牌用整数 id 0~53 表示；
- 普通牌（3~2 共 13 种点数 x 4 花色）：id = 点数索引 * 4 + 花色；
- 小王 = 52，大王 = 53；
- 手牌/出牌统一用长度 15 的"点数计数数组"表示，下标即点数索引。
"""

NUM_RANKS = 15  # 点数种类：3~2 共 13 种 + 两张王

# 点数索引 0~14 的显示名
RANK_NAMES = ("3", "4", "5", "6", "7", "8", "9", "10",
              "J", "Q", "K", "A", "2", "小王", "大王")

# 点数索引 → 点数值（比较与编码层用）：索引 0~12 → 3~15，小王=16，大王=17
RANK_VALUES = tuple(range(3, 16)) + (16, 17)

SUIT_NAMES = ("♠", "♥", "♣", "♦")

JOKER_SMALL = 52
JOKER_BIG = 53


def card_id(rank_index: int, suit: int = 0) -> int:
    """点数索引(0~14) + 花色(0~3) → 牌 id。王没有花色，suit 忽略。"""
    if rank_index >= 13:
        return 52 + (rank_index - 13)
    return rank_index * 4 + suit


def rank_index_of(cid: int) -> int:
    """牌 id → 点数索引(0~14)。"""
    return cid // 4 if cid < 52 else 13 + (cid - 52)


def card_name(cid: int) -> str:
    """牌 id → 显示名，如 '7♠'、'小王'。"""
    r = rank_index_of(cid)
    if r >= 13:
        return RANK_NAMES[r]
    return RANK_NAMES[r] + SUIT_NAMES[cid % 4]


def full_deck() -> list:
    """一副完整的 54 张牌（id 列表）。"""
    return list(range(54))


def counts_from_cards(cids) -> list:
    """牌 id 列表 → 长度 15 的点数计数数组。"""
    counts = [0] * NUM_RANKS
    for c in cids:
        counts[rank_index_of(c)] += 1
    return counts


def cards_from_counts(counts) -> list:
    """计数数组 → 牌 id 列表（仅用于显示/调试，花色按顺序取）。"""
    out = []
    for r, n in enumerate(counts):
        for k in range(n):
            out.append(card_id(r, k) if r < 13 else card_id(r))
    return out
