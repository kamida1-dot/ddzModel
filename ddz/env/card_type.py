"""牌型识别、比较与合法动作枚举 —— 阶段 1 的核心逻辑。

规则细节见 docs/card_types.md。
测试：tests/test_card_type.py（classify、beats）、tests/test_legal_moves.py（legal_moves）。
"""
from enum import IntEnum, unique
from itertools import combinations

from env.cards import NUM_RANKS, RANK_VALUES


@unique
class ComboType(IntEnum):
    """全部 14 种出牌动作类型（含 PASS）。"""
    PASS = 0            # 不要
    SINGLE = 1          # 单张
    PAIR = 2            # 对子
    TRIPLE = 3          # 三张
    TRIPLE_ONE = 4      # 三带一
    TRIPLE_PAIR = 5     # 三带对
    STRAIGHT = 6        # 顺子（≥5 张连续单张）
    PAIR_STRAIGHT = 7   # 连对（≥3 对连续）
    PLANE = 8           # 飞机（≥2 组连续三张）
    PLANE_SINGLE = 9    # 飞机带单
    PLANE_PAIR = 10     # 飞机带对
    FOUR_TWO = 11       # 四带二（两单或两对）
    BOMB = 12           # 炸弹
    ROCKET = 13         # 王炸


# ---------- classify 的内部小工具 ----------

def _nonzero(counts):
    """[(点数索引, 张数), ...]，只保留非零，索引升序。"""
    return [(i, c) for i, c in enumerate(counts) if c]


def _consecutive(idxs):
    """索引列表是否连续递增（相邻差 1）。空表/单元素视为连续。"""
    return all(b - a == 1 for a, b in zip(idxs, idxs[1:]))


def classify(counts):
    """识别一手牌的类型。

    参数: counts —— 长度 15 的点数计数数组（打出去的这一手牌）
    返回: (ComboType, 主点数 rank_value, 长度参数)；不合法返回 None
      - 主点数: 三带/四带类 = 三张(四张)的点数；顺子/连对/飞机 = 最大点数
      - 长度参数: 顺子=张数；连对=对数；飞机及带翅膀=机体组数；其余=1
    """
    n = sum(counts)
    if n == 0:
        return None

    items = _nonzero(counts)                    # [(索引, 张数), ...]
    idxs = [i for i, _ in items]                # 非零点数索引，升序
    quads = [i for i, c in items if c == 4]     # 四张的点数
    trips = [i for i, c in items if c == 3]     # 恰好三张
    pairs = [i for i, c in items if c == 2]     # 恰好一对
    singles = [i for i, c in items if c == 1]   # 恰好一张

    # ===== 小牌型（n ≤ 5）：按总张数直接分派 =====

    if n == 1:                                            # 单张
        return ComboType.SINGLE, RANK_VALUES[idxs[0]], 1

    if n == 2:                                            # 对子 / 王炸
        if pairs:
            return ComboType.PAIR, RANK_VALUES[pairs[0]], 1
        if counts[13] and counts[14]:                     # 小王 + 大王
            return ComboType.ROCKET, RANK_VALUES[14], 1
        return None

    if n == 3:                                            # 三不带
        if trips:
            return ComboType.TRIPLE, RANK_VALUES[trips[0]], 1
        return None

    if n == 4:                                            # 炸弹优先于三带一
        if quads:
            return ComboType.BOMB, RANK_VALUES[quads[0]], 1
        if trips and singles:
            return ComboType.TRIPLE_ONE, RANK_VALUES[trips[0]], 1
        return None

    if n == 5 and trips and pairs:                        # 三带对（5 张还可能是顺子，不能在此判死）
        return ComboType.TRIPLE_PAIR, RANK_VALUES[trips[0]], 1

    # ===== 四带二：1 个四张 + 两单（n=6）或两对（n=8）=====

    if len(quads) == 1:
        q = quads[0]
        if n == 6:                          # 翅膀 = 任意两张（可以恰好是同一对）
            return ComboType.FOUR_TWO, RANK_VALUES[q], 1
        if n == 8 and len(pairs) == 2:      # 翅膀 = 两个不同点数的对子
            return ComboType.FOUR_TWO, RANK_VALUES[q], 2

    # ===== 顺子：全员单张、连续、最大到 A =====

    if len(singles) == len(items) and n >= 5 \
            and _consecutive(idxs) and idxs[-1] <= 11:
        return ComboType.STRAIGHT, RANK_VALUES[idxs[-1]], n

    # ===== 连对：全员成对、≥3 对、连续、最大到 A =====

    if len(pairs) == len(items) and n >= 6 \
            and _consecutive(idxs) and idxs[-1] <= 11:
        return ComboType.PAIR_STRAIGHT, RANK_VALUES[idxs[-1]], n // 2

    # ===== 飞机族：连续"三张段"作机体，剩余作翅膀 =====
    # 机体候选：恰好三张、且不超过 A；2/王不进机体，翅膀不用机体内的点数
    body_pool = [i for i, c in items if c == 3 and i <= 11]
    # 机体组数从长到短尝试：长段不合法就换短段（规则：存在一种合法解释即可）
    for g in range(len(body_pool), 1, -1):
        for start in range(len(body_pool) - g + 1):
            seg = body_pool[start:start + g]
            if not _consecutive(seg):
                continue
            rest = list(counts)                  # 复制一份，机体各扣 3 张
            for i in seg:
                rest[i] -= 3
            rest_total = sum(rest)
            main = RANK_VALUES[seg[-1]]          # 主点数 = 机体最大点数
            if rest_total == 0:                  # 纯飞机
                return ComboType.PLANE, main, g
            if rest_total == 2 * g and all(c == 2 for c in rest if c):
                return ComboType.PLANE_PAIR, main, g   # 翅膀 = g 个整对（王不成对，天然排除）
            if rest_total == g:                  # 翅膀 = g 张任意单（可含 2/王/对子拆单）
                return ComboType.PLANE_SINGLE, main, g
    return None


def beats(a, b) -> bool:
    """判断 a 能否压过 b。a/b 都是 classify() 返回的三元组。

    规则：
    - b 是 PASS → 任何合法 a 都能出（True）
    - 王炸 > 炸弹 > 其他所有类型
    - 其余必须同类型且长度参数相同，比主点数
    """
    a_type, a_main, a_len = a
    b_type, b_main, b_len = b
    if b_type == ComboType.PASS:                    # 上家没出牌（新一轮）
        return True
    if a_type == ComboType.PASS:                    # "不要"压不了任何牌
        return False
    if a_type == ComboType.ROCKET:
        return b_type != ComboType.ROCKET           # 王炸压一切（另一副王炸不存在）
    if b_type == ComboType.ROCKET:
        return False
    if a_type == ComboType.BOMB and b_type != ComboType.BOMB:
        return True
    if b_type == ComboType.BOMB and a_type != ComboType.BOMB:
        return False
    return a_type == b_type and a_len == b_len and a_main > b_main


def _counts_of(spec):
    """{点数索引: 张数} → 长度 15 的计数数组。"""
    counts = [0] * NUM_RANKS
    for r, k in spec.items():
        counts[r] = k
    return counts


def _merge(base, extra):
    """合并两个 {点数索引: 张数}：同索引张数相加。"""
    spec = dict(base)
    for r, k in extra.items():
        spec[r] = spec.get(r, 0) + k
    return spec


def _choose(size, pool):
    """从 pool=[(点数索引, 可用张数), ...] 中取 size 张的所有计数组合。

    同一点数的牌互不可区分，所以直接枚举"每个点数取几张"；
    返回 [{索引: 张数}, ...]，每个组合恰好 size 张，互不重复。
    """
    if size == 0:
        return [{}]
    if not pool:
        return []
    (r, avail), rest = pool[0], pool[1:]
    combos = []
    for take in range(min(avail, size) + 1):
        for sub in _choose(size - take, rest):
            combo = dict(sub)
            if take:
                combo[r] = take
            combos.append(combo)
    return combos


def legal_moves(hand_counts, last_move):
    """枚举当前玩家所有合法出牌动作。

    参数:
      hand_counts —— 当前玩家手牌（长度 15 计数数组）
      last_move   —— 上家出牌的 (type, main, len) 三元组；新一轮领出为 None
    返回: 动作列表，每个动作 = (出牌的 counts, classify 三元组)
      - 领出（last_move=None）：必须出牌，不含 PASS
      - 跟牌：总是可以 PASS；其余动作都能压过 last_move
      - 同一组出牌只出现一次；动作类型/点数以 classify() 的识别为准
    """
    hand = list(hand_counts)
    found = {}                       # counts 元组 → (counts, 三元组)，天然去重

    def add(spec):
        counts = _counts_of(spec)
        key = tuple(counts)
        if key in found:
            return
        info = classify(counts)
        if info is None:             # 生成器只产出规范形，这里是防御性兜底
            return
        if last_move is None or beats(info, last_move):
            found[key] = (counts, info)

    ranks = [r for r in range(NUM_RANKS) if hand[r]]

    # 单张 / 对子 / 三张 / 炸弹 / 王炸
    for r in ranks:
        add({r: 1})
        if hand[r] >= 2:
            add({r: 2})
        if hand[r] >= 3:
            add({r: 3})
        if hand[r] >= 4:
            add({r: 4})
    if hand[13] and hand[14]:
        add({13: 1, 14: 1})

    # 三带一 / 三带对：翅膀是任意一张 / 任意一对（可含 2 和王）
    for r in ranks:
        if hand[r] < 3:
            continue
        for s in ranks:
            if s == r:
                continue
            add({r: 3, s: 1})
            if hand[s] >= 2:
                add({r: 3, s: 2})

    # 顺子（≥5 张连续单张）/ 连对（≥3 对连续）：上限到 A（索引 11）
    for start in range(12):
        for length in range(5, 13):
            end = start + length - 1
            if end > 11:
                break
            if all(hand[i] for i in range(start, end + 1)):
                add({i: 1 for i in range(start, end + 1)})
    for start in range(12):
        for length in range(3, 11):
            end = start + length - 1
            if end > 11:
                break
            if all(hand[i] >= 2 for i in range(start, end + 1)):
                add({i: 2 for i in range(start, end + 1)})

    # 四带二：四张 + 两单（任意两张，可同点、可含双王）或 两个不同点数的对子
    for q in ranks:
        if hand[q] < 4:
            continue
        pool = [(r, hand[r]) for r in ranks if r != q]
        for wing in _choose(2, pool):
            add(_merge({q: 4}, wing))
        pair_ranks = [r for r, n in pool if n >= 2]
        for w1, w2 in combinations(pair_ranks, 2):
            add(_merge({q: 4}, {w1: 2, w2: 2}))

    # 飞机（纯 / 带单 / 带对）：机体是连续的三张段，翅膀不用机体内的点数
    body_pool = [r for r in ranks if hand[r] >= 3 and r <= 11]
    for a in range(len(body_pool)):
        for b in range(a + 1, len(body_pool)):
            seg = body_pool[a:b + 1]
            if not _consecutive(seg):
                break
            g = len(seg)
            body = {r: 3 for r in seg}
            add(body)                                     # 纯飞机
            pool = [(r, hand[r]) for r in ranks if r not in seg]
            for wing in _choose(g, pool):                 # 带单：任意 g 张
                add(_merge(body, wing))
            pair_ranks = [r for r, n in pool if n >= 2]
            for wing_ranks in combinations(pair_ranks, g):     # 带对：g 个不同点数的对子
                add(_merge(body, {r: 2 for r in wing_ranks}))

    if last_move is not None:                                 # 只有跟牌才可以 PASS
        pass_counts = [0] * NUM_RANKS
        found[tuple(pass_counts)] = (pass_counts, (ComboType.PASS, 0, 0))
    return list(found.values())
