"""状态 / 动作编码 —— 把 Game 的局面翻译成神经网络能吃的固定长度向量。

为什么需要这一步：
    神经网络只吃数字，而且长度必须固定。编码决定"网络能看到什么信息"：
    给少了学不动，给多了是噪声。这一步属于特征工程，比网络结构更决定上限。

设计（v1，以"当前行动的玩家"为视角）：

    状态向量 STATE_DIM = 169，由 6 块顺序拼接：
    ┌────────────────┬──────┬────────────────────────────────────────────┐
    │ 块              │ 维度  │ 含义                                       │
    ├────────────────┼──────┼────────────────────────────────────────────┤
    │ 自己手牌        │  60  │ 15 点数 x 4 张的 0/1 矩阵（有几张就几个 1）  │
    │ 已出牌(三家合并) │  60  │ 同上格式；把 history 里所有出牌逐点数累加     │
    │ 底牌            │  15  │ 15 维计数 /4（公开信息：地主确定后人人可见）  │
    │ 上家出牌        │  30  │ 牌型 one-hot 14 + 主点数 one-hot 15 + 长度 1 │
    │ 各家剩几张      │   3  │ [自己, 下家, 上家] 的剩余张数 /20（行动者视角）│
    │ 是否地主        │   1  │ 1.0 = 自己现在是地主                        │
    └────────────────┴──────┴────────────────────────────────────────────┘

    动作向量 ACTION_DIM = 30，与"上家出牌"完全同构：
        牌型 one-hot 14 + 主点数 one-hot 15 + 长度 1
    （长度参数：顺子=张数、连对=对数、飞机=组数、其余=1；全部除以 12 归一化）

    阶段 3 训练时：网络输入 = 状态向量 ⊕ 动作向量（169+30=199 维），输出该动作的 Q 值。

本文件的"示例 + 作业"结构：
    已给好的示例:
      - _to_matrix()：计数数组 → 15x4 摊平 —— 块 1 的写法样板
      - encode_action()：one-hot + 归一化 —— 动作编码的完整示例
      - encode_state() 的块 1、块 4 —— 示范"直接套用"和"复用"两种写法
    你的作业（4 处，代码里标了 TODO）：
      - 块 2 已出牌、块 3 底牌、块 5 剩牌数、块 6 是否地主
    验收：python -m pytest tests/test_encoding.py -q
      现在应有 4 个红（对应 4 处作业），填完即全绿。

铁律：编码绝不能包含对手手牌的具体点数（不许作弊）——
      只能用该玩家真实能看到的信息：自己手牌 + 公开信息。
"""
from env.card_type import ComboType
from env.cards import NUM_RANKS, RANK_VALUES

HAND_DIM = NUM_RANKS * 4        # 自己手牌：15 x 4
PLAYED_DIM = NUM_RANKS * 4      # 已出牌：15 x 4
BOTTOM_DIM = NUM_RANKS          # 底牌：15 维计数
MOVE_DIM = 14 + NUM_RANKS + 1   # 动作/上家出牌：14 one-hot + 15 one-hot + 长度 1
COUNTS_DIM = 3                  # 各家剩牌数
ROLE_DIM = 1                    # 是否地主

STATE_DIM = HAND_DIM + PLAYED_DIM + BOTTOM_DIM + MOVE_DIM + COUNTS_DIM + ROLE_DIM   # 169
ACTION_DIM = MOVE_DIM                                                                # 30

# 点数值 → 点数索引 的反查表：3→0 … A→11，2→12，小王→13，大王→14
# （PASS 的主点数是 0，不在表里，查不到就表示"没有主点数"）
_RANK_VALUE_TO_INDEX = {v: i for i, v in enumerate(RANK_VALUES)}


# ---------- 示例 1：15x4 矩阵的写法 ----------

def _to_matrix(counts):
    """15 个计数 → 60 个数（15x4 摊平）：每个点数前 counts[r] 个槽位填 1.0。

    例：counts[r] == 3 → 该行 [1, 1, 1, 0]
    """
    vec = []
    for n in counts:
        for k in range(4):
            vec.append(1.0 if k < n else 0.0)
    return vec


# ---------- 示例 2：动作编码（完整示例，照着写你的作业）----------

def encode_action(counts, info):
    """把一手出牌编成 ACTION_DIM 维向量。

    参数：counts、info 就是 legal_moves() 返回的动作的两部分。
    注意：v1 的动作向量只用 (类型, 主点数, 长度)，不含具体牌面；
          counts 参数留作 v2 扩展（想编码具体牌面时再用）。
    """
    type_vec = [0.0] * 14
    type_vec[info[0]] = 1.0                          # 类型 one-hot，下标=枚举值

    rank_vec = [0.0] * NUM_RANKS
    idx = _RANK_VALUE_TO_INDEX.get(info[1])          # PASS 查不到 → 保持全 0
    if idx is not None:
        rank_vec[idx] = 1.0

    length_vec = [info[2] / 12.0]                    # 长度归一到 0~1

    vec = type_vec + rank_vec + length_vec
    assert len(vec) == ACTION_DIM
    return vec


# ---------- 状态编码：示例 2 块 + 作业 4 块 ----------

def encode_state(game, player):
    """把 game 的局面（以 player 的视角）编成 STATE_DIM 维向量。

    6 块的顺序见模块文档的表格。
    """
    vec = []

    # ---- 块 1（示例）：自己手牌 —— 计数数组直接套 _to_matrix ----
    vec += _to_matrix(game.hands[player])

    # ---- 块 2（作业）：已出牌 ----
    # 提示：game.history 是 [(玩家 id, counts), ...]（PASS 是全 0，不影响）；
    #       先建长度 15 的累计数组逐笔累加，再套 _to_matrix。
    played = [0] * 15
    for _, counts in game.history:
        for r in range(15):
            played[r] += counts[r]
    vec += _to_matrix(played)

    # ---- 块 3（作业）：底牌 ----
    # 提示：game.bottom 就是计数数组；计数类要除以常数归一到 0~1（参照布局表的 /4）。
    vec += [n / 4.0 for n in game.bottom]
    # ---- 块 4（示例）：上家出牌 —— 与动作同构，直接复用 encode_action ----
    # 新一轮领出（last_move 为 None）按 PASS 编码：一个槽位同时表达两种局面
    last = game.last_move if game.last_move is not None else (ComboType.PASS, 0, 0)
    vec += encode_action([0] * NUM_RANKS, last)

    # ---- 块 5（作业）：三家剩几张 ----
    # 提示：按 [自己, 下家, 上家] 排列（下家 = (player+1)%3）；每项 sum(hand)/20。
    me   = player
    down = (player + 1) % 3
    up   = (player + 2) % 3
    vec += [sum(game.hands[me]) / 20.0,
            sum(game.hands[down]) / 20.0,
            sum(game.hands[up]) / 20.0]
    
    # ---- 块 6（作业）：是否地主 ----
    # 提示：player == game.landlord → 1.0，否则 0.0。
    vec += [1.0 if player == game.landlord else 0.0]

    assert len(vec) == STATE_DIM
    return vec