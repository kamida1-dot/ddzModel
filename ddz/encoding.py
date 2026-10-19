"""状态 / 动作编码 —— 把 Game 的局面翻译成神经网络能吃的固定长度向量。

为什么需要这一步：
    神经网络只吃数字，而且长度必须固定。编码决定"网络能看到什么信息"：
    给少了学不动，给多了是噪声。这一步属于特征工程，比网络结构更决定上限。

设计（v2，以"当前行动的玩家"为视角）：

    状态向量 STATE_DIM = 445，由 7 块顺序拼接：
    ┌──────────────────┬──────┬──────────────────────────────────────────────┐
    │ 块                │ 维度  │ 含义                                        │
    ├──────────────────┼──────┼──────────────────────────────────────────────┤
    │ 自己手牌           │  60  │ 15 点数 x 4 张的 0/1 矩阵（有几张就几个 1）   │
    │ 已出牌(三家合并)    │  60  │ 同上格式；把 history 里所有出牌逐点数累加      │
    │ 底牌               │  15  │ 15 维计数 /4（公开信息：地主确定后人人可见）   │
    │ 上家出牌           │  90  │ 牌型 14 + 主点数 15 + 长度 1 + 具体牌面 60    │
    │ 各家剩几张          │   3  │ [自己, 下家, 上家] 的剩余张数 /20（行动者视角）│
    │ 出牌流水(最近 12 手) │ 216  │ 每手 = 15 计数/4 + 3 相对座位；旧→新，保序     │
    │ 是否地主           │   1  │ 1.0 = 自己现在是地主                         │
    └──────────────────┴──────┴──────────────────────────────────────────────┘

    动作向量 ACTION_DIM = 90：
        牌型 one-hot 14 + 主点数 one-hot 15 + 长度 1 + 具体牌面 15x4 = 90
    （长度参数：顺子=张数、连对=对数、飞机=组数、其余=1；全部除以 12 归一化）

    阶段 3 训练时：网络输入 = 状态向量 ⊕ 动作向量（445+90=535 维），输出该动作的 Q 值。

v2 相比 v1 改了什么（两处都是"信息丢失"问题）：
    1) 动作向量 v1 只有 (类型, 主点数, 长度)，"三带一"带的是 3 还是 4 完全编不出来——
       同一个向量对应几百种不同牌面，网络学到的标签是自相矛盾的。v2 把 counts 的
       15x4 牌面补上，动作 → 向量重新变成一一对应。
    2) 状态向量的"已出牌"块是逐点数**累加**的，加法交换律把"谁先出、谁后出"抹平了，
       模型看不到出牌顺序，也就没法从"某家还剩几张 + 他出过什么"推出他手里剩什么。
       v2 追加块 6「出牌流水」：最近 12 手按时间顺序排列 —— 累加块给"全局总和"，
       流水块给"顺序"，两者互补。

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
MOVE_DIM = 14 + NUM_RANKS + 1   # 动作的结构信息：14 one-hot + 15 one-hot + 长度 1
CARD_DIM = NUM_RANKS * 4        # 动作的具体牌面：15 x 4（这就是 v1 缺的那块）
ACTION_DIM = MOVE_DIM + CARD_DIM                     # 30 + 60 = 90

SEQ_LEN = 12                    # 出牌流水的窗口长度：最近 12 手
SEQ_STEP_DIM = NUM_RANKS + 3    # 每手 = 15 维点数计数 + [自己/下家/上家] one-hot
SEQ_DIM = SEQ_LEN * SEQ_STEP_DIM                     # 12 x 18 = 216

COUNTS_DIM = 3                  # 各家剩牌数
ROLE_DIM = 1                    # 是否地主

STATE_DIM = (HAND_DIM + PLAYED_DIM + BOTTOM_DIM + ACTION_DIM
             + COUNTS_DIM + SEQ_DIM + ROLE_DIM)      # 445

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


# ---------- 动作编码 ----------

def encode_action(counts, info):
    """把一手出牌编成 ACTION_DIM 维向量。

    参数：counts、info 就是 legal_moves() 返回的动作的两部分。
    结构信息（类型 / 主点数 / 长度）+ 具体牌面（counts 的 15x4）：
      - 前者说"这是个三带一，主牌是 5"
      - 后者说"带的是哪两张"：不给它，"三带一 5 带 3" 和 "三带一 5 带 4"
        会编成同一个向量，网络没法区分，标签自相矛盾。
    """
    type_vec = [0.0] * 14
    type_vec[info[0]] = 1.0                          # 类型 one-hot，下标=枚举值

    rank_vec = [0.0] * NUM_RANKS
    idx = _RANK_VALUE_TO_INDEX.get(info[1])          # PASS 查不到 → 保持全 0
    if idx is not None:
        rank_vec[idx] = 1.0

    length_vec = [info[2] / 12.0]                    # 长度归一到 0~1

    vec = type_vec + rank_vec + length_vec + _to_matrix(counts)   # 具体牌面
    assert len(vec) == ACTION_DIM
    return vec


# ---------- 出牌流水的小工具 ----------

def _last_play_counts(history):
    """最近一次真正出牌（非 PASS）的 counts。

    为什么要反查 history：game.last_move 只有 (类型, 主点数, 长度)，
    不含那手牌的具体点数 —— 想编牌面只能回流水里找原样的 counts。
    """
    for _, counts in reversed(history):
        if any(counts):
            return counts
    return [0] * NUM_RANKS


def _seq_block(history, player):
    """最近 SEQ_LEN 手的出牌流水，按时间顺序（旧 → 新），不足的在前面补 0。

    每手 = 15 维点数计数 /4 + 3 维相对座位 one-hot [自己, 下家, 上家]。
    这块专治"累加块丢顺序"：加法看不出先后，窗口按位置排就看得出来。

    补位行整行全 0（连座位位都是 0），与真·PASS（座位位有 1、计数全 0）区分开。
    座位用相对视角而不是绝对 id：第 i 手是谁由 (landlord + i) % 3 决定，
    换算成以 player 为原点的相对座位，跟块 5 的排列保持一致。
    """
    recent = history[-SEQ_LEN:]
    vec = [0.0] * ((SEQ_LEN - len(recent)) * SEQ_STEP_DIM)      # 前面补空
    for pid, counts in recent:
        seat = [0.0] * 3
        seat[(pid - player) % 3] = 1.0
        vec += [n / 4.0 for n in counts] + seat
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
    # ---- 块 4：上家出牌 —— 直接复用 encode_action（v2 起含具体牌面）----
    # 新一轮领出（last_move 为 None）按 PASS 编码：一个槽位同时表达两种局面
    if game.last_move is None:
        vec += encode_action([0] * NUM_RANKS, (ComboType.PASS, 0, 0))
    else:
        vec += encode_action(_last_play_counts(game.history), game.last_move)

    # ---- 块 5（作业）：三家剩几张 ----
    # 提示：按 [自己, 下家, 上家] 排列（下家 = (player+1)%3）；每项 sum(hand)/20。
    me   = player
    down = (player + 1) % 3
    up   = (player + 2) % 3
    vec += [sum(game.hands[me]) / 20.0,
            sum(game.hands[down]) / 20.0,
            sum(game.hands[up]) / 20.0]
    
    # ---- 块 6：出牌流水（最近 SEQ_LEN 手，保序）----
    vec += _seq_block(game.history, player)

    # ---- 块 7：是否地主 ----
    vec += [1.0 if player == game.landlord else 0.0]

    assert len(vec) == STATE_DIM
    return vec