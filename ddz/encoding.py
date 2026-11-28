"""状态 / 动作编码 —— 把 Game 的局面翻译成神经网络能吃的固定长度向量（STATE_DIM=445，ACTION_DIM=90）。

铁律：编码绝不能包含对手手牌的具体点数 —— 只能用该玩家真实能看到的信息：自己手牌 + 公开信息。
"""
from env.card_type import ComboType
from env.cards import NUM_RANKS, RANK_VALUES

HAND_DIM = NUM_RANKS * 4        # 自己手牌：15 x 4
PLAYED_DIM = NUM_RANKS * 4      # 已出牌：15 x 4
BOTTOM_DIM = NUM_RANKS          # 底牌：15 维计数
MOVE_DIM = 14 + NUM_RANKS + 1   # 动作的结构信息：14 one-hot + 15 one-hot + 长度 1
CARD_DIM = NUM_RANKS * 4        # 动作的具体牌面：15 x 4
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


# ---------- 15x4 矩阵 ----------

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
    """把一手出牌编成 ACTION_DIM 维向量：结构信息（类型/主点数/长度）+ 具体牌面（counts 的 15x4）。

    counts、info 就是 legal_moves() 返回的动作的两部分；牌面不能省，否则不同牌面会编成同一向量。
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
    """最近一次真正出牌（非 PASS）的 counts —— game.last_move 不含具体牌面，只能回流水反查。"""
    for _, counts in reversed(history):
        if any(counts):
            return counts
    return [0] * NUM_RANKS


def _seq_block(history, player):
    """最近 SEQ_LEN 手的出牌流水（旧 → 新），每手 = 15 计数 /4 + 3 相对座位 one-hot。

    不足的在前面补全 0 行（连座位位都是 0，与真·PASS 区分）；座位以 player 为原点取相对座位，与块 5 排列一致。
    """
    recent = history[-SEQ_LEN:]
    vec = [0.0] * ((SEQ_LEN - len(recent)) * SEQ_STEP_DIM)      # 前面补空
    for pid, counts in recent:
        seat = [0.0] * 3
        seat[(pid - player) % 3] = 1.0
        vec += [n / 4.0 for n in counts] + seat
    return vec


# ---------- 状态编码 ----------

def encode_state(game, player):
    """把 game 的局面（以 player 的视角）编成 STATE_DIM 维向量（块顺序 = 常量定义顺序）。"""
    vec = []

    # ---- 块 1（示例）：自己手牌 —— 计数数组直接套 _to_matrix ----
    vec += _to_matrix(game.hands[player])

    # ---- 块 2：已出牌 ----
    played = [0] * 15
    for _, counts in game.history:
        for r in range(15):
            played[r] += counts[r]
    vec += _to_matrix(played)

    # ---- 块 3：底牌 ----
    vec += [n / 4.0 for n in game.bottom]
    # ---- 块 4：上家出牌 —— 直接复用 encode_action（v2 起含具体牌面）----
    # 新一轮领出（last_move 为 None）按 PASS 编码：一个槽位同时表达两种局面
    if game.last_move is None:
        vec += encode_action([0] * NUM_RANKS, (ComboType.PASS, 0, 0))
    else:
        vec += encode_action(_last_play_counts(game.history), game.last_move)

    # ---- 块 5：三家剩几张 ----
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