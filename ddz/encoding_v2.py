"""v2 编码 —— LSTM 版：静态块 + 公共动作历史（v1 把历史压成固定 12 手窗口，v2 交给 LSTM 读整局）。

铁律：只用该玩家真实能看到的信息（自己手牌 + 公开信息），不含对手手牌点数；record 不做二次 classify（还原出的 frame 必须与采集时喂给 LSTM 的一致）。
"""
import numpy as np

from encoding import (ACTION_DIM, BOTTOM_DIM, COUNTS_DIM, HAND_DIM, ROLE_DIM,
                      _RANK_VALUE_TO_INDEX, _last_play_counts, _to_matrix, encode_action)
from env.card_type import ComboType
from env.cards import NUM_RANKS

UNKNOWN_DIM = NUM_RANKS                              # 剩余未知牌：15 维计数（外面还剩几张）
THREAT_DIM = 3 * 5                                   # 每家 4 档位 + 1 个"是否我队友"
TEMPO_DIM = 3                                        # 牌权/节奏
STRUCT_DIM = 8                                       # 手牌结构
BELIEF_DIM = 2 * NUM_RANKS                           # 信念块：未知牌落在"下家/上家"手上的期望占比
OPP_DIM = 1                                          # 对手身份：这一局我的对手是不是冻结快照

STATIC_DIM_BASE = (HAND_DIM + BOTTOM_DIM + ACTION_DIM + COUNTS_DIM + ROLE_DIM)      # 169（v2.0）
STATIC_DIM_V21 = (STATIC_DIM_BASE + UNKNOWN_DIM + THREAT_DIM + TEMPO_DIM + STRUCT_DIM)   # 210（v2.1）
STATIC_DIM = STATIC_DIM_V21 + BELIEF_DIM + OPP_DIM                                 # 241（v2.2，当前版本）

# 各块在静态向量里的起始下标（测试和别处要切片时用这些常量，别手算，容易差一位）
CORE_DIM = HAND_DIM + BOTTOM_DIM + ACTION_DIM + COUNTS_DIM            # 168（不含角色位）
UNKNOWN_AT = CORE_DIM
THREAT_AT = UNKNOWN_AT + UNKNOWN_DIM
TEMPO_AT = THREAT_AT + THREAT_DIM
STRUCT_AT = TEMPO_AT + TEMPO_DIM
ROLE_AT = STRUCT_AT + STRUCT_DIM                                       # 209（角色位，v2.1 布局里在末尾）
BELIEF_AT = STATIC_DIM_V21                                             # 210（信念块：v2.2 排在角色位之后）
OPP_AT = BELIEF_AT + BELIEF_DIM                                        # 240（对手身份位）

FRAME_DIM = ACTION_DIM + 3                                                # 93
SEQ_STEP_DIM = 3 + NUM_RANKS + 3                                          # 21

# 点数值 → 点数索引 的 numpy 反查表（0 是 PASS，查不到 → -1）
_RANK_LUT = np.full(18, -1, dtype=np.int64)
for _v, _i in _RANK_VALUE_TO_INDEX.items():
    _RANK_LUT[_v] = _i


def _static_core(game, player):
    """静态块的前 168 维（不含角色位）：手牌 / 底牌 / 上家出牌 / 各家剩几张。"""
    vec = []
    vec += _to_matrix(game.hands[player])                        # 自己手牌（60）
    vec += [n / 4.0 for n in game.bottom]                        # 底牌（15）
    if game.last_move is None:                                   # 上家出牌（90）
        vec += encode_action([0] * NUM_RANKS, (ComboType.PASS, 0, 0))
    else:
        vec += encode_action(_last_play_counts(game.history), game.last_move)
    me, down, up = player, (player + 1) % 3, (player + 2) % 3
    vec += [sum(game.hands[me]) / 20.0,                          # 各家剩几张（3）
            sum(game.hands[down]) / 20.0,
            sum(game.hands[up]) / 20.0]
    return vec


def _unknown_block(game, player):
    """剩余未知牌（15 维）：全副牌张数 − 自己手上的 − 已经打出的，人类"记牌"的核心。

    底牌不用再减：那三张已经在地主手里，对"外面"来说确实还没被打出。
    """
    total = [4] * NUM_RANKS
    total[13] = total[14] = 1                                    # 小王/大王各一张
    seen = [0] * NUM_RANKS
    for _, counts in game.history:
        for r in range(NUM_RANKS):
            seen[r] += counts[r]
    return [(total[r] - game.hands[player][r] - seen[r]) / total[r]
            for r in range(NUM_RANKS)]


def _threat_block(game, player):
    """威胁度（3×5 维）：每家剩牌档位 one-hot（>5 / 3~5 / 2 / 1 张）+ 是否我队友（农民才有队友）。"""
    vec = []
    for s in range(3):                                           # 固定 [自己, 下家, 上家]
        n = sum(game.hands[s])
        lvl = 0 if n > 5 else (1 if n >= 3 else (2 if n == 2 else 3))
        vec += [1.0 if lvl == k else 0.0 for k in range(4)]       # 档位：>5 / 3~5 / 2 张 / 1 张
        teammate = (game.landlord != player and s != player and s != game.landlord)
        vec.append(1.0 if teammate else 0.0)                      # 是否我队友（农民独有的概念）
    return vec


def _tempo_block(game, player):
    """牌权/节奏（3 维）：把人类"出牌权 > 盲目出牌"那条经验的显式化。"""
    leading = 1.0 if game.last_move is None else 0.0              # 我是不是这一轮的领出方
    last_is_me = 1.0 if game.last_player == player else 0.0
    streak = 0                                                    # 我连续出了几手（牌权在我手里多久）
    for pid, _ in reversed(game.history):
        if pid != player:
            break
        streak += 1
    return [leading, last_is_me, min(streak, 10) / 10.0]


def _struct_block(game, player):
    """手牌结构（8 维）：单/对/三/炸数、最长连牌、2 数、王数、控制牌数 —— "牌整不整"的粗代理。"""
    hand = game.hands[player]
    singles = sum(1 for n in hand if n == 1)
    pairs = sum(1 for n in hand if n == 2)
    triples = sum(1 for n in hand if n == 3)
    quads = sum(1 for n in hand if n == 4)
    best = cur = 0                                                # 最长连牌跨度（只算 3~A）
    for r in range(12):
        cur = cur + 1 if hand[r] >= 1 else 0
        best = max(best, cur)
    control = hand[11] + hand[12] + hand[13] + hand[14]           # A / 2 / 大小王
    return [singles / 20.0, pairs / 20.0, triples / 20.0, quads / 20.0,
            best / 12.0, hand[12] / 4.0,
            (hand[13] + hand[14]) / 2.0, control / 8.0]


def _belief_block(game, player):
    """信念块（2×15 维）：外面每个点数的牌落在"下家/上家"手上的期望占比（均匀先验下的边际分布）。

    E[某家持有 r] = 未知张数(r) × 该家剩牌数 / 两家剩牌数之和；归一化除以全副该点数张数，与"剩余未知牌"块同尺度。
    """
    total = [4] * NUM_RANKS
    total[13] = total[14] = 1
    seen = [0] * NUM_RANKS
    for _, counts in game.history:
        for r in range(NUM_RANKS):
            seen[r] += counts[r]
    unknown = [max(0, total[r] - game.hands[player][r] - seen[r]) for r in range(NUM_RANKS)]

    down, up = (player + 1) % 3, (player + 2) % 3
    sizes = (sum(game.hands[down]), sum(game.hands[up]))
    denom = sizes[0] + sizes[1]
    if denom <= 0:                                               # 两家都没牌了：退化，别除零
        return [0.0] * BELIEF_DIM
    vec = []
    for n_s in sizes:
        share = n_s / denom
        vec += [unknown[r] * share / total[r] for r in range(NUM_RANKS)]
    return vec


def encode_static_v21(game, player, **_ctx):
    """v2.1 的静态块（210 维）= 基础 168 + 追加 41 + 角色位。

    **_ctx 只是为了和当前版本共用调用签名（对手身份那种维度 v2.1 里没有）。
    """
    vec = (_static_core(game, player)
           + _unknown_block(game, player)
           + _threat_block(game, player)
           + _tempo_block(game, player)
           + _struct_block(game, player))
    vec += [1.0 if player == game.landlord else 0.0]              # 是否地主（1）
    assert len(vec) == STATIC_DIM_V21
    return vec


def encode_static_base(game, player, **_ctx):
    """v2.0 的静态块（169 维，只有基础块）。

    只为两件事存在：加载冻结的那份旧权重、以及做"加特征前"的对照。
    """
    vec = _static_core(game, player) + [1.0 if player == game.landlord else 0.0]
    assert len(vec) == STATIC_DIM_BASE
    return vec


def encode_static(game, player, opp_frozen=0.0, **_ctx):
    """当前版本的静态块（241 维）= v2.1 的 210 + 信念块 30 + 对手身份 1。

    opp_frozen: 0 = 纯自博弈、1 = 对面是冻结快照；部署时三家都是同一个网络，恒为 0，训练/推理语义一致。
    """
    vec = (encode_static_v21(game, player)
           + _belief_block(game, player)
           + [float(opp_frozen)])
    assert len(vec) == STATIC_DIM
    return vec


DOUZERO_Z_DIM = 5 * 162                                  # DouZero 最近 15 手 → 5×162
STATIC_DIM_V23 = STATIC_DIM + DOUZERO_Z_DIM              # 241 + 810 = 1051


def encode_static_v23(game, player, opp_frozen=0.0, **_ctx):
    """v2.3 静态块 = 241 维 + DouZero 式动作序列块（5×162 = 810），z 编码与 DouZero obs 逐位一致。"""
    from agents.douzero_agent import _action_seq_array, counts_to_dz   # 延迟导入避免循环

    vec = encode_static(game, player, opp_frozen=opp_frozen)
    seq = [counts_to_dz([int(x) for x in counts]) for _, counts in game.history]
    z = _action_seq_array(seq).reshape(-1)
    return np.concatenate([np.asarray(vec, dtype=np.float32), z])


ENCODERS = {STATIC_DIM_BASE: encode_static_base,
            STATIC_DIM_V21: encode_static_v21,
            STATIC_DIM: encode_static,
            STATIC_DIM_V23: encode_static_v23}


def encoder_for(net):
    """按网络的静态块宽度挑编码器 —— 旧权重(169)、新权重(210) 都不会静默错配。"""
    width = getattr(net, "static_dim", STATIC_DIM)
    if width not in ENCODERS:
        raise ValueError(f"网络的静态块宽度是 {width}，没有对应编码器"
                         f"（支持 {sorted(ENCODERS)}）—— 权重和编码版本对不上")
    return ENCODERS[width]


def record_of_move(pid, counts, info, landlord):
    """一手动作 → 存储记录（21 维）。"""
    seat = [0.0, 0.0, 0.0]
    seat[(pid - landlord) % 3] = 1.0
    return (seat
            + [float(n) for n in counts]
            + [float(info[0]), float(info[1]), float(info[2])])


def frame_from_record(rec):
    """存储记录 → LSTM 帧（93 维）。可读版参考实现（生产走下面的向量化版）。"""
    counts = list(rec[3:3 + NUM_RANKS])
    info = (int(rec[3 + NUM_RANKS]), rec[4 + NUM_RANKS], rec[5 + NUM_RANKS])
    return encode_action(counts, info) + [rec[0], rec[1], rec[2]]


def frames_from_records_np(recs):
    """[L, 21] → [L, 93] 的向量化实现（采集时每步重放、训练时按批重放都用它）。

    必须与 frame_from_record 逐位一致 —— tests/test_encoding_v2.py 盯着这条。
    """
    recs = np.asarray(recs, dtype=np.float32).reshape(-1, SEQ_STEP_DIM)
    l = recs.shape[0]
    counts = recs[:, 3:18].astype(np.int64)
    type_i = recs[:, 18].astype(np.int64)
    rank_v = recs[:, 19].astype(np.int64)
    length = recs[:, 20]

    type_vec = np.zeros((l, 14), dtype=np.float32)               # 类型 one-hot
    type_vec[np.arange(l), type_i] = 1.0
    rank_vec = np.zeros((l, NUM_RANKS), dtype=np.float32)        # 主点数 one-hot
    ri = _RANK_LUT[rank_v]                                       # PASS 的主点数 0 → -1
    hit = ri >= 0
    rank_vec[np.arange(l)[hit], ri[hit]] = 1.0
    length_vec = (length / 12.0).astype(np.float32).reshape(l, 1)
    cards = (np.arange(4, dtype=np.int64)[None, None, :]
             < counts[:, :, None]).astype(np.float32).reshape(l, NUM_RANKS * 4)
    return np.concatenate([type_vec, rank_vec, length_vec, cards, recs[:, :3]], axis=1)
