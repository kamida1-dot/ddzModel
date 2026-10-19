"""v2 编码 —— LSTM 版：静态块 + 公共动作历史。

与 v1（encoding.py，保留不动，服务已冻结的 MLP 模型和已打包的工具）的区别只有一处：
    v1 把历史压成「最近 12 手」的固定窗口（块 6），窗口外的信息永久丢失；
    v2 把整局的公共动作按时间顺序交给 LSTM 读，由网络自己决定记什么。

三样东西：
    静态块 static   169 + 41 维 = 210 维（v2.1 加了"人类基本功"四块，见下）
                    基础：自己手牌 60 + 底牌 15 + 上家出牌 90 + 各家剩几张 3 + 是否地主 1 = 169
                    追加（来自人类教学对照，见 docs/human_dims.md）：
                      剩余未知牌 15      —— 外面每个点数还剩几张（人类"记牌"的核心）
                      威胁度 3×5         —— 每家的剩牌档位 one-hot(报单/报双) + 是否我队友
                      牌权/节奏 3        —— 是否我领出 / 上一步是否我出 / 我连出几手
                      手牌结构 8         —— 单/对/三/炸数、最长连牌、2 数、王数、控制牌数
    动作帧 frame    93 维 = encode_action(90) + 相对地主的出牌人 one-hot(3)
                     （LSTM 的输入。出了什么牌、谁出的都是公开信息，不违反"不许作弊"）
    存储记录 record 21 维 = 出牌人 one-hot(3) + 点数计数(15) + (类型, 主点数, 长度)(3)
                     （采集时存这个，训练时由它还原 frame。特意**不做二次 classify**：
                       像 333444555 这种多解牌型，classify 可能给出另一种解释，
                       一旦还原出的 frame 和采集时喂给 LSTM 的不一样，训练与推理就悄悄错开）

铁律：只用该玩家真实能看到的信息（自己手牌 + 公开信息），不含对手手牌点数。
      —— 下面四块追加特征全部满足这条（都从"自己的手牌 + 公开的已出牌/剩牌数"推出来）。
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
    """剩余未知牌（15 维）：外面每个点数还剩几张。

    这是人类"记牌"的核心：全副牌里该点数有几张 − 自己手上的 − 已经打出的。
    它可以直接从公开信息算出来（自己手牌 + 出牌流水都是可见的），
    但让 LSTM 从几十帧里自己聚合出这个量非常吃样本 —— 这正是"缺基本功维度"的那一类。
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
    """威胁度（3×5 维）：每家的剩牌档位 + 是不是我的队友。

    人类教学里整套"配合"套路（报单/报双、地主剩一张怎么打、剩两张怎么打）
    都建立在"谁还剩几张"这个信号上。原来的 3 个连续标量（/20）太粗，
    这里给离散档位，并把"队友"标出来（农民才有队友，地主没有）。
    """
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
    """手牌结构（8 维）：人类"牌整不整 / 能不能几手走完"的粗代理。

    原始计数矩阵给了"有哪些牌"，但没给"这些牌能组成什么形状" ——
    单张多还是对子多、有没有连牌、控制牌（A/2/王）够不够，是两码事。
    """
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
    """信念块（2×15 维）：外面每个点数的牌，分别落在"下家 / 上家"手上的期望占比。

    均匀先验：外面每一张未知牌独立等概率落在某个对手手里，权重 = 该家的剩牌数。

        E[某家持有该点数 r 的张数] = 未知张数(r) × 该家剩牌数 / 两家剩牌数之和

    归一化仍除以全副该点数张数 —— 和"剩余未知牌"块同一尺度，网络好比较。

    它比"外面还剩几张"多一层信息：同样剩 3 张 2，一家只剩 1 张、另一家还剩 8 张，
    含义天差地别（该防谁、该压谁完全不同）。

    注意：这不是"学出来的后验"，而是**均匀先验下的边际分布** —— 显式信念状态的最简形式。
    它的优点是完全由公开信息推得（自己手牌 + 已出牌 + 两家剩几张），不碰对手点数。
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

    加这两块的动机，分别对应两条算法缺陷：

      · #2 信念状态 —— v2.1 只告诉网络"外面还剩几张"，没说"可能在哪家手上"。
        见 _belief_block：均匀先验下的边际分布，已经是显式信念状态的最简形式。

      · #3 对手身份 —— 训练时对手可能是池里的冻结快照，而 frame/静态块里都没有
        任何东西能表明"这一局对面是谁"。网络于是只能把 Q 对"对手是自己"和
        "对手是旧快照"两个分布求平均，目标方差被抬高、策略被拉平。这里把这个
        身份显式喂进来（1 位：0=纯自博弈，1=对面是冻结快照），Q 才不必再平均。

      · 部署时（手机端 / play.py）三家都是同一个网络，opp_frozen 恒为 0 ——
        正好对应训练里占多数的纯自博弈局，训练/推理语义一致。
    """
    vec = (encode_static_v21(game, player)
           + _belief_block(game, player)
           + [float(opp_frozen)])
    assert len(vec) == STATIC_DIM
    return vec


ENCODERS = {STATIC_DIM_BASE: encode_static_base,
            STATIC_DIM_V21: encode_static_v21,
            STATIC_DIM: encode_static}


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
