"""v2 自博弈采集 —— 静态块编码 + LSTM 读整条公共动作历史；对手局只收 learner 决策。

样本结构：(static 169/210 float32, records [L,21] float32, action 90 float32, G float)；对手池复用 v1 的 OpponentPool。
"""
import copy
import random

import numpy as np

from agents.lstm_agent import LSTMAgent, observe_all
from encoding import encode_action
from encoding_v2 import SEQ_STEP_DIM, encoder_for, record_of_move
from env.game import Game


def lambda_targets(samples, total_steps, payoffs, gamma, lam):
    """按**座位分链**反向递推 λ-return，返回与 samples 等长、按下标对齐的目标列表。

    samples 每条 = (step, static, recs, action, player, V)；链尾 G = γ^(N-1-step)·z[p]，其余 G_k = γ^(step_{k+1}-step_k)·[(1-λ)·V_{k+1} + λ·G_{k+1}]；k+1 必须是**同一座位**的下一次决策；λ=1 退化为纯 MC。
    """
    targets = [0.0] * len(samples)
    chains = {}                                    # 座位 p → 该座位的样本下标（时间序）
    for idx, sample in enumerate(samples):
        chains.setdefault(sample[4], []).append(idx)

    for player, idxs in chains.items():
        g = 0.0
        for j in range(len(idxs) - 1, -1, -1):
            k = idxs[j]
            step_k = samples[k][0]
            if j == len(idxs) - 1:
                n = total_steps - 1 - step_k       # 本座位最后一次决策 → 终局
                g = (gamma ** n) * payoffs[player]
            else:
                k_next = idxs[j + 1]               # 同一座位的下一次决策（不是时间序下一条）
                n = samples[k_next][0] - step_k
                g = (gamma ** n) * ((1.0 - lam) * samples[k_next][5] + lam * g)
            targets[k] = g
    return targets


def collect_episode_lstm(net, device, epsilon, gamma, seed=None, pool=None, opponent_prob=0.0,
                         lam=1.0, douzero_prob=0.0, douzero_agent=None,
                         douzero_landlord_prob=0.6667):
    """自博弈一整局，返回按时间顺序的样本列表。

    三类局互斥，优先级：DouZero 剧本对练（douzero_prob；剧本 A/B 由 douzero_landlord_prob 定）> 快照对手（opponent_prob，与 v1 同款）> 纯自博弈；只收 learner 的决策进训练集。lam 为 λ-return 的 λ（λ=1 退化为纯 MC），递推严格按座位分链（见 lambda_targets）。
    """
    game = Game(seed=seed)
    rng = random.Random(seed)
    encode = encoder_for(net)                            # 按权重宽度挑静态块编码器（169/210）

    # --- 这一局三家各用谁的策略（权重和 ε 都要按座位分开）---
    seat_nets = [net, net, net]
    seat_eps = [epsilon, epsilon, epsilon]
    opp_frozen = 0.0                                   # 对手身份位：这局对面是不是冻结对手
    use_douzero = douzero_agent is not None and rng.random() < douzero_prob
    if use_douzero:
        # 剧本对练局：模型侧 vs DouZero 侧。先读发牌定好的地主，再按剧本摆人
        if rng.random() < douzero_landlord_prob:
            learner_seats = {game.landlord}                              # 剧本 A：模型地主
        else:
            learner_seats = {p for p in range(3) if p != game.landlord}  # 剧本 B：模型双农民
        opp_frozen = 1.0
    elif pool is not None and len(pool) and rng.random() < opponent_prob:
        learner_seat = rng.randrange(3)
        opp_state, opp_eps = pool.sample(rng)          # 快照自带它那一刻的 ε，不跟全局 ε 走
        opp_net = copy.deepcopy(net)
        opp_net.load_state_dict(opp_state)
        opp_net.eval()
        seat_nets = [net if p == learner_seat else opp_net for p in range(3)]
        seat_eps = [epsilon if p == learner_seat else opp_eps for p in range(3)]
        opp_frozen = 1.0
    # 只收"当前网络自己做的决策"进训练集：纯自博弈局三家决策全收（同一个 net）；
    # DouZero 对练局只收 learner_seats 里的（冻结对手的 (s, a) 是另一套策略的行为，不能当 net 的样本）。
    if not use_douzero:
        learner_seats = {p for p in range(3) if seat_nets[p] is net}

    # opp_frozen 只对 learner 座位有意义：决策打分和入库样本必须看到同一个值；
    # 冻结对手座位（决策不进样本）给默认 0；DouZero 座位不是 LSTMAgent，只实现 choose。
    agents = []
    for p in range(3):
        if use_douzero and p not in learner_seats:
            agents.append(douzero_agent)
        else:
            agents.append(LSTMAgent(seat_nets[p], device=device, epsilon=seat_eps[p],
                                    seed=seed + 7 * p,
                                    opp_frozen=opp_frozen if p in learner_seats else 0.0))

    records = []                     # 本局公共动作历史（21 维/手；第 i 条样本正好带着 i 手）
    samples = []                     # [(局内手序, static, records 副本, action, player, 该点 V)]
    step = 0                         # 本局第几手（含 PASS）
    while not game.is_over():
        p = game.current_player()
        action = agents[p].choose(game)                 # 顺手记下该点 V=max_a Q(s,a)
        counts, info = action
        if p in learner_seats:
            static = encode(game, p, opp_frozen=opp_frozen)   # 必须在 step 之前编码
            samples.append((step, static, list(records), encode_action(counts, info), p,
                            agents[p].last_q))
        records.append(record_of_move(p, counts, info, game.landlord))   # 这一手进历史
        observe_all(agents, p, counts, info, game.landlord)    # 三家也各自记进自己的历史
        game.step(action)
        step += 1

    total_steps = step                                  # 本局总手数
    z = game.payoffs()                                  # 长度 3，按玩家 id 排

    targets = lambda_targets(samples, total_steps, z, gamma, lam)

    return [(np.asarray(st, dtype=np.float32),
             np.asarray(recs, dtype=np.float32).reshape(-1, SEQ_STEP_DIM),
             np.asarray(act, dtype=np.float32),
             targets[k])
            for k, (_, st, recs, act, _, _) in enumerate(samples)]
