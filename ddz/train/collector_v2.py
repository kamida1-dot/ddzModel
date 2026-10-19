"""v2 自博弈采集 —— 与 v1 的差别：

    1) 编码换成静态块（去掉了 v1 的 12 手流水窗口）；
    2) 每一步的记忆由 LSTM 读整条公共动作历史算出来，而不是固定窗口；
    3) 样本多了"到该步为止的公共动作记录"这一项；
    4) 对手局只收"当前网络自己做的决策"，冻结对手的 (s, a) 不进训练集。

回报折算（DMC 的数学心脏）与 v1 完全相同：G_i = γ^(N-1-i) · z[该步玩家]。
对手池复用 v1 的 OpponentPool（同一套"冻结历史快照"的思路）。

样本结构：
    (static 169/210 float32, records [L,21] float32, action 90 float32, G float)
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

    samples 的每条 = (step, static, recs, action, player, V)，按局内时间序排列，
    自博弈局里混着三家的决策。对每个座位 p 的决策链 k_1 < k_2 < ... < k_m：

        G_{k_m} = γ^(N-1-step_m) · z[p]
        G_{k_j} = γ^(step_{j+1}-step_j) · [ (1-λ)·V_{k_{j+1}} + λ·G_{k_{j+1}} ]

    折扣基准始终是整局手数 N（相邻决策点之间隔着对手的手，n 自然把它算进去），
    对手局与自博弈局的 γ 语义一致。λ=1 时逐位退化为纯 MC。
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
                         lam=1.0):
    """自博弈一整局，返回按时间顺序的样本列表。

    pool / opponent_prob：给对手池就启用"历史快照当对手"（与 v1 同款）：
      以 opponent_prob 的概率这一局变成对手局 —— 当前网络随机坐一个座位，
      另两家用同一个抽出来的冻结快照；其余情况三家都用当前网络。

    lam —— λ-return 的 λ。目标不再「只用终局得分折算」，而是沿**每个玩家自己的
      决策链**反向递推，把链条下一环的 Q 最大值拿来自举：

          G_k = γ^{n_k} · [ (1-λ)·V(s_{k+1}) + λ·G_{k+1} ]
          V(s_{k+1}) = max_a Q(s_{k+1}, a)；链尾取终局得分 z[p]

      关键：k+1 必须是**同一个座位 p 的下一次决策**，不能是时间序上的下一条样本。
      samples 按时间混着三家，而 V 是视角依赖的 —— 对手视角的 V 估计的是对手自己的
      支付 z[p']，零和下与 z[p] 符号相反，接进我的回报链等于把"对手处境好"当成我的
      正信号。所以递推严格按座位分链（见 lambda_targets）。

      · λ=1 → G_k = γ^(N-1-step_k)·z，逐位退化成原来的纯蒙特卡洛；
      · λ=0 → 一步 TD（方差最小，偏差最大）。

      为什么这能修「同局同号」：λ<1 时目标依赖 s_{k+1}，而 s_{k+1} 是**这一手导致**的，
      动作之间才第一次有了区分度 —— 这就是动作级信用分配。

      自举值在采集时**物化成常数**存进样本，训练侧不需要目标网络：目标不会在训练中
      被改写，比 DQN 的移动靶更稳。至于重要性采样 —— 目标策略是贪心的、行为策略是
      ε-greedy，ρ=π/μ≥1 且 min(1,ρ)=1，所以 Retrace 的迹系数恒为 1，Retrace(λ) 精确
      退化成 λ-return。**这里不需要额外的 IS 修正**（硬加只会把探索样本删光）。
    """
    game = Game(seed=seed)
    rng = random.Random(seed)
    encode = encoder_for(net)                            # 按权重宽度挑静态块编码器（169/210）

    # --- 这一局三家各用谁的策略（权重和 ε 都要按座位分开）---
    seat_nets = [net, net, net]
    seat_eps = [epsilon, epsilon, epsilon]
    opp_frozen = 0.0                                   # 对手身份位：这局对面是不是冻结快照
    if pool is not None and len(pool) and rng.random() < opponent_prob:
        learner_seat = rng.randrange(3)
        opp_state, opp_eps = pool.sample(rng)          # 快照自带它那一刻的 ε，不跟全局 ε 走
        opp_net = copy.deepcopy(net)
        opp_net.load_state_dict(opp_state)
        opp_net.eval()
        seat_nets = [net if p == learner_seat else opp_net for p in range(3)]
        seat_eps = [epsilon if p == learner_seat else opp_eps for p in range(3)]
        opp_frozen = 1.0
    # 只收"当前网络自己做的决策"进训练集：
    #   纯自博弈局：三家都是同一个 net（权重对称），三家决策全是学习信号 —— 全收；
    #   对手局：只有 learner_seat 那家用 net，另两家是冻结快照 —— 只收 learner_seat 的。
    # 为什么必须过滤：冻结快照的 (s, a) 是"另一套策略的行为价值"（且它执行时用的 ε 也不同），
    # 把它当成 net 自己的 (s, a, G) 去拟合，等于把 Q 往旧快照的策略上带偏。
    learner_seats = {p for p in range(3) if seat_nets[p] is net}

    # opp_frozen 只对 learner 座位有意义（它的静态向量要进训练样本）：
    # 对手局里 learner 看到的对手位 = 1，决策打分和入库样本必须看到同一个值；
    # 冻结对手座位的决策不进样本，给默认 0 即可。
    agents = [LSTMAgent(seat_nets[p], device=device, epsilon=seat_eps[p], seed=seed + 7 * p,
                        opp_frozen=opp_frozen if p in learner_seats else 0.0)
              for p in range(3)]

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
