"""自博弈采集 —— 跑一整局，产出一批训练样本（actor 干的活）。

一条样本 = (状态向量 445, 动作向量 90, 回报 G)

本文件的核心是"回报折算"：把终局的 ±1 按折扣因子往回折算到每一步。
这是整个 DMC 算法的数学心脏 —— 名字里"蒙特卡洛"就是指"直接用实际结果当目标"。

====================================================================
实现提示（按顺序做，写一段验证一段）
====================================================================

函数签名：
    collect_episode(net, device, epsilon, gamma, seed=None)
    返回：按时间顺序排列的样本列表 [(s_vec, a_vec, G), ...]

【第 1 步】开局
    game = Game(seed=seed)
    agent = AIAgent(net, device=device, epsilon=epsilon, seed=seed)

【第 2 步】一边打一边记
    records = []                       # [(s_vec, a_vec, player), ...]
    while not game.is_over():
        p = game.current_player()                  # 当前该谁行动
        s_vec = encode_state(game, p)              # 注意：用 p 的视角编码
        action = agent.choose(game)                # (counts, info)
        counts, info = action
        records.append((s_vec, encode_action(counts, info), p))
        game.step(action)
    坑：编码和记录必须在 step 之前 —— step 之后局面就变了，编码出来的是"下一步的视角"

【第 3 步】拿终局得分（关键：三家视角不同）
    z = game.payoffs()                 # 长度 3 的列表，按玩家 id 排
    例：地主赢 → 地主看到 +1、两个农民各看到 -1
    每个决策点要用「它自己玩家」的那个 z：z[p]

【第 4 步】回报折算（核心数学）
    设 N = len(records)，规则是：
        G_i = γ^(N-1-i) · z[records[i].player]
    含义：离终局越远，就多乘一次 γ（因为中间每一步的即时奖励都是 0，
          唯一非零的奖励 z 发生在终局）。

    推荐用「反向累乘」写，更简洁而且不容易算错下标：
        mult = 1.0
        targets = [0.0] * N
        for i in range(N - 1, -1, -1):
            targets[i] = mult * z[records[i][2]]
            mult *= gamma
    自查：i = N-1 时 mult = 1.0 → G = z（终局那一步不打折）✓
          往前每退一步多乘一次 γ ✓

【第 5 步】组装并返回
    return [(records[i][0], records[i][1], targets[i]) for i in range(N)]
    （必须按时间顺序返回 —— 测试会按下标检查折扣次幂）

验收：
    python -m pytest tests/test_collector.py -q
"""
import copy
import random

from agents.ai_agent import AIAgent
from encoding import encode_action, encode_state
from env.game import Game


class OpponentPool:
    """历史策略快照池 —— 让自博弈的对手不再永远是"当下这一个网络"。

    为什么需要它：
        三家都用同一个 net 时，我变强对手立刻同步变强，两个策略一起漂移
        （共同适应），典型症状是策略循环（今天克昨天）或一起塌到某个局部套路。
        把某个时间点的权重冻一份丢进池子，对手就有了"固定靶"，
        梯度不只朝"打败此刻的自己"走，还要兼顾"不被过去的自己打崩"。

    用法：训练循环里每 N 局 snapshot(net) 一份；采集时用 sample(rng) 取一份
    冻住的权重去坐对手的位置。池子为空时自动退化为纯自博弈。
    """

    def __init__(self, capacity=8):
        self.capacity = capacity
        # list[{"state": state_dict 深拷, "epsilon": 存这份快照时的探索率}]
        self._snaps = []

    def __len__(self):
        return len(self._snaps)

    def snapshot(self, net, epsilon=0.0):
        """把当前网络的权重拷一份存进池子（超出容量丢最旧的）。

        epsilon 必须一起存：快照的意义是"一份**冻结**的策略"，而策略 = 权重 + 探索率。
        如果冻结的权重还跟着当前全局 ε 走，那它就不是固定靶 —— 行为分布一直在变，
        对手池想打破的"共同适应"只破了一半。
        """
        self._snaps.append({"state": {k: v.detach().clone() for k, v in net.state_dict().items()},
                            "epsilon": float(epsilon)})
        if len(self._snaps) > self.capacity:
            self._snaps.pop(0)

    def sample(self, rng):
        """随机取一份快照，返回 (state_dict, epsilon)；池子为空返回 (None, None)。"""
        if not self._snaps:
            return None, None
        snap = rng.choice(self._snaps)
        return snap["state"], snap["epsilon"]


def collect_episode(net, device, epsilon, gamma, seed=None, pool=None, opponent_prob=0.0):
    """自博弈一整局，返回按时间顺序的样本列表 [(s_vec, a_vec, G), ...]。

    pool / opponent_prob：给对手池就启用"历史快照当对手"。
      - 以 opponent_prob 的概率这一局变成"对手局"：随机挑一个座位让当前网络坐
        （学习者），另外两家用同一个从池子里抽样出来的冻住快照；
      - 其余情况三家都用当前网络（纯自博弈）。
    三家出的每一步仍然都记样本（回报用各玩家自己的 z[p]），样本量和以前一致。
    """
    game = Game(seed=seed)
    rng = random.Random(seed)

    # --- 这一局三家各用谁的策略（权重和 ε 都要按座位分开）---
    seat_nets = [net, net, net]
    seat_eps = [epsilon, epsilon, epsilon]
    if pool is not None and len(pool) and rng.random() < opponent_prob:
        learner_seat = rng.randrange(3)                 # 当前网络这局坐哪
        opp_state, opp_eps = pool.sample(rng)           # 快照自带它那一刻的 ε，不跟全局 ε 走
        opp_net = copy.deepcopy(net)                    # 只借一份结构，权重从快照灌
        opp_net.load_state_dict(opp_state)
        opp_net.eval()
        seat_nets = [net if p == learner_seat else opp_net for p in range(3)]
        seat_eps = [epsilon if p == learner_seat else opp_eps for p in range(3)]
    agents = [AIAgent(seat_nets[p], device=device, epsilon=seat_eps[p], seed=seed + 7 * p)
              for p in range(3)]

    records = []
    while not game.is_over():
        p = game.current_player()
        s_vec = encode_state(game, p)
        action = agents[p].choose(game)
        counts, info = action
        records.append((s_vec, encode_action(counts, info), p))
        game.step(action)
    z = game.payoffs()  
    targets = [ 0.0 ] * len (records)
    mult = 1.0
    for i in range(len(records)-1,-1,-1):
        targets[i] = mult *z[records[i][2]]
        mult *= gamma
    return [(s_vec, a_vec, targets[i])
            for i,(s_vec, a_vec, _)in enumerate(records)]