"""自博弈采集 —— 跑一整局，产出一批训练样本（actor 干的活）。

一条样本 = (状态向量 445, 动作向量 90, 回报 G)，回报 G_i = γ^(N-1-i) · z[该步玩家]；编码/记录必须在 step 之前做，样本按时间顺序返回。
"""
import copy
import random

from agents.ai_agent import AIAgent
from encoding import encode_action, encode_state
from env.game import Game


class OpponentPool:
    """历史策略快照池 —— 冻一份历史权重给对手坐（打破共同适应）；池子为空时退化为纯自博弈。"""

    def __init__(self, capacity=8):
        self.capacity = capacity
        # list[{"state": state_dict 深拷, "epsilon": 存这份快照时的探索率}]
        self._snaps = []

    def __len__(self):
        return len(self._snaps)

    def snapshot(self, net, epsilon=0.0):
        """把当前网络的权重拷一份存进池子（超出容量丢最旧的）；epsilon 必须一起存 —— 快照 = 权重 + ε 的冻结策略。"""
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

    pool / opponent_prob：以 opponent_prob 概率进"对手局"（学习者随机坐一个座位，另两家同一冻结快照），否则三家都用当前网络；三家的决策都收样本（回报用各自 z[p]）。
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