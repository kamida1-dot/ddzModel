"""LSTM 玩家 —— 与 v1 的 AIAgent 同构，区别只在"记忆"从哪来。

v1：打分的输入 = 编码器给的固定 12 手窗口块（每个局面各自独立）。
v2：打分的输入 = 静态块 ⊕ LSTM 读完整条公共动作历史得到的记忆向量。

记忆是**公共的**：谁出了什么牌是公开信息，所以三家共用同一条序列；
每个玩家自己维护一份 records（因为三家各自要记整局的动作），
打自己那一手前先看完历史，出完牌后把这一手追加进去（observe）。
"""
import random

import numpy as np
import torch

from encoding import encode_action
from encoding_v2 import (STATIC_DIM, encoder_for, frames_from_records_np,
                         record_of_move)


def observe_all(agents, pid, counts, info, landlord):
    """把一手动作告诉所有"需要记忆"的玩家。

    随机/贪心玩家没有 observe（不需要记忆），这里静默跳过 —— 用一个鸭子类型的
    探测即可，不必去改 v1 里已经冻结的那几个 agent。
    """
    for ag in agents:
        observe = getattr(ag, "observe", None)
        if observe is not None:
            observe(pid, counts, info, landlord)


class LSTMAgent:
    """打分流程：静态块 + LSTM 记忆 + 候选动作 → Q，ε-greedy 选最大。"""

    def __init__(self, net, device=None, epsilon=0.0, seed=None, opp_frozen=0.0):
        self.net = net
        self.device = device if device is not None else torch.device("cpu")
        self.epsilon = epsilon
        self._rng = random.Random(seed)
        self.records = []                       # list[21 floats]，本局的公共动作历史
        self._encode = encoder_for(net)         # 按权重宽度自动挑 169 / 210 / 241 编码器
        self.last_q = 0.0                       # 上一个决策点的 V = max_a Q(s,a)（λ-return 要用）
        # 对手身份位（静态块第 240 维）：这局我的对手是不是冻结快照。
        # 决策打分用的静态向量必须和存进训练样本的一致 —— 否则训练见 1、决策永远见 0，
        # 这一维就成了只在训练分布里出现的噪声。评估/游戏对手是随机/贪心/人类，默认 0。
        self.opp_frozen = float(opp_frozen)

    # ---------- 记忆 ----------

    def observe(self, pid, counts, info, landlord):
        """记下刚发生的一手（含 PASS）。"""
        self.records.append(record_of_move(pid, counts, info, landlord))

    @torch.no_grad()
    def memory(self):
        """把全部历史压成记忆向量 [1, H]；还没有历史 → 全 0。"""
        if not self.records:
            return torch.zeros(1, self.net.lstm_hidden, dtype=torch.float32, device=self.device)
        frames = torch.from_numpy(
            frames_from_records_np(np.asarray(self.records, dtype=np.float32))
        ).unsqueeze(0).to(self.device)
        return self.net.encode_seq(frames)

    # ---------- 出牌 ----------

    @torch.no_grad()
    def score(self, static_vec, memory, actions):
        """给一批候选动作打分，返回 Python 浮点列表（长度 = 候选个数）。

        同一个局面（静态块 + 记忆）对 N 个候选是**同一份**，所以走
        net.score_candidates：共享段只算一次，而不是把整条 428 宽的前向跑 N 遍。
        """
        if not actions:
            return []
        static = torch.as_tensor(static_vec, dtype=torch.float32, device=self.device)
        acts = torch.tensor([encode_action(c, i) for c, i in actions],
                            dtype=torch.float32, device=self.device)
        return self.net.score_candidates(static, memory, acts).tolist()

    def choose(self, game):
        """在当前局面选一个动作（ε-greedy），返回 (counts, info)。

        无论走不走探索，**都**把候选动作打一遍分，并把最大值记进 self.last_q ——
        那是"这个决策点上的价值 V"，λ-return 递推要用它当上一步的自举值。
        （多算的那点前向只发生在 ε 那一小撮探索步上，换来的是一致的链式目标。）
        """
        actions = game.legal()
        static_vec = self._encode(game, game.current_player(), opp_frozen=self.opp_frozen)
        qs = self.score(static_vec, self.memory(), actions)
        self.last_q = qs[0] if len(qs) == 1 else max(qs)
        if len(actions) == 1:
            return actions[0]                       # 只有一个选择，不用挑
        if self._rng.random() < self.epsilon:
            return self._rng.choice(actions)        # 探索：随机挑一个
        return actions[qs.index(max(qs))]           # 利用：选最高分
