"""LSTM 玩家 —— 与 v1 的 AIAgent 同构，打分输入 = 静态块 ⊕ LSTM 读公共动作历史的记忆向量（v1 是固定 12 手窗口块）。

记忆是公共的（三家共用同一条序列）；各家自己维护 records，出完牌 observe 追加这一手。
"""
import random

import numpy as np
import torch

from encoding import encode_action
from encoding_v2 import (STATIC_DIM, encoder_for, frames_from_records_np,
                         record_of_move)


def observe_all(agents, pid, counts, info, landlord):
    """把一手动作告诉所有"需要记忆"的玩家（没有 observe 的静默跳过）。"""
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
        # 对手身份位（静态块第 240 维）：这局我的对手是不是冻结快照；
        # 决策打分用的静态向量必须和存进训练样本的一致。评估/游戏对手是随机/贪心/人类，默认 0。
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
        """给一批候选动作打分，返回 Python 浮点列表（长度 = 候选个数）；走 net.score_candidates，共享段只算一次。"""
        if not actions:
            return []
        static = torch.as_tensor(static_vec, dtype=torch.float32, device=self.device)
        acts = torch.tensor([encode_action(c, i) for c, i in actions],
                            dtype=torch.float32, device=self.device)
        return self.net.score_candidates(static, memory, acts).tolist()

    def choose(self, game):
        """在当前局面选一个动作（ε-greedy），返回 (counts, info)。

        无论是否探索都把候选打一遍分，最大值记进 self.last_q（该点的 V，λ-return 递推的自举值）。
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
