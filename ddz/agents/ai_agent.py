"""AI 玩家 —— 用 Q 网络给合法动作打分，ε-greedy 挑最高分；自博弈采集和评估都走这里。"""
import random

import torch

from encoding import encode_action, encode_state


class AIAgent:
    def __init__(self, net, device=None, epsilon=0.0, seed=None):
        self.net = net
        self.device = device if device is not None else torch.device("cpu")
        self.epsilon = epsilon
        self._rng = random.Random(seed)

    @torch.no_grad()
    def score(self, s_vec, actions):
        """给一批候选动作打分，返回 Python 浮点列表（长度 = 候选个数）。"""
        if not actions:
            return []
        x = torch.tensor(
            [s_vec + encode_action(counts, info) for counts, info in actions],
            dtype=torch.float32, device=self.device,
        )
        return self.net(x).squeeze(-1).tolist()

    def choose(self, game):
        """在当前局面选一个动作（ε-greedy），返回 (counts, info)。"""
        actions = game.legal()
        if len(actions) == 1:
            return actions[0]                       # 只有一个选择，不用打分
        if self._rng.random() < self.epsilon:
            return self._rng.choice(actions)        # 探索：随机挑一个
        s_vec = encode_state(game, game.current_player())
        qs = self.score(s_vec, actions)
        return actions[qs.index(max(qs))]           # 利用：选最高分
