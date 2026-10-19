"""AI 玩家 —— 用 Q 网络给合法动作打分，挑分数最高的。

这是"模型出牌"的唯一实现处：自博弈采集和后续评估都走它。

打分流程（前面讲过的设计）：
    s_vec = encode_state(game, p)              # 445 维，本局面算一次
    每个候选 a 拼成 s_vec ⊕ a_vec（535）        # 一次批量前向，GPU 并行
    得到每个候选的 q → ε-greedy 选动作

两个 PyTorch 细节：
    @torch.no_grad()  —— 装饰器：这个函数里不做反向传播，所以不要建计算图。
                         出牌（推理）时用它；训练（learning）时不能用。
    .squeeze(-1)      —— 网络输出是 [B,1]，压成 [B]，方便和候选列表一一对应。
"""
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
        """在当前局面选一个动作（ε-greedy），返回 (counts, info)。

        ε 的概率随机探索，否则选分数最高的。
        """
        actions = game.legal()
        if len(actions) == 1:
            return actions[0]                       # 只有一个选择，不用打分
        if self._rng.random() < self.epsilon:
            return self._rng.choice(actions)        # 探索：随机挑一个
        s_vec = encode_state(game, game.current_player())
        qs = self.score(s_vec, actions)
        return actions[qs.index(max(qs))]           # 利用：选最高分
