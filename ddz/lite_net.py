"""纯 numpy 推理后端 —— 让人机对战工具脱离 PyTorch、打包成小 exe；forward 必须与 model.QNet 对齐
（tests/test_lite_net.py 要求最大绝对误差 < 1e-5）。分工：本文件只读权重、只做前向，不许 import torch；
.pt → .npz 的转换在 export_npz.py（它不参与打包）。
"""
import random

import numpy as np

from encoding import encode_action, encode_state


class LiteQNet:
    """四层全连接的前向。参数从 .npz 读，键名 w1,b1 ... w4,b4。"""

    def __init__(self, path):
        z = np.load(path)
        try:
            self.layers = [(z[f"w{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32))
                           for i in range(1, 5)]
        except KeyError as e:
            raise KeyError(f"权重文件缺少字段 {e} —— 应该是 w1,b1 ... w4,b4，请重新导出") from e

    def __call__(self, x):
        """x: [N, D] → [N, 1]。与 model.QNet.forward 等价。"""
        h = np.asarray(x, dtype=np.float32)
        for w, b in self.layers[:-1]:
            h = np.maximum(h @ w.T + b, 0.0)        # Linear + ReLU
        w, b = self.layers[-1]
        return h @ w.T + b                          # 最后一层不加 ReLU：要的是原始分数


class LiteAgent:
    """与 agents.AIAgent 行为等价（控制流逐行对齐 choose），但打分走 numpy。

    ε=0 时两者在同一局面上给出完全相同的动作（tests/test_lite_net.py 盯着这条）。
    """

    def __init__(self, net, epsilon=0.0, seed=None):
        self.net = net
        self.epsilon = epsilon
        self._rng = random.Random(seed)

    def score(self, s_vec, actions):
        """给一批候选动作打分，返回 Python 浮点列表（长度 = 候选个数）。"""
        if not actions:
            return []
        x = np.array([s_vec + encode_action(counts, info) for counts, info in actions],
                     dtype=np.float32)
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
