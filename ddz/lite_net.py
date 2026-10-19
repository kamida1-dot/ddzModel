"""纯 numpy 推理后端 —— 让人机对战工具能脱离 PyTorch、打包成"发得出去"的小 exe。

为什么需要它：
    训练用的 torch 是 CUDA 版，光它自己就 **4.2 GB**。把它打进 exe，成品 1~2 GB，根本发不出去。
    但这个 Q 网络就是四层全连接：
        535 → 512 → 512 → 512 → 1
    一次前向只是几次矩阵乘法 + ReLU，十几行 numpy 就够 —— 换掉之后 exe 只有几十 MB。

正确性靠什么保证：
    forward() 必须和 model.QNet 完全对齐。tests/test_lite_net.py 用同一组随机输入
    同时跑 torch 版和 numpy 版，要求最大绝对误差 < 1e-5。这个测试绿了，
    就说明 numpy 版的"棋力"跟训练出来的模型完全一致，不是另一个近似模型。

分工（重要）：
    lite_net.py   —— 只读权重、只做前向，**这个文件不许 import torch**
                     （PyInstaller 会顺着 import 把 torch 整个塞进包里，那就白干了）
    export_npz.py —— 负责 .pt → .npz 的转换，torch 只出现在那里，而它不参与打包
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
    """与 agents.AIAgent 行为等价，但打分走 numpy。

    控制流逐行对齐 AIAgent.choose：单一动作直接短路 → ε 探索 → 打分取最大。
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
