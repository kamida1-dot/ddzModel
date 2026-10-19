"""v2 的 numpy 推理后端 —— 让"坐下来跟模型对打"这条链完全不依赖 PyTorch，好打包成小 exe。

为什么不塞进 lite_net.py：
    v1 那个只认四层全连接（199 → 512×3 → 1）。v2 多了 LSTM，权重键名、计算、
    "记忆从哪来"全都变了，硬合成一个文件只会让两边都难读。所以并列一个。

两个必须和 torch 侧对齐的点（tests/test_lite_net_v2.py 盯着）：
    1) **门顺序**：PyTorch 的 `weight_ih_l0` / `weight_hh_l0` 都是 [4H, ·]，
       四块按 **i, f, g, o**（输入门 / 遗忘门 / 候选 / 输出门）排列 —— 不是 i,f,o,g。
       顺序搞反了不会报错，只会算出一个"很像但不一样"的模型。
    2) **记忆的来源**：和 torch 侧一样，每一步都**从零重算整条序列**，不做增量维护。
       既然两边跑的是同一个算法，数值才谈得上逐位对齐。

铁律：本文件不许 import torch（PyInstaller 会顺着 import 把 4.2 GB 的 CUDA 版 torch
      塞进 exe）。export_npz_v2.py 才允许出现 torch，而它不参与打包。
"""
import random

import numpy as np

from encoding import ACTION_DIM, encode_action
from encoding_v2 import ENCODERS, STATIC_DIM, frames_from_records_np, record_of_move

GATES = 4               # i, f, g, o


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class LiteLSTMNet:
    """从 .npz 读权重做前向。

    键名合同：lstm_w_ih / lstm_w_hh / lstm_b_ih / lstm_b_hh + w1..w4 / b1..b4。
    """

    def __init__(self, path):
        z = np.load(path)
        try:
            self.w_ih = z["lstm_w_ih"].astype(np.float32)        # [4H, 93]
            self.w_hh = z["lstm_w_hh"].astype(np.float32)        # [4H, H]
            self.b_ih = z["lstm_b_ih"].astype(np.float32)        # [4H]
            self.b_hh = z["lstm_b_hh"].astype(np.float32)        # [4H]
            self.head = [(z[f"w{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32))
                         for i in range(1, 5)]
        except KeyError as e:
            raise KeyError(f"权重文件缺少字段 {e} —— v2 需要 LSTM 那四组加打分头四层，"
                           "请用 export_npz_v2.py 重新导出") from e
        self.hidden = self.w_hh.shape[1]
        self.frame_dim = self.w_ih.shape[1]
        # 静态块宽度从打分头反推：weight = 静态块 + 记忆 + 候选动作。
        # 这样旧权重（169 / 210）和新权重（241）都能加载，并各自用对的编码器 —— 不靠猜。
        self.static_dim = self.head[0][0].shape[1] - self.hidden - ACTION_DIM
        if self.static_dim not in ENCODERS:
            raise ValueError(f"权重里的静态块宽度是 {self.static_dim}，没有对应编码器"
                             f"（支持 {sorted(ENCODERS)}）—— 权重和编码版本对不上")

    def encode_seq(self, frames):
        """[L, 93] → 记忆向量 [H]。L = 0（还没出过牌）→ 全 0。"""
        frames = np.asarray(frames, dtype=np.float32).reshape(-1, self.frame_dim)
        h = np.zeros(self.hidden, dtype=np.float32)
        c = np.zeros(self.hidden, dtype=np.float32)
        if frames.shape[0] == 0:
            return h

        xw = frames @ self.w_ih.T + self.b_ih                   # [L, 4H]，一次算完
        for t in range(frames.shape[0]):                        # 只有递推部分必须逐步来
            gates = xw[t] + h @ self.w_hh.T + self.b_hh
            i, f, g, o = np.split(gates, GATES)                 # 顺序：i, f, g, o
            c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
            h = _sigmoid(o) * np.tanh(c)
        return h

    def __call__(self, static, memory, actions):
        """static [N,169] ⊕ memory [H] ⊕ actions [N,90] → Q [N,1]。"""
        n = static.shape[0]
        mem = np.broadcast_to(memory.reshape(1, -1), (n, self.hidden))
        h = np.concatenate([static, mem, actions], axis=1)
        for w, b in self.head[:-1]:
            h = np.maximum(h @ w.T + b, 0.0)                    # Linear + ReLU
        w, b = self.head[-1]
        return h @ w.T + b                                      # 最后一层不加 ReLU


class LiteLSTMAgent:
    """与 agents.LSTMAgent 行为等价（同一套控制流），但打分走 numpy。

    ε=0 时两者在同一局面必须给出完全相同的动作 —— tests/test_lite_net_v2.py 盯着这条。
    """

    def __init__(self, net, epsilon=0.0, seed=None):
        self.net = net
        self.epsilon = epsilon
        self._rng = random.Random(seed)
        self.records = []                       # 本局公共动作历史（21 维/手）
        self._encode = ENCODERS[net.static_dim]  # 按权重宽度挑编码器（169 / 210 / 241）

    def observe(self, pid, counts, info, landlord):
        """记下刚发生的一手（含 PASS）—— 和 torch 版一样，AI 需要看完整局历史。"""
        self.records.append(record_of_move(pid, counts, info, landlord))

    def encode(self, game, seat):
        """当前局面的静态块（用与本权重匹配的那套编码器）。"""
        return self._encode(game, seat)

    def memory(self):
        if not self.records:
            return np.zeros(self.net.hidden, dtype=np.float32)
        return self.net.encode_seq(
            frames_from_records_np(np.asarray(self.records, dtype=np.float32)))

    def score(self, static_vec, memory, actions):
        """给一批候选动作打分，返回 Python 浮点列表（长度 = 候选个数）。"""
        if not actions:
            return []
        n = len(actions)
        static = np.asarray([static_vec], dtype=np.float32).repeat(n, axis=0)
        acts = np.asarray([encode_action(c, i) for c, i in actions], dtype=np.float32)
        return self.net(static, memory, acts).squeeze(-1).tolist()

    def choose(self, game):
        """在当前局面选一个动作（ε-greedy），返回 (counts, info)。"""
        actions = game.legal()
        if len(actions) == 1:
            return actions[0]                       # 只有一个选择，不用打分
        if self._rng.random() < self.epsilon:
            return self._rng.choice(actions)        # 探索：随机挑一个
        static_vec = self._encode(game, game.current_player())
        qs = self.score(static_vec, self.memory(), actions)
        return actions[qs.index(max(qs))]           # 利用：选最高分
