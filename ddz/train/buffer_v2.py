"""v2 缓冲区 —— 存「变长序列」的样本。

v1 的样本是定长的 (状态 445, 动作 90, 回报)，一个 list 就完事。
v2 多了一条"到该步为止的公共动作历史"，而且**每个样本的历史长度都不一样**
（第 1 步历史为空，第 30 步有 29 手）。所以这里存变长的 numpy 数组，
采样时再补齐（pad）成 [B, T, 93] 并给出 mask。

内存代价（必须提前算）：
    单条样本 ≈ 169 + L×21 + 90 个 float32（L 平均十几手）≈ 2 KB，
    capacity = 12 万条 ≈ 250 MB 量级 —— 这就是 v2 不能沿用 v1 那套 20 万条的原因。
"""
import random

import numpy as np
import torch

from encoding_v2 import FRAME_DIM, frames_from_records_np


class SeqBuffer:
    """样本 = (static 169, records [L,21], action 90, G)。"""

    def __init__(self, capacity, seed=None):
        self.capacity = capacity
        self._items = []                        # list[(np.float32[169], np.float32[L,21], np.float32[90], float)]
        self._rng = random.Random(seed)

    def __len__(self):
        return len(self._items)

    def add(self, samples):
        """追加一批样本，超出容量时丢最旧的。"""
        self._items.extend(samples)
        overflow = len(self._items) - self.capacity
        if overflow > 0:
            del self._items[:overflow]

    def clear(self):
        """清空（对抗样本陈旧化）。"""
        self._items.clear()

    def sample(self, batch_size, device=None):
        """随机采一批并补齐：返回 (static[B,169], frames[B,T,93], mask[B,T], actions[B,90], targets[B])。"""
        batch = self._rng.sample(self._items, min(batch_size, len(self._items)))
        b = len(batch)
        static = torch.from_numpy(np.stack([s for s, _, _, _ in batch]))
        actions = torch.from_numpy(np.stack([a for _, _, a, _ in batch]))
        targets = torch.tensor([g for _, _, _, g in batch], dtype=torch.float32)

        t = max(1, max(recs.shape[0] for _, recs, _, _ in batch))
        frames = torch.zeros(b, t, FRAME_DIM)
        mask = torch.zeros(b, t)
        for i, (_, recs, _, _) in enumerate(batch):
            length = recs.shape[0]
            if length:
                frames[i, :length] = torch.from_numpy(frames_from_records_np(recs))
                mask[i, :length] = 1.0

        if device is not None:
            static, frames, mask = static.to(device), frames.to(device), mask.to(device)
            actions, targets = actions.to(device), targets.to(device)
        return static, frames, mask, actions, targets
