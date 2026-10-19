"""样本缓冲区 —— 存最近若干局产出的 (状态向量, 动作向量, 回报)。

为什么要有缓冲区：
    1. 攒够一整批再训练，GPU 一次算一批，吞吐远高于一条一条喂
    2. 随机打散，打破同一局相邻样本之间的强相关（否则梯度会来回震荡）

为什么只留"最近"的：
    权重一更新，旧样本里的回报目标就不再准确了（off-policy 陈旧化）。
    所以缓冲是滑动窗口，还有定期清空。
"""
import random

import torch


class Buffer:
    """定容量样本队列：满了就从最旧的开始丢。"""

    def __init__(self, capacity, seed=None):
        self.capacity = capacity
        self._items = []                        # list[(s_vec, a_vec, G)]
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
        """随机采一批，返回 (states[B,445], actions[B,90], targets[B]) 三个张量。"""
        batch = self._rng.sample(self._items, min(batch_size, len(self._items)))
        states = torch.tensor([s for s, _, _ in batch], dtype=torch.float32)
        actions = torch.tensor([a for _, a, _ in batch], dtype=torch.float32)
        targets = torch.tensor([g for _, _, g in batch], dtype=torch.float32)
        if device is not None:
            states, actions, targets = states.to(device), actions.to(device), targets.to(device)
        return states, actions, targets
