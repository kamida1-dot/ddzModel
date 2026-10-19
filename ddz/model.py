"""Q 网络 —— 阶段 3 的"大脑"：535 维输入 → 1 个分数（Q 值）。

结构（就是讲过的那款 MLP）：
    535 → 512 → 512 → 512 → 1
    每层做一件事：y = ReLU(W·x + b)；最后一层不加 ReLU，要的是原始分数。

训练时怎么用（阶段 3 的循环里）：
    state_vec = encode_state(game, p)                    # 局面 → 445 维
    for counts, info in game.legal():                    # 逐个候选动作
        action_vec = encode_action(counts, info)         # 动作 → 90 维
        q = net(tensor([state_vec + action_vec]))        # 网络给这个动作打分
    # 选 q 最大的动作出牌

三个 PyTorch 概念（对照 C 的理解）：
    nn.Module  —— 网络基类（像"结构体壳"）；forward() 是前向计算的入口
    nn.Linear  —— 全连接层 = 权重矩阵 W + 偏置 b；做的就是 y = Wx + b
    nn.ReLU    —— 逐元素 max(0, x)，提供非线性（没有它多层会塌成一层）

    自动求导：对输出调用 .backward()，PyTorch 会把梯度自动算到每个参数上，
    不需要手写链式法则——阶段 3 训练循环里会亲眼看到。
"""
import torch
import torch.nn as nn

from encoding import ACTION_DIM, STATE_DIM

INPUT_DIM = STATE_DIM + ACTION_DIM   # 状态 445 + 动作 90 = 535


class QNet(nn.Module):
    """几层全连接的小网络，参数约 80 万个。"""

    def __init__(self, hidden: int = 512):
        super().__init__()                              # 先初始化父类（nn.Module 的记账工作）
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, hidden), nn.ReLU(),    # 535 → 512
            nn.Linear(hidden, hidden), nn.ReLU(),       # 512 → 512
            nn.Linear(hidden, hidden), nn.ReLU(),       # 512 → 512
            nn.Linear(hidden, 1),                       # 输出 1 个 Q 值
        )

    def forward(self, x):
        """x: [批量, 535] 的张量 → 返回 [批量, 1] 的 Q 值。"""
        return self.net(x)


if __name__ == "__main__":
    # 小烟测：直接 `python model.py` 就能看到网络长什么样
    net = QNet()
    total = sum(p.numel() for p in net.parameters())
    x = torch.randn(4, INPUT_DIM)
    y = net(x)
    print(f"参数量: {total}")
    print(f"输入 {tuple(x.shape)} -> 输出 {tuple(y.shape)}")
    print("前两行输出:", y[:2].tolist())