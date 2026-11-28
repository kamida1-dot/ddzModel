"""Q 网络 —— 535 维输入（状态 445 + 动作 90）→ 512×3 → 1 的 MLP，末层不加 ReLU 输出原始 Q 值。"""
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