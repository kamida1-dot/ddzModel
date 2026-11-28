"""v2 网络 —— LSTM(FRAME_DIM=93 → 128) 读整局公共动作历史，打分头 MLP：static ⊕ memory ⊕ actions → Q。

关键约定：推理和训练共用同一个 encode_seq（不做增量维护 (h, c)），保证两条路径数值一致。
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from encoding import ACTION_DIM
from encoding_v2 import FRAME_DIM, STATIC_DIM

LSTM_HIDDEN = 128
INPUT_DIM = STATIC_DIM + LSTM_HIDDEN + ACTION_DIM   # 241 + 128 + 90 = 459（当前配置下的输入维度）


class LSTMQNet(nn.Module):
    """LSTM 记忆 + 三层全连接打分头。"""

    def __init__(self, hidden: int = 512, lstm_hidden: int = LSTM_HIDDEN,
                 static_dim: int = STATIC_DIM):
        super().__init__()
        self.lstm_hidden = lstm_hidden
        self.static_dim = static_dim          # 显式记下静态块宽度：169 = v2.0，210 = v2.1，241 = v2.2
        self.lstm = nn.LSTM(FRAME_DIM, lstm_hidden, batch_first=True)
        self.head = nn.Sequential(
            # 打分头宽度 = 静态块 + 记忆 + 候选动作（测试会用更小的 lstm_hidden/static_dim）
            nn.Linear(static_dim + lstm_hidden + ACTION_DIM, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def encode_seq(self, frames, mask=None):
        """frames [B, T, 93] → memory [B, H]；mask [B, T]（1 = 有效帧）可选。

        无 mask 一次前向；有 mask 用 pack_padded_sequence 一次喂入；T = 0（还没出过牌）直接返回全 0 记忆。
        """
        b, t = frames.shape[0], frames.shape[1]
        zeros = torch.zeros(1, b, self.lstm_hidden, dtype=frames.dtype, device=frames.device)
        if t == 0:
            return zeros.squeeze(0)
        if mask is None:
            _, (h, _) = self.lstm(frames, (zeros, zeros.clone()))
            return h.squeeze(0)

        lengths = mask.sum(dim=1).to(torch.long)
        packed = pack_padded_sequence(frames, lengths.clamp(min=1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed, (zeros, zeros.clone()))
        # 长度为 0 的行（开局第一步）上面被 clamp 成了 1，这里把它们恢复成全 0 记忆
        keep = (lengths > 0).reshape(1, b, 1)
        return torch.where(keep, h, zeros).squeeze(0)

    def forward(self, static, memory, actions):
        """static [B,169] ⊕ memory [B,H] ⊕ actions [B,90] → Q [B,1]。"""
        return self.head(torch.cat([static, memory, actions], dim=1))

    def score_candidates(self, static, memory, actions):
        """同一个局面（static ⊕ memory）对一批候选动作打分 → [N]：第一层线性拆成 base + 每候选只算 90 维。

        与 forward(static.expand(N,-1), memory.expand(N,-1), actions) 数学等价；
        权重布局与 forward 完全一致（没有拆成两个 Linear），state_dict / 导出 npz / 手机端 JS 权重都不用动。
        """
        shared = torch.cat([static.reshape(-1), memory.reshape(-1)])
        d = shared.numel()
        w1 = self.head[0].weight                                       # [hidden, D+H+A]
        b1 = self.head[0].bias
        base = w1[:, :d] @ shared + b1                                 # [hidden]
        h1 = torch.relu(actions @ w1[:, d:].t() + base.unsqueeze(0))   # [N, hidden]
        return self.head[2:](h1).squeeze(-1)                           # ReLU 之后的 Linear2..4


if __name__ == "__main__":
    net = LSTMQNet()
    total = sum(p.numel() for p in net.parameters())
    static = torch.randn(4, STATIC_DIM)
    frames = torch.randn(4, 7, FRAME_DIM)
    actions = torch.randn(4, ACTION_DIM)
    y = net(static, net.encode_seq(frames), actions)
    print(f"参数量: {total}")
    print(f"输入 {tuple(static.shape)} + {tuple(frames.shape)} + {tuple(actions.shape)}"
          f" -> 输出 {tuple(y.shape)}")
