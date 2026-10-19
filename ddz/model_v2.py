"""v2 网络 —— LSTM 读整局公共动作历史，MLP 给候选动作打分。

结构：
    序列  frames [B, T, 93] ──► LSTM(93 → 128) ──► memory [B, 128]
    静态  static [B, 169] ┐
    记忆  memory [B, 128] ├──► concat ──► MLP 512 → 512 → 512 → 1 ──► Q
    候选  actions [B, 90] ┘

一条重要的实现选择：**推理和训练共用同一个 encode_seq（不做增量维护 (h, c)）**。
    docs/v2_lstm_and_multiprocess.md 里提过风险：如果推理用"增量维护 hidden"、
    训练用"整条序列重算"，两条路径的数值一旦不一致，模型就会自我欺骗
    （训练目标来自 A 策略，实际执行的是 B 策略）。
    这里干脆不做增量：每步都从零重算整条序列。序列只有几十帧，LSTM 那点开销
    相对"候选动作那一批 MLP 前向"可以忽略（实测占比 ~3%），
    路径唯一，这个问题从结构上消失。

几个 PyTorch 细节（对照 v1 的 MLP 理解）：
    nn.LSTM(..., batch_first=True)  输入 [B, T, D]，输出 [B, T, H]
    h_0 / c_0  形状 [num_layers, B, H]，全 0 起步
    mask        补齐的帧不能进记忆：pack_padded_sequence 只喂有效长度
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

        没有 mask：一次前向（序列等长，推理时就是这种情况）。
        有 mask：用 pack_padded_sequence 把变长序列**一次**喂进 LSTM —— 等价于
        "逐时间步 + where 冻结"，但只有一次 kernel launch。实测逐时间步的写法
        会让一次 batch=512 的更新从几十毫秒涨到 150 ms（T≈40 次小 kernel），
        训练吞吐直接掉到采集吞吐的一半以下。

        T = 0（还没出过牌）直接返回全 0 记忆。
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
        """同一个局面（static ⊕ memory）对一批候选动作打分 → [N]。

        推理时 N 个候选共用**同一份** static / memory，只有 actions 段在变。而打分头
        第一层是线性的，所以可以拆开：

            W1·[s; m; a] + b1 = W1[:, :D+H]·[s; m] + b1   +   W1[:, D+H:]·a
                              = base（这个局面只算一次）   +   每候选只算 90 维

        与 forward(static.expand(N,-1), memory.expand(N,-1), actions) **数学等价**，
        但省掉了 N 遍共享段的矩阵乘 —— 残局里合法动作常有几十个，省下的可观。

        关键：权重布局与 forward 完全一致（没有拆成两个 Linear），
        所以 state_dict、导出的 npz、手机端 JS 权重都不用动。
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
