"""v2 训练循环 —— LSTM 版参数更新。

与 v1 的 Trainer 区别只有一个：前向要先从"序列 + mask"算出记忆向量。

    1) 采样一批
         static[B,169], frames[B,T,93], mask[B,T], actions[B,90], targets[B] = buffer.sample(...)
    2) 序列 → 记忆：memory = net.encode_seq(frames, mask)          # [B,128]
    3) 打分：pred = net(static, memory, actions)                   # [B,1]
    4) 损失：L = (Q − G)²
    5) 三步套路：zero_grad → backward → step

两个必须守住的点（v1 已经踩过的坑）：
    - 优化器只在 __init__ 里建一次并持久化，update 里不重建（否则 Adam 的动量每步清零）
    - update 里不能加 @torch.no_grad()（训练需要梯度）
"""
import torch
import torch.nn.functional as F


class SeqTrainer:
    """负责参数更新。"""

    def __init__(self, net, buffer, cfg, device=None):
        self.net = net
        self.buffer = buffer
        self.cfg = cfg
        self.device = device if device is not None else torch.device("cpu")
        self.optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr)   # 只建一次

    def update(self):
        """采样一批做一次梯度更新；返回 loss（float）；样本不足返回 None。"""
        cfg = self.cfg
        if len(self.buffer) < cfg.batch_size:
            return None
        static, frames, mask, actions, targets = self.buffer.sample(cfg.batch_size, self.device)
        memory = self.net.encode_seq(frames, mask)
        pred = self.net(static, memory, actions)
        loss = F.mse_loss(pred, targets.unsqueeze(1))
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
