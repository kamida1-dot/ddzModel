"""DMC 训练循环 —— 从缓冲区采样、算 MSE、反向更新（learner 干的活）。

只对「实际执行的那个动作」算损失（G 是出了 a 之后真实发生的结果，只对应 (s, a)）；update 里不加 @torch.no_grad()；样本不足 batch 返回 None。
"""
import torch

from encoding import ACTION_DIM, STATE_DIM

INPUT_DIM = STATE_DIM + ACTION_DIM      # 535


class Trainer:
    """负责参数更新。"""

    def __init__(self, net, buffer, cfg, device=None):
        self.net = net
        self.buffer = buffer
        self.cfg = cfg
        self.device = device if device is not None else torch.device("cpu")
        self.optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr)

    def update(self):
        """采样一批做一次梯度更新；返回 loss（float）；样本不足返回 None。"""
        cfg = self.cfg
        if len ( self .buffer) < cfg.batch_size:
            return None
        states, actions, targets = self.buffer.sample(cfg.batch_size, self.device)
        x = torch.cat([states, actions], dim=1)
        pred = self.net(x) 
        loss = torch.nn.functional.mse_loss(pred, targets.unsqueeze( 1 ))
        self.optimizer.zero_grad()    
        loss.backward()             
        self.optimizer.step() 
        return loss.item()