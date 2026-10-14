"""DMC 训练循环 —— 从缓冲区采样、算 MSE、反向更新（learner 干的活）。

损失函数：
    L(θ) = ( Q_θ(s, a) − G )²
只对「实际执行的那个动作」算损失（不是所有候选）——
因为 G 是"出了 a 之后真实发生的结果"，天然只对应 (s, a) 这一个组合。

====================================================================
实现提示
====================================================================

Trainer.update() 的步骤：

  1) 采样一批
        states[B,169], actions[B,30], targets[B] = self.buffer.sample(cfg.batch_size, self.device)
     样本不足（len(buffer) < batch_size）时直接 return None —— 别用一两条样本更新

  2) 拼输入（这一步就是打分流程里的 s ⊕ a）
        x = torch.cat([states, actions], dim=1)        # [B, 199]

  3) 前向
        pred = self.net(x)                             # [B, 1]

  4) 目标整理成同形状
        target = targets.unsqueeze(1)                  # [B] → [B, 1]

  5) 损失
        loss = torch.nn.functional.mse_loss(pred, target)

  6) 三步固定套路（背下来，以后所有 PyTorch 训练都是这个骨架）
        self.optimizer.zero_grad()     # 清掉上一轮残留的梯度
        loss.backward()                # 反向传播：算 ∂L/∂θ
        self.optimizer.step()          # 梯度下降：θ ← θ − α·∇L

  7) 返回 loss.item()（Python 浮点，方便日志记录）

三个必踩的坑：
  - zero_grad() 每次都要调：PyTorch 的梯度是「累加」的，不清就会越滚越大
  - 不要在 update 里包 @torch.no_grad()：训练需要梯度（采集才需要 no_grad）
  - 返回 loss.item() 而不是 loss 张量本身：张量挂着一整条计算图，会占内存

关于优化器：
    Adam 是「自适应学习率的 SGD」—— 它为每个参数单独维护梯度的一阶/二阶矩，
    自动缩放步长，比朴素 SGD 省去大量调参。默认用它就行。
"""
import torch

from encoding import ACTION_DIM, STATE_DIM

INPUT_DIM = STATE_DIM + ACTION_DIM      # 199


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