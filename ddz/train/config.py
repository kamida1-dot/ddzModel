"""训练超参数。全部用默认值就能直接开跑；要调参改这里一处。

@dataclass 是 Python 的语法糖：下面每行"字段: 类型 = 默认值"会自动变成
__init__ 的参数，写成 Config(lr=1e-3) 即可覆盖。
"""
from dataclasses import dataclass


@dataclass
class Config:
    # --- 优化 ---
    lr: float = 1e-4                 # 学习率
    batch_size: int = 256            # 每次更新拿多少条样本
    gamma: float = 0.99              # 折扣因子：越远的回报打越多折

    # --- 探索 ---
    epsilon_start: float = 0.05      # 初始探索率
    epsilon_end: float = 0.01        # 最低探索率
    epsilon_decay_games: int = 5000  # 多少局之内线性衰减到 epsilon_end

    # --- 数据 ---
    buffer_capacity: int = 200_000   # 缓冲区容量（条数）
    clear_buffer_every: int = 2000   # 每多少局清空一次（对抗样本陈旧化）

    # --- 节奏与日志 ---
    episodes_per_update: int = 2     # 每采集多少局做一次参数更新
    log_every: int = 200             # 每多少局打印一次
    save_every: int = 2000           # 每多少局存一次权重
    ckpt_path: str = "ckpt/qnet.pt"  # 权重保存路径

    # --- 网络与环境 ---
    hidden: int = 512                # 隐藏层宽度
    seed: int = 0

    def epsilon_at(self, episode):
        """第 episode 局的探索率：从 start 线性衰减到 end。"""
        t = min(1.0, episode / max(1, self.epsilon_decay_games))
        return self.epsilon_start + t * (self.epsilon_end - self.epsilon_start)
