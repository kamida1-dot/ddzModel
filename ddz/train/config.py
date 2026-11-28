"""训练超参数。全部用默认值就能直接开跑；要调参改这里一处。"""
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

    # --- 对手池（让自博弈的对手不总是"当下这一个网络"）---
    opponent_pool_size: int = 8      # 池容量：最多存几份历史快照
    opponent_prob: float = 0.3       # 多大比例的局用历史快照坐对手位（0 = 退回纯自博弈）
    pool_snapshot_every: int = 500   # 每多少局把当前权重存一份进池

    # --- 外部强对手：DouZero 公开预训练权重（0 = 关闭）---
    douzero_prob: float = 0.0        # 多大比例的局进入 DouZero 剧本对练（与快照局互斥）
    douzero_dir: str = "baselines/douzero_WP"   # 三个 ckpt 所在目录
    douzero_landlord_prob: float = 0.6667   # 剧本A（模型地主）占比；A产1条样本链、B产2条，2/3 ≈ 1:1

    # --- vs DouZero 专项评估（双剧本，写 report/douzero_data.js 给网页用）---
    eval_douzero_every: int = 100_000   # 局；0 = 关闭
    eval_douzero_games: int = 100       # 每次每剧本打多少局

    # --- 节奏与日志 ---
    episodes_per_update: int = 2     # 每采集多少局做一次参数更新
    log_every: int = 200             # 每多少局打印一次
    save_every: int = 2000           # 每多少局存一次权重
    ckpt_path: str = "ckpt/qnet.pt"  # 权重保存路径

    # --- 实时面板（--live 时生效）---
    eval_every: int = 500            # 每多少局评估一次（0 = 不评估）
    eval_games: int = 200            # 每次评估打多少局
    live_path: str = "report/live.json"   # 实时数据快照的落盘位置

    # --- 网络与环境 ---
    hidden: int = 512                # 隐藏层宽度
    seed: int = 0

    def epsilon_at(self, episode):
        """第 episode 局的探索率：从 start 线性衰减到 end。"""
        t = min(1.0, episode / max(1, self.epsilon_decay_games))
        return self.epsilon_start + t * (self.epsilon_end - self.epsilon_start)


@dataclass
class ConfigV2(Config):
    """v2（LSTM 历史建模 + 多进程采集）的超参，按百万局量级重新定。"""

    # --- 网络 ---
    lstm_hidden: int = 128                   # LSTM 记忆向量维度

    # --- 数据（v2 样本带序列，单条更大 → 容量必须重定）---
    buffer_capacity: int = 120_000            # ≈ 250 MB（v1 的 20 万条会到 800 MB）
    clear_buffer_every: int = 5_000           # 局

    # --- 优化 ---
    batch_size: int = 512
    lr: float = 1e-4
    lam: float = 0.7                          # λ-return 的 λ：1=纯 MC，0=一步 TD（见 collector_v2）

    # --- 探索（按百万局量级拉长衰减）---
    epsilon_start: float = 0.15
    epsilon_end: float = 0.02
    epsilon_decay_games: int = 200_000

    # --- 节奏与日志 ---
    episodes_per_update: int = 8              # 每采集多少局做一次参数更新
    log_every: int = 2_000                    # 局
    save_every: int = 50_000                  # 局
    ckpt_path: str = "ckpt/qnet_v22.pt"       # v2.2（信念块 + 对手身份位，静态块 241 维）

    # --- 多进程（异步采集）---
    n_workers: int = 0                        # 0 = 自动（CPU 核数 − 8，留核给主进程/系统）
    episodes_per_job: int = 6                 # 每个任务跑几局
    in_flight_jobs: int = 0                   # 0 = 自动（2×worker 数）；陈旧度上限 = 它 × 每任务局数
    broadcast_every_episodes: int = 2_000     # 每完成多少局把新权重广播给 worker

    # --- 实时面板 ---
    eval_every: int = 20_000                  # 局
    eval_games: int = 150
    live_path: str = "report/live_v2.json"
