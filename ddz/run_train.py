"""训练入口 —— 把采集（actor）与更新（learner）串起来。

跑法（在 ddz/ 目录下）：
    python run_train.py            # 默认 3000 局
    python run_train.py 200        # 跑 200 局（先小规模验证 pipeline 通不通）

v1 为什么是单进程：
    采集和更新在同一个进程里顺序跑 —— 最简单、最好调试。先跑通 pipeline，
    确认 loss 会降、不崩，再考虑性能。

v2 才拆多进程（CPU 进程池采集 + 主进程训练），理由是：
    环境模拟（跑牌局）是纯 CPU 计算，是真正的瓶颈；GPU 大部分时间在等数据。
"""
import os
import sys

import torch

from model import QNet
from train.buffer import Buffer
from train.collector import collect_episode
from train.config import Config
from train.trainer import Trainer

TOTAL_EPISODES = 3000


def pick_device():
    """有 CUDA 就用 5060，否则退回 CPU。"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(episodes):
    cfg = Config()
    torch.manual_seed(cfg.seed)
    device = pick_device()
    print(f"device: {device}")

    net = QNet(hidden=cfg.hidden).to(device)
    buffer = Buffer(cfg.buffer_capacity, seed=cfg.seed)
    trainer = Trainer(net, buffer, cfg, device=device)

    for ep in range(1, episodes + 1):
        # --- 采集一整局 ---
        eps = cfg.epsilon_at(ep)
        samples = collect_episode(net, device, eps, cfg.gamma, seed=cfg.seed + ep)
        buffer.add(samples)

        # --- 攒够就更新一次参数 ---
        loss = None
        if ep % cfg.episodes_per_update == 0 and len(buffer) >= cfg.batch_size:
            loss = trainer.update()

        # --- 定期清空缓冲区，对抗样本陈旧化 ---
        if ep % cfg.clear_buffer_every == 0:
            buffer.clear()

        # --- 日志 ---
        if ep % cfg.log_every == 0:
            loss_str = "n/a" if loss is None else f"{loss:.5f}"
            print(f"ep {ep:6d} | buffer {len(buffer):7d} | eps {eps:.3f} | loss {loss_str}")

        # --- 存档 ---
        if ep % cfg.save_every == 0:
            os.makedirs(os.path.dirname(cfg.ckpt_path), exist_ok=True)
            torch.save(net.state_dict(), cfg.ckpt_path)
            print(f"  saved -> {cfg.ckpt_path}")

    os.makedirs(os.path.dirname(cfg.ckpt_path), exist_ok=True)
    torch.save(net.state_dict(), cfg.ckpt_path)
    print("done.")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else TOTAL_EPISODES
    main(n)
