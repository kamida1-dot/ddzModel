"""训练入口 —— 把采集（actor）与更新（learner）串起来。

跑法（在 ddz/ 目录下）：
    python run_train.py                              # 默认 3000 局，只训练
    python run_train.py 200                          # 跑 200 局（先小规模验证 pipeline）
    python run_train.py 3000 --live                  # 训练 + 本机实时面板
    python run_train.py 3000 --live --eval-every 300 --eval-games 100 --port 8001

--live 做的三件事：
    1) 每 eval_every 局自动评估一次胜率（对手是随机 AI），把结果写成曲线上的一个点
    2) 每次打印日志时把"当前局数 / ε / 近期 loss"写进快照，面板顶部数字是活的
    3) 在本机起一个小服务，浏览器打开就能看 —— 与训练同进程，只监听本机端口

为什么评估嵌在训练里而不是另开一个脚本：
    另开脚本只能读到"存盘那一刻"的旧权重。嵌在循环里读到的是当下网络，
    所以曲线才是真·实时；而且评估点和训练局数是同一时间轴，横轴直接就是训练进度。

v1 为什么是单进程：
    采集和更新在同一个进程里顺序跑 —— 最简单、最好调试。先跑通 pipeline，
    确认 loss 会降、不崩，再考虑性能。

v2 才拆多进程（CPU 进程池采集 + 主进程训练），理由是：
    环境模拟（跑牌局）是纯 CPU 计算，是真正的瓶颈；GPU 大部分时间在等数据。
"""
import os
import sys
import time

import torch

from evaluation.evaluate import full_evaluation
from live import start_server
from model import QNet
from train.buffer import Buffer
from train.collector import OpponentPool, collect_episode
from train.config import Config
from train.stats import LiveStats
from train.trainer import Trainer

TOTAL_EPISODES = 3000
DEFAULT_PORT = 8000


def pick_device():
    """有 CUDA 就用 5060，否则退回 CPU。"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args(raw):
    """解析 --flag value / --flag=value；不带 -- 的参数按位置参数收集（数字=局数）。

    不用 argparse 的原因：参数就这么几个，手写十几行看得更清楚，也不多一层报错信息。
    """
    opts, pos = {}, []
    i = 0
    while i < len(raw):
        arg = raw[i]
        if arg.startswith("--"):
            name = arg[2:]
            if "=" in name:
                name, value = name.split("=", 1)
                opts[name] = value
            elif i + 1 < len(raw) and not raw[i + 1].startswith("--"):
                opts[name] = raw[i + 1]
                i += 1
            else:
                opts[name] = "true"           # 纯开关，如 --live
        else:
            pos.append(arg)
        i += 1
    return opts, pos


def _log_eval(stats, net, device, episode, cfg, baseline):
    """跑一次评估，把结果写成曲线上的一个点；返回可复用的基准。

    评估用固定的 seed，所以每个评估点面对的是同一批牌局 —— 前后可比，
    曲线上的波动才真的是模型在变，而不是运气在变。
    """
    data = full_evaluation(net, device, games=cfg.eval_games, seed=0, baseline=baseline)
    m, b = data["model"], data["baseline"]
    point = {
        "episode": episode,
        "total": round(m["win_rate"], 4),
        "landlord": round(m["as_landlord"]["win_rate"], 4),
        "peasant": round(m["as_peasant"]["win_rate"], 4),
        "base_total": round(b["win_rate"], 4),
        "base_landlord": round(b["as_landlord"]["win_rate"], 4),
        "base_peasant": round(b["as_peasant"]["win_rate"], 4),
    }
    stats.add_point(**point)
    print(f"  [eval] ep {episode:6d} | 总 {point['total'] * 100:5.1f}%"
          f" | 地主 {point['landlord'] * 100:5.1f}%"
          f" | 农民 {point['peasant'] * 100:5.1f}%"
          f" | 基准 {point['base_total'] * 100:5.1f}%")
    return b


def main(episodes, opts):
    cfg = Config()
    if "eval-every" in opts:
        cfg.eval_every = int(opts["eval-every"])
    if "eval-games" in opts:
        cfg.eval_games = int(opts["eval-games"])

    torch.manual_seed(cfg.seed)
    device = pick_device()
    print(f"device: {device}")

    net = QNet(hidden=cfg.hidden).to(device)
    buffer = Buffer(cfg.buffer_capacity, seed=cfg.seed)
    pool = OpponentPool(cfg.opponent_pool_size)      # 历史快照池：给自博弈一个"固定靶"
    trainer = Trainer(net, buffer, cfg, device=device)

    # --- 实时面板：只在 --live 时开（默认训练不付评估的额外开销）---
    stats = None
    if "live" in opts:
        stats = LiveStats(
            cfg.live_path,
            total_episodes=episodes,
            config={
                "lr": cfg.lr, "gamma": cfg.gamma, "batch_size": cfg.batch_size,
                "hidden": cfg.hidden, "eval_every": cfg.eval_every, "eval_games": cfg.eval_games,
            },
        )
        try:
            _, url = start_server(cfg.live_path, port=int(opts.get("port", DEFAULT_PORT)))
            print(f"\n  实时面板：{url}   （面板与训练同进程，Ctrl+C 一起停）\n")
        except OSError as e:
            print(f"\n  实时面板启动失败（端口被占用？）：{e}")
            print("  换个端口重试：--port 8001\n")

    baseline = None                       # 随机基准算一次就够，之后复用
    loss_sum, loss_n = 0.0, 0

    for ep in range(1, episodes + 1):
        # --- 采集一整局 ---
        eps = cfg.epsilon_at(ep)
        samples = collect_episode(net, device, eps, cfg.gamma, seed=cfg.seed + ep,
                                  pool=pool, opponent_prob=cfg.opponent_prob)
        buffer.add(samples)

        # --- 攒够就更新一次参数 ---
        loss = None
        if ep % cfg.episodes_per_update == 0 and len(buffer) >= cfg.batch_size:
            loss = trainer.update()
            if loss is not None:
                loss_sum += loss
                loss_n += 1

        # --- 定期清空缓冲区，对抗样本陈旧化 ---
        if ep % cfg.clear_buffer_every == 0:
            buffer.clear()

        # --- 定期把当前权重冻一份丢进对手池（ε 一起冻住：快照得是"固定靶"）---
        if ep % cfg.pool_snapshot_every == 0:
            pool.snapshot(net, eps)

        # --- 日志 ---
        if ep % cfg.log_every == 0:
            avg_loss = (loss_sum / loss_n) if loss_n else None
            loss_str = "n/a" if avg_loss is None else f"{avg_loss:.5f}"
            print(f"ep {ep:6d} | buffer {len(buffer):7d} | pool {len(pool):2d}"
                  f" | eps {eps:.3f} | loss {loss_str}")
            if stats:
                stats.update_latest(
                    episode=ep,
                    epsilon=round(eps, 4),
                    loss=None if avg_loss is None else round(avg_loss, 5),
                    buffer=len(buffer),
                )
            loss_sum, loss_n = 0.0, 0          # 这个窗口的 loss 清掉，下次算"近 log_every 局"的均值

        # --- 评估点（曲线上的一个点）---
        if stats and cfg.eval_every > 0 and ep % cfg.eval_every == 0:
            baseline = _log_eval(stats, net, device, ep, cfg, baseline)

        # --- 存档 ---
        if ep % cfg.save_every == 0:
            os.makedirs(os.path.dirname(cfg.ckpt_path), exist_ok=True)
            torch.save(net.state_dict(), cfg.ckpt_path)
            print(f"  saved -> {cfg.ckpt_path}")

    os.makedirs(os.path.dirname(cfg.ckpt_path), exist_ok=True)
    torch.save(net.state_dict(), cfg.ckpt_path)
    print("done.")

    # --- 训练完了别急着退：面板留着，方便回头看曲线 ---
    if stats:
        # 把顶部数字对齐到"最终一局"，免得停在最后一次 log_every 上（比如 200/220）
        stats.update_latest(
            episode=episodes,
            epsilon=round(cfg.epsilon_at(episodes), 4),
            buffer=len(buffer),
        )
        stats.finish()
        print("\n面板仍在运行，按 Ctrl+C 退出。")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            print("已退出。")


if __name__ == "__main__":
    opts, pos = parse_args(sys.argv[1:])
    main(int(pos[0]) if pos else TOTAL_EPISODES, opts)
