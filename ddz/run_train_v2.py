"""v2 训练入口 —— LSTM 历史建模 + 异步多进程采集。

跑法（在 ddz/ 目录下）：
    python run_train_v2.py                      # 默认 300 万局（约一晚上）
    python run_train_v2.py 20000 --workers 4    # 小规模烟测
    python run_train_v2.py 3000000 --live       # 训练 + 本机实时面板（端口自动挑空闲的）
    python run_train_v2.py 3000000 --live --resume
        # 从 ckpt/qnet_v2.pt 接着跑：权重 + 局数 + 面板曲线一起接上。
        # 机器半夜关机 / 进程被杀之后，用它接着跑，不用从头再来。

与 v1（run_train.py）的差别：
    1) 采集在多进程里跑（AsyncCollector），且与训练**重叠** —— 主进程不再有"等采集"的空窗
    2) 前向要先"序列 → LSTM 记忆"再打分，所以训练侧用 SeqTrainer + SeqBuffer
    3) 评估多了一条贪心基线（v1 只有随机基线，参考价值太低）
    4) 进度同时写进 report/train_v2.log（一晚上的东西，终端滚掉了还能回看）
    5) 断点续跑：权重 + 局数 + 曲线都存盘，重启不丢进度

为什么是异步：
    同步轮次里"下发 → 等回 → 训练 → 再下发"是串行的，训练那段时间十几个 worker
    全在空转（实测每轮 72 局里约 1/3 时间花在训练）。把采集挪到后台线程后两者重叠，
    吞吐约 ×1.5，而且 GPU 不再空转 —— 于是"每几局更新一次"可以调小、多要梯度步数。

卡死检测（跑通宵最怕静默挂起）：
    主循环盯着采集侧的"存活 worker 数"和"距上次回传的秒数"，超过阈值就带着 traceback
    报错退出并保存权重 —— 宁可早早失败，也不要停在一个看起来在跑、实际没数据的循环里。
"""
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime, timedelta

import torch

from evaluation.evaluate_v2 import full_evaluation
from live import start_server
from model_v2 import LSTMQNet
from run_train import parse_args, pick_device
from train.actor import AsyncCollector, _rss_mb, _state_cpu
from train.buffer_v2 import SeqBuffer
from train.config import ConfigV2
from train.stats import LiveStats
from train.trainer_v2 import SeqTrainer

DEFAULT_EPISODES = 3_000_000
LOG_PATH = "report/train_v2.log"


def _state_path(cfg):
    """断点账本跟着权重文件名走 —— 两代权重（v2.0 / v2.1）各有各的进度。"""
    return cfg.ckpt_path.replace(".pt", ".state.json")


MAX_UPDATES_PER_LOOP = 4                    # 一次主循环最多做几次更新（保持循环响应性）
STALL_SECONDS = 300                         # 多久没回传就认定卡死（12 worker 时静默 5 分钟必然有问题）


def _log(msg):
    """打印 + 追加进日志文件（终端滚掉也不怕）。"""
    print(msg, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(LOG_PATH)), exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def _parse_deadline(spec, now=None):
    """'HH:MM' → 下一个该时刻的 datetime（今天已过就顺延到明天）。

    跑通宵用：`--until 10:00` 就是"跑到明天上午 10 点"。
    纯按**墙上时钟**判断，不受吞吐波动影响 —— 用局数当停点会因速率变化而跑偏。
    now 可注入，方便测试。
    """
    hh, mm = (int(x) for x in spec.split(":"))
    now = now or datetime.now()
    when = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return when if when > now else when + timedelta(days=1)


def _save_state(net, cfg, episode):
    """存权重 + 存"跑到第几局"，两者配套，续跑时才接得上。"""
    os.makedirs(os.path.dirname(os.path.abspath(cfg.ckpt_path)), exist_ok=True)
    torch.save(net.state_dict(), cfg.ckpt_path)
    with open(_state_path(cfg), "w", encoding="utf-8") as f:
        json.dump({"episode": episode, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    return cfg.ckpt_path


def _read_offset(cfg):
    """读上次存下的局数；文件不在/坏了就返回 0（当作从头跑）。"""
    try:
        with open(_state_path(cfg), encoding="utf-8") as f:
            return int(json.load(f).get("episode", 0))
    except (OSError, ValueError, TypeError):
        return 0


def _eval_point(stats, net, device, ep, cfg, baselines):
    """跑一次评估（vs 随机 + vs 贪心），写曲线点并打印。"""
    data, baselines = full_evaluation(net, device, games=cfg.eval_games, seed=0,
                                      baselines=baselines)
    rnd, grd = data["random"], data["greedy"]
    m, b, g = rnd["model"], rnd["baseline"], grd["model"]
    stats.add_point(
        episode=ep,
        total=round(m["win_rate"], 4),
        landlord=round(m["as_landlord"]["win_rate"], 4),
        peasant=round(m["as_peasant"]["win_rate"], 4),
        base_total=round(b["win_rate"], 4),
        base_landlord=round(b["as_landlord"]["win_rate"], 4),
        base_peasant=round(b["as_peasant"]["win_rate"], 4),
        greedy_total=round(g["win_rate"], 4),
        greedy_landlord=round(g["as_landlord"]["win_rate"], 4),
        greedy_peasant=round(g["as_peasant"]["win_rate"], 4),
    )
    _log(f"  [eval] ep {ep:8d} | vs随机 总 {m['win_rate'] * 100:5.1f}%"
         f"（地主 {m['as_landlord']['win_rate'] * 100:5.1f}%"
         f" / 农民 {m['as_peasant']['win_rate'] * 100:5.1f}%）"
         f" | vs贪心 总 {g['win_rate'] * 100:5.1f}%"
         f"（地主 {g['as_landlord']['win_rate'] * 100:5.1f}%"
         f" / 农民 {g['as_peasant']['win_rate'] * 100:5.1f}%）"
         f" | 随机基准 {b['win_rate'] * 100:5.1f}%")
    return baselines


# --- vs DouZero 专项评估（双剧本）与网页数据落盘 ---
# 公平基线：2026-10-20 240 局专项测定（三 DouZero 互打，同 seed 口径），不随训练变化
DZ_BASELINE = {"A": 40.4, "B": 59.6, "n": 240}
# 起点：接入剧本对练前 qnet_v23 权重的专项评估（240 局/剧本）
DZ_START_POINT = {"ep": 9_073_128, "A": 30.4, "B": 46.2, "n": 240}


def _write_douzero_js(cfg, points):
    """把 vs DouZero 评估点写成 report/douzero_data.js（网页 <script src> 直接读）。"""
    out_dir = os.path.dirname(cfg.live_path) or "."
    data = {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "baseline": DZ_BASELINE, "points": points}
    path = os.path.join(out_dir, "douzero_data.js")
    # 保留手工写入的 final 复测结果：训练内评估重写文件时不能把它冲掉
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                old = json.loads(re.search(r"var DZ_DATA = (\{.*\});", f.read(), re.S).group(1))
            if "final" in old:
                data["final"] = old["final"]
        except (OSError, ValueError, AttributeError):
            pass
    with open(path, "w", encoding="utf-8") as f:
        f.write("var DZ_DATA = " + json.dumps(data, ensure_ascii=False) + ";\n")
    return path


def _load_douzero_points(cfg):
    """续跑时读回已有的评估点 —— 否则重写文件会把历史轨迹覆盖成只剩起点。"""
    path = os.path.join(os.path.dirname(cfg.live_path) or ".", "douzero_data.js")
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.loads(re.search(r"var DZ_DATA = (\{.*\});", f.read(), re.S).group(1))
        return data.get("points", []) or []
    except (OSError, ValueError, AttributeError):
        return []


def _eval_douzero_point(cfg, net, device, ep, dz_agent, points):
    """双剧本各打 eval_douzero_games 局（ε=0），追加评估点并刷新网页数据。"""
    from agents.lstm_agent import LSTMAgent, observe_all
    from env.game import Game

    n = cfg.eval_douzero_games
    rates = {}
    for name, model_as_landlord in (("A", True), ("B", False)):
        wins = 0
        for i in range(n):
            game = Game(seed=(ep + i) * 1000)
            landlord = game.landlord
            agents = [None, None, None]
            # opp_frozen=1.0：与训练侧剧本对练一致，避免身份位在训练/评估间分叉
            if model_as_landlord:
                agents[landlord] = LSTMAgent(net, device=device, epsilon=0.0, seed=i * 7,
                                             opp_frozen=1.0)
                for p in range(3):
                    if p != landlord:
                        agents[p] = dz_agent
            else:
                agents[landlord] = dz_agent
                farmer_a, farmer_b = (p for p in range(3) if p != landlord)
                agents[farmer_a] = LSTMAgent(net, device=device, epsilon=0.0, seed=i * 7,
                                             opp_frozen=1.0)
                agents[farmer_b] = LSTMAgent(net, device=device, epsilon=0.0, seed=i * 7 + 3,
                                             opp_frozen=1.0)
            while not game.is_over():
                p = game.current_player()
                action = agents[p].choose(game)
                counts, info = action
                observe_all(agents, p, counts, info, game.landlord)
                game.step(action)
            landlord_won = game.winner() == landlord
            wins += int(landlord_won if model_as_landlord else not landlord_won)
        rates[name] = round(wins / n * 100, 1)
        _log(f"  [eval-dz] 剧本{name} ep {ep} | vs DouZero {rates[name]}%（{wins}/{n}）")

    points.append({"ep": ep, "A": rates["A"], "B": rates["B"], "n": n, "flag": 1})
    path = _write_douzero_js(cfg, points)
    _log(f"  [eval-dz] 网页数据已更新 -> {path}")
    return points


def _wait_forever():
    """训练结束后别退出：面板留着，方便回头看曲线。"""
    _log("面板仍在运行，按 Ctrl+C 退出。")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        _log("已退出。")


def main(total_episodes, opts):
    cfg = ConfigV2()
    for key, field in (("workers", "n_workers"), ("episodes-per-job", "episodes_per_job"),
                       ("in-flight", "in_flight_jobs"), ("broadcast-every", "broadcast_every_episodes"),
                       ("eval-every", "eval_every"), ("eval-games", "eval_games"),
                       ("episodes-per-update", "episodes_per_update"),
                       ("save-every", "save_every")):
        if key in opts:
            setattr(cfg, field, int(opts[key]))
    if "douzero-prob" in opts:
        cfg.douzero_prob = float(opts["douzero-prob"])
    if "douzero-dir" in opts:
        cfg.douzero_dir = opts["douzero-dir"]
    if "douzero-landlord-prob" in opts:
        cfg.douzero_landlord_prob = float(opts["douzero-landlord-prob"])
    if "opponent-prob" in opts:
        cfg.opponent_prob = float(opts["opponent-prob"])
    if "ckpt" in opts:
        cfg.ckpt_path = opts["ckpt"]
    if "live-path" in opts:
        cfg.live_path = opts["live-path"]
    if cfg.n_workers <= 0:
        cfg.n_workers = max(2, (os.cpu_count() or 4) - 8)   # 留核给主进程/系统（内存也更稳）

    torch.manual_seed(cfg.seed)
    device = pick_device()

    _log(f"\n=== v2 训练开始 {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
    net = LSTMQNet(hidden=cfg.hidden, lstm_hidden=cfg.lstm_hidden).to(device)
    offset = 0
    if "resume" in opts:
        offset = _read_offset(cfg)
        if os.path.exists(cfg.ckpt_path):
            net.load_state_dict(torch.load(cfg.ckpt_path, map_location=device))
            _log(f"resume <- {cfg.ckpt_path}（上次跑到 {offset} 局，接着往下记）")
        else:
            offset = 0
            _log(f"想续跑但找不到 {cfg.ckpt_path}，从 0 开始")

    params = sum(p.numel() for p in net.parameters())
    total = offset + total_episodes
    _log(f"device {device} | workers {cfg.n_workers} | 每个任务 {cfg.episodes_per_job} 局"
         f" | 目标 {total} 局（本轮再跑 {total_episodes}）| 每 {cfg.episodes_per_update} 局更新一次")
    _log(f"lr {cfg.lr} | batch {cfg.batch_size} | ε {cfg.epsilon_start}→{cfg.epsilon_end}"
         f"（{cfg.epsilon_decay_games} 局内）| buffer {cfg.buffer_capacity} | 参数量 {params:,}")
    _log(f"对手：快照 {cfg.opponent_prob:.0%} | DouZero 剧本对练 {cfg.douzero_prob:.0%}"
         f"（{cfg.douzero_dir}，剧本A模型地主 {cfg.douzero_landlord_prob:.0%} / 剧本B模型双农民"
         f" {1 - cfg.douzero_landlord_prob:.0%}）| 其余纯自博弈")

    buffer = SeqBuffer(cfg.buffer_capacity, seed=cfg.seed)
    trainer = SeqTrainer(net, buffer, cfg, device=device)
    collector = AsyncCollector(cfg.n_workers, cfg, seed_base=cfg.seed + offset,
                               episodes_per_job=cfg.episodes_per_job,
                               in_flight_jobs=cfg.in_flight_jobs or None).start()
    collector.set_weights(_state_cpu(net))        # 第一份权重必须先放进去：没权重不下发任何任务
    collector.set_run_params(cfg.epsilon_at(offset), cfg.opponent_prob)

    stats = None
    if "live" in opts:
        # 旧曲线必须先读出来：LiveStats 一构造就会落盘，把文件覆盖成空快照
        old_points, old_started = [], None
        if offset and os.path.exists(cfg.live_path):
            try:                                    # 续跑时把上一段的曲线接上（同一张图看全程）
                with open(cfg.live_path, encoding="utf-8") as f:
                    old = json.load(f)
                old_points = old.get("points", [])
                old_started = old.get("started_at")
            except (OSError, ValueError):
                pass
        stats = LiveStats(cfg.live_path, total_episodes=total, config={
            "lr": cfg.lr, "batch_size": cfg.batch_size, "gamma": cfg.gamma,
            "hidden": cfg.hidden, "lstm_hidden": cfg.lstm_hidden,
            "workers": cfg.n_workers, "eval_every": cfg.eval_every,
            "eval_games": cfg.eval_games, "resumed_from": offset,
        })
        if old_points:
            stats.data["points"] = old_points
        if old_started:
            stats.data["started_at"] = old_started
        stats.flush()
        try:
            _, url = start_server(cfg.live_path, port=int(opts.get("port", 0)))
            _log(f"实时面板：{url}   （与训练同进程，Ctrl+C 一起停）")
        except OSError as e:
            _log(f"实时面板启动失败：{e}")

    # --- vs DouZero 网页评估：主进程留一份 DouZeroAgent，定期双剧本打分 ---
    dz_agent, dz_points, last_dz_eval = None, [], offset
    if stats and cfg.douzero_prob > 0 and cfg.eval_douzero_every > 0:
        from agents.douzero_agent import DouZeroAgent
        dz_agent = DouZeroAgent(cfg.douzero_dir, device=device)
        dz_points = _load_douzero_points(cfg) or [DZ_START_POINT]
        _log(f"vs DouZero 网页评估：每 {cfg.eval_douzero_every} 局，双剧本各"
             f" {cfg.eval_douzero_games} 局（沿用 {len(dz_points)} 个历史点）"
             f" -> {_write_douzero_js(cfg, dz_points)}")

    done, last_done, pending = 0, 0, 0
    deadline = _parse_deadline(opts["until"]) if "until" in opts else None
    if deadline is not None:
        _log(f"到点收工：{deadline:%Y-%m-%d %H:%M}")
    # 日志/评估/存档/清空按"全局局数 ep"（含续跑偏移）触发；权重广播按"本轮完成的局数 done"触发，
    # 所以它必须从 0 起算，不能带 offset（否则续跑时第一份权重永远广播不出去）。
    last_log, last_eval, last_save, last_clear = (offset,) * 4
    last_broadcast = 0
    loss_sum, loss_n = 0.0, 0
    baselines = None                                        # 随机基准算一次就复用（跟训练无关）
    t0 = time.time()
    alive_zero_since = None
    ep = offset

    try:
        while ep < total:
            if deadline is not None and datetime.now() >= deadline:
                _log(f"\n到点（{deadline:%m-%d %H:%M}），先存权重再收工。")
                break
            samples = collector.drain()
            if samples:
                buffer.add(samples)

            st = collector.stats()
            done = st["episodes"]
            ep = offset + done

            # --- 参数更新：攒够 episodes_per_update 局就更新一次（每次循环最多几次，保持响应） ---
            pending += done - last_done
            last_done = done
            updates = 0
            while pending >= cfg.episodes_per_update and updates < MAX_UPDATES_PER_LOOP:
                pending -= cfg.episodes_per_update
                loss = trainer.update()
                if loss is not None:
                    loss_sum += loss
                    loss_n += 1
                updates += 1
            if not updates and not samples:
                time.sleep(0.02)                        # 没活干就小睡一下，别烧 CPU

            avg = (loss_sum / loss_n) if loss_n else None

            # --- 权重广播（陈旧度上限 = in_flight × 每任务局数） ---
            if done - last_broadcast >= cfg.broadcast_every_episodes:
                collector.set_weights(_state_cpu(net))
                last_broadcast = done
            collector.set_run_params(cfg.epsilon_at(ep), cfg.opponent_prob)

            # --- 卡死检测：worker 全灭 / 长时间没有任何回传 ---
            if st["alive_workers"] == 0:
                alive_zero_since = alive_zero_since or time.time()
                if time.time() - alive_zero_since > 120:
                    err = st["errors"][-1] if st["errors"] else "（worker 无报错，进程直接消失）"
                    raise RuntimeError(f"所有 worker 都没了，且 120 秒没起来：\n{err}")
            else:
                alive_zero_since = None
            if st["sec_since_result"] > STALL_SECONDS:
                raise TimeoutError(f"{st['sec_since_result']:.0f} 秒没有任何回传 —— 判定卡死")

            if stats:
                stats.update_latest(episode=ep, epsilon=round(cfg.epsilon_at(ep), 4),
                                    buffer=len(buffer),
                                    loss=None if avg is None else round(avg, 5),
                                    ep_per_sec=round(st["rate"], 1),
                                    workers=f"{st['alive_workers']}/{cfg.n_workers}")

            # --- 日志 ---
            if ep - last_log >= cfg.log_every:
                elapsed = time.time() - t0
                mem = _rss_mb(os.getpid())
                _log(f"ep {ep:8d}/{total} | {done / max(1e-9, elapsed):6.1f}"
                     f" 局/秒(本轮) | 已跑 {elapsed / 3600:.2f}h | buffer {len(buffer):7d}"
                     f" | eps {cfg.epsilon_at(ep):.3f}"
                     f" | loss {'n/a' if avg is None else f'{avg:.5f}'}"
                     f" | workers {st['alive_workers']}/{cfg.n_workers}"
                     f" | 内存 master {0 if mem is None else round(mem)}MB"
                     f" + worker {st['worker_rss_mb']}MB")
                if st["errors"]:
                    _log(f"  ！worker 报错 {len(st['errors'])} 次，最近一次：\n{st['errors'][-1]}")
                if st["revived_workers"]:
                    _log(f"  ！已重启 worker {st['revived_workers']} 次")
                loss_sum, loss_n = 0.0, 0
                last_log = ep

            # --- 定期清空缓冲区（对抗样本陈旧化）---
            if ep - last_clear >= cfg.clear_buffer_every:
                buffer.clear()
                last_clear = ep

            # --- 评估点 ---
            if stats and cfg.eval_every > 0 and ep - last_eval >= cfg.eval_every:
                baselines = _eval_point(stats, net, device, ep, cfg, baselines)
                last_eval = ep

            # --- vs DouZero 双剧本评估（网页数据）---
            if (dz_agent is not None and cfg.eval_douzero_every > 0
                    and ep - last_dz_eval >= cfg.eval_douzero_every):
                try:
                    dz_points = _eval_douzero_point(cfg, net, device, ep, dz_agent, dz_points)
                except Exception:                   # noqa: BLE001 —— 网页评估失败不拖垮训练
                    _log("  ！vs DouZero 评估出错（忽略，继续训练）：\n"
                         + traceback.format_exc())
                last_dz_eval = ep

            # --- 存档（权重 + 局数，配套存）---
            if ep - last_save >= cfg.save_every:
                _log(f"  saved -> {_save_state(net, cfg, ep)}")
                last_save = ep
    except KeyboardInterrupt:
        _log("\n收到 Ctrl+C，先存权重再收工。")
    except Exception:                                       # noqa: BLE001 —— 任何异常都要先保住权重
        _log("\n！训练中断：\n" + traceback.format_exc())
    finally:
        _log(f"权重已保存 -> {_save_state(net, cfg, ep)}（跑到 {ep} 局）")
        collector.stop()

    _log(f"训练结束，共 {ep} 局，本轮用时 {(time.time() - t0) / 3600:.2f} 小时。")
    if stats:
        stats.update_latest(episode=ep, buffer=len(buffer))
        stats.finish()
        _wait_forever()


if __name__ == "__main__":
    opts, pos = parse_args(sys.argv[1:])
    main(int(pos[0]) if pos else DEFAULT_EPISODES, opts)
