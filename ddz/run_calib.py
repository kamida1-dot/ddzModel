"""值校准诊断 —— 用蒙特卡洛真值给模型的 Q 打分，替代"看胜率蒙调参"。

为什么要它：
    胜率是唯一的最终裁判，但它噪声极大：150 局的农民位 ±9%，而我们要分辨的差异常常只有 3~5%，
    于是每次实验都在噪声里下判断（我们确实在 79~88% 之间震荡了 40 万局看不出趋势）。
    这里换一把便宜得多的尺子：在**固定的一批局面 + 固定的一批候选动作**上，
    用蒙特卡洛回放算出每个 (局面, 动作) 的真实价值，再看模型的 Q 有多"校准"。
    同一批局面、同一个回放策略 → 可复现、方差极小，而且**与特征版本无关**
    （真值只由策略决定，不随编码变），所以它能干净地回答"加特征有没有用"。

真值用两个固定策略算：
    Q^π(s,a) = "先走 a，之后按 π 走到底"的折扣回报（我方视角）。
    π 只要在所有对照里保持同一个，比出来的差异就有意义。
    贪心策略是确定性的 → 一次回放就是真值（方差 0）；随机策略要平均若干次才稳。

顺带一个副作用：这两个真值就是一对**监督标签**，可以直接拿去短训一个小网络做
"特征 A/B"（几分钟一轮），不必跑几十万局自博弈。

跑法（在 ddz/ 目录下）：
    python run_calib.py build                        # 生成夹具 → report/calib_fixture.json
    python run_calib.py eval ckpt/qnet_v2.pt         # 给某个权重打分
    python run_calib.py eval ckpt/qnet_v2.pt --tag before
"""
import argparse
import copy
import json
import os
import random
import sys

import numpy as np
import torch

from agents.greedy_agent import GreedyAgent
from agents.lstm_agent import LSTMAgent
from agents.random_agent import RandomAgent
from encoding_v2 import (FRAME_DIM, STATIC_DIM, encoder_for,
                         frames_from_records_np, record_of_move)
from env.game import Game
from model_v2 import LSTMQNet

GAMMA = 0.99
FIXTURE_PATH = "report/calib_fixture.json"
REPORT_DIR = "report"


# ---------- 真值回放 ----------

def _rollout_value(game, player, policy_factory, seed, gamma=GAMMA):
    """从当前局面（已经走过候选动作）继续打到底，返回该玩家的折扣回报。

    与采集器同一套折算：第 i 步的 G = γ^(N-1-i)·z。这里"打完候选动作"之后还剩 extra 步，
    所以 G = γ^extra · z[player]。
    """
    g = copy.deepcopy(game)
    agents = [policy_factory(seed + 7 * s) for s in range(3)]
    extra = 0
    while not g.is_over():
        p = g.current_player()
        g.step(agents[p].choose(g))
        extra += 1
    z = g.payoffs()[player]
    return (gamma ** extra) * z


def _value_of(game, player, action, policy, rollouts, state_key):
    """一个 (局面, 候选动作) 的真值：先走 action，再按 policy 回放。"""
    g = copy.deepcopy(game)
    g.step(action)
    if policy == "greedy":                       # 确定性 → 一次就是真值（方差 0）
        return _rollout_value(g, player, lambda s: GreedyAgent(seed=s), seed=state_key), 1
    vals = [_rollout_value(g, player, lambda s: RandomAgent(seed=s), seed=state_key * 100 + i)
            for i in range(rollouts)]
    return float(np.mean(vals)), len(vals)


def _policy_factory(name):
    if name == "greedy":
        return lambda s: GreedyAgent(seed=s)
    if name == "random":
        return lambda s: RandomAgent(seed=s)
    def mixed(seed):                             # 生成局面用：两类打法混着来，局面更杂
        return RandomAgent(seed=seed) if seed % 2 else GreedyAgent(seed=seed)
    return mixed


# ---------- 夹具 ----------

def build(states, games, candidates, rollouts):
    """生成夹具：一批固定局面 + 固定候选动作 + 各自的 MC 真值。"""
    rng = random.Random(0)
    entries = []
    for gi in range(games):
        seed = 1000 + gi
        game = Game(seed=seed)
        factory = _policy_factory("mixed")
        agents = [factory(seed + 7 * s) for s in range(3)]
        moves = []                               # [(player, counts, info), ...] 用于离线重放
        while not game.is_over():
            p = game.current_player()
            actions = game.legal()
            if len(actions) > 1 and rng.random() < 0.25 and len(entries) < states:
                chosen = sorted(rng.sample(range(len(actions)), min(candidates, len(actions))))
                cands = [actions[i] for i in chosen]         # 固定采样：与模型无关，所有对照看到同一批
                entry = {
                    "game": seed,
                    "step": len(moves),
                    "player": p,
                    "moves": list(moves),
                    "candidates": [[list(c), [int(i[0]), i[1], i[2]]] for c, i in cands],
                    "q_greedy": [],
                    "q_random": [],
                }
                for idx, (c, i) in enumerate(cands):
                    qg, _ = _value_of(game, p, (c, i), "greedy", rollouts, entry_key(seed, len(moves), idx))
                    qr, _ = _value_of(game, p, (c, i), "random", rollouts, entry_key(seed, len(moves), idx))
                    entry["q_greedy"].append(qg)
                    entry["q_random"].append(qr)
                entries.append(entry)
            action = agents[p].choose(game)
            counts, info = action
            moves.append([p, list(counts), [int(info[0]), info[1], info[2]]])
            game.step(action)
        if len(entries) >= states:
            break

    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(FIXTURE_PATH, "w", encoding="utf-8") as f:
        json.dump({"gamma": GAMMA, "states": entries}, f)
    sizes = [len(e["candidates"]) for e in entries]
    print(f"夹具已生成：{len(entries)} 个局面 / {sum(sizes)} 个 (局面,动作) → {FIXTURE_PATH}")
    print(f"  greedy 真值方差 0（确定性）；random 真值每个平均 {rollouts} 次回放")
    return entries


def entry_key(game_seed, step, idx):
    return game_seed * 100000 + step * 100 + idx


# ---------- 评估 ----------

def _load_model(path):
    """按权重里的宽度把网络建回来 —— 旧权重(169)/新权重(210) 都能评估。"""
    state = torch.load(path, map_location="cpu")
    hidden = state["head.0.weight"].shape[0]
    lstm_hidden = state["lstm.weight_hh_l0"].shape[1]
    static_dim = state["head.0.weight"].shape[1] - lstm_hidden - 90
    net = LSTMQNet(hidden=hidden, lstm_hidden=lstm_hidden, static_dim=static_dim)
    net.load_state_dict(state)
    net.eval()
    return net, static_dim


def _q_values(net, static_dim, game, player, moves, candidates):
    """把同一个局面下的所有候选动作一次前向打分（与对局时同一条路径）。"""
    encode = encoder_for(net)
    records = []
    for pid, counts, info in moves:
        records.append(record_of_move(pid, counts, info, game.landlord))
    agent = LSTMAgent(net, device=torch.device("cpu"), epsilon=0.0, seed=0)
    agent.records = records
    return agent.score(encode(game, player), agent.memory(),
                       [(c, tuple(i)) for c, i in candidates])


def evaluate(path, states_limit=None, tag=None):
    with open(FIXTURE_PATH, encoding="utf-8") as f:
        fixture = json.load(f)
    entries = fixture["states"][:states_limit] if states_limit else fixture["states"]
    net, static_dim = _load_model(path)
    print(f"权重 {path}：静态块 {static_dim} 维 / 记忆 {net.lstm_hidden} / 参数 "
          f"{sum(p.numel() for p in net.parameters()):,}")

    preds, tg, tr = [], [], []
    agree_g = agree_r = total = 0
    for e in entries:
        game = Game(seed=e["game"])
        for pid, counts, info in e["moves"]:
            game.step((counts, (info[0], info[1], info[2])))
        qs = _q_values(net, static_dim, game, e["player"], e["moves"], e["candidates"])
        preds += qs
        tg += e["q_greedy"]
        tr += e["q_random"]
        if qs:
            best = int(np.argmax(qs))
            agree_g += int(best == int(np.argmax(e["q_greedy"])))
            agree_r += int(best == int(np.argmax(e["q_random"])))
            total += 1

    preds, tg, tr = np.array(preds), np.array(tg), np.array(tr)

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")

    report = {
        "ckpt": path, "static_dim": static_dim, "states": len(entries), "pairs": int(preds.size),
        "q_scale": round(float(np.abs(preds).mean()), 4),
        "mse_vs_greedy": round(float(((preds - tg) ** 2).mean()), 5),
        "mse_vs_random": round(float(((preds - tr) ** 2).mean()), 5),
        "corr_vs_greedy": round(corr(preds, tg), 4),
        "corr_vs_random": round(corr(preds, tr), 4),
        "argmax_agree_greedy": round(agree_g / max(1, total), 4),
        "argmax_agree_random": round(agree_r / max(1, total), 4),
    }
    print(f"  样本 {report['pairs']} 对 | Q 平均幅度 {report['q_scale']}")
    print(f"  vs 贪心真值：MSE {report['mse_vs_greedy']} 相关 {report['corr_vs_greedy']}"
          f" 首选一致率 {report['argmax_agree_greedy']:.1%}")
    print(f"  vs 随机真值：MSE {report['mse_vs_random']} 相关 {report['corr_vs_random']}"
          f" 首选一致率 {report['argmax_agree_random']:.1%}")
    if tag:
        os.makedirs(REPORT_DIR, exist_ok=True)
        out = os.path.join(REPORT_DIR, f"calib_{tag}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False)
        print(f"  报告已存 -> {out}")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="值校准诊断：用 MC 真值给模型的 Q 打分")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="生成夹具")
    b.add_argument("--states", type=int, default=120, help="收集多少个局面")
    b.add_argument("--games", type=int, default=400, help="走多少局来找局面")
    b.add_argument("--candidates", type=int, default=6, help="每个局面取几个候选动作")
    b.add_argument("--rollouts", type=int, default=8, help="随机策略真值平均几次")
    e = sub.add_parser("eval", help="评估某个权重")
    e.add_argument("ckpt", help="权重路径（.pt）")
    e.add_argument("--states", type=int, default=None, help="只用前多少个局面")
    e.add_argument("--tag", default=None, help="存报告用的标签，如 before/after")
    args = ap.parse_args(argv)

    if args.cmd == "build":
        build(args.states, args.games, args.candidates, args.rollouts)
    else:
        if not os.path.exists(FIXTURE_PATH):
            print(f"！没有夹具：先跑 python {os.path.basename(__file__)} build")
            return 1
        evaluate(args.ckpt, args.states, args.tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
