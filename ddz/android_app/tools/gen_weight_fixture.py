"""生成"JS 推理 vs torch 推理"的数值夹具 —— 手机端模型自欺的最后一道闸。

为什么必须做：
    assets/js/lite_net_v2.js 与 encoding_v2.js 是 Python 的逐字移植，但"逐字"是
    人写的，门顺序（i,f,g,o）、归一化常数、块偏移任何一处抄错都不会报错，
    只会算出一个"手感相似"的模型。这里用同一批输入分别过 torch 和 JS，
    逐位比数值，把这些静默错误钉死。

夹具装两块，分别隔离两类错误：
    seq  取真实牌局的公共动作帧序列（长度 0~几十），比 LSTM 记忆向量 → 只测前向
    enc  取真实对局局面，比静态块(241)与帧(93) → 只测编码
    （seq 样本里同时给出静态/动作/记忆 → torch 打分，顺带把打分头也测掉）

跑法（在 ddz/ 目录下）：
    python android_app/tools/gen_weight_fixture.py ckpt/qnet_v22.pt
再在 android_app/tools/ 下：
    node crosscheck_weights.js
"""
import json
import os
import sys

import numpy as np
import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from agents.random_agent import RandomAgent                     # noqa: E402
from encoding_v2 import (STATIC_DIM, encode_static, frame_from_record,  # noqa: E402
                         frames_from_records_np, record_of_move)
from env.game import Game                                       # noqa: E402
from model_v2 import LSTMQNet                                   # noqa: E402

OUT = os.path.join(_ROOT, "report", "jscheck_fixture.json")
N_ENC = 24
N_SEQ = 12


def _r(x, nd=7):
    """JSON 减重：float32 的十进制表示留 7 位足够无损还原。"""
    return [round(float(v), nd) for v in np.asarray(x).reshape(-1)]


def _load(ckpt):
    state = torch.load(ckpt, map_location="cpu")
    hidden = state["head.0.weight"].shape[0]
    lstm_hidden = state["lstm.weight_hh_l0"].shape[1]
    static_dim = state["head.0.weight"].shape[1] - lstm_hidden - 90
    net = LSTMQNet(hidden=hidden, lstm_hidden=lstm_hidden, static_dim=static_dim)
    net.load_state_dict(state)
    net.eval()
    return net, static_dim, lstm_hidden


def _run_game(seed, steps):
    """走一局，返回 (开局快照, 走到第 steps 手的动作流水)。

    开局快照（hands/landlord/bottom）必须是"叫完地主、还没出牌"那一刻 ——
    JS 侧靠它注入同一副牌，再重放流水才能对上。
    """
    game = Game(seed=seed)
    snap = {"hands": [list(h) for h in game.hands],
            "landlord": game.landlord,
            "bottom": list(game.bottom)}
    moves = []
    for _ in range(steps):
        if game.is_over():
            break
        p = game.current_player()
        action = RandomAgent(seed=seed * 31 + len(moves)).choose(game)
        counts, info = action
        moves.append([int(p), [int(c) for c in counts],
                      [int(info[0]), int(info[1]), int(info[2])]])
        game.step(action)
    return snap, moves, game


def main(ckpt):
    net, static_dim, lstm_hidden = _load(ckpt)
    if static_dim != STATIC_DIM:
        raise SystemExit(f"该权重静态块 {static_dim} 维，不是当前的 {STATIC_DIM} 维；"
                         "JS 侧只带了与当前权重匹配的编码器")
    rng = np.random.default_rng(20261016)

    enc_entries, seq_entries = [], []
    for i in range(N_ENC):
        seed = 7000 + i
        # 每局随机停在一个不同的深度，覆盖开局(0 手)到中后盘
        steps = int(rng.integers(0, 26))
        snap, moves, game = _run_game(seed, steps)
        if game.is_over():
            continue
        player = game.current_player()
        static = encode_static(game, player)
        records = np.asarray([record_of_move(pid, counts, info, game.landlord)
                              for pid, counts, info in moves], dtype=np.float32)
        frames = frames_from_records_np(records) if moves else np.zeros((0, 93), np.float32)

        enc_entries.append({
            "hands": snap["hands"], "landlord": snap["landlord"], "bottom": snap["bottom"],
            "moves": moves, "player": int(player),
            "static": _r(static),
            "frames": [_r(f) for f in frames],
        })

        # 这份真实帧序列顺带做成一个 seq 样本
        if len(seq_entries) < N_SEQ:
            with torch.no_grad():
                fr = torch.as_tensor(np.asarray(frames, dtype=np.float32)).reshape(1, -1, 93)
                mem = net.encode_seq(fr).numpy()[0]                     # [H]
                acts = rng.standard_normal((4, 90)).astype(np.float32)
                n = acts.shape[0]
                # 打分头要求 batch 一致：把同一局面/记忆复制 n 份，配上 n 个候选动作
                st = torch.as_tensor(np.tile(np.asarray(static, np.float32), (n, 1)))
                mt = torch.as_tensor(np.tile(mem, (n, 1)))
                q = net.forward(st, mt, torch.as_tensor(acts)).numpy()[:, 0]
            seq_entries.append({
                "frames": [_r(f) for f in frames],
                "memory": _r(mem), "static": _r(static),
                "actions": [_r(a) for a in acts], "q": _r(q),
            })

    # 反时序对照：也造一个 L=0（还没出过牌）的样本，确认记忆走"全 0"分支
    static0 = rng.standard_normal(static_dim).astype(np.float32)
    acts0 = rng.standard_normal((4, 90)).astype(np.float32)
    mem0 = np.zeros(lstm_hidden, np.float32)
    with torch.no_grad():
        n0 = acts0.shape[0]
        q0 = net.forward(torch.as_tensor(np.tile(static0, (n0, 1))),
                         torch.as_tensor(np.tile(mem0, (n0, 1))),
                         torch.as_tensor(acts0)).numpy()[:, 0]
    seq_entries.append({
        "frames": [], "memory": _r(mem0), "static": _r(static0),
        "actions": [_r(a) for a in acts0], "q": _r(q0),
    })

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"static_dim": static_dim, "lstm_hidden": lstm_hidden,
                   "enc": enc_entries, "seq": seq_entries}, f, ensure_ascii=False)
    print(f"夹具已写入 {OUT}")
    print(f"  enc {len(enc_entries)} 个局面 / seq {len(seq_entries)} 条序列"
          f"（含 1 条 L=0 对照）")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ckpt/qnet_v22.pt")
