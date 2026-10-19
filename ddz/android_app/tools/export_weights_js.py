"""把 ckpt/qnet_v22.npz 变成网页能直接吃的 assets/js/weights_v22.js。

为什么要这一步：
    手机端跑的是 JS 推理（assets/js/lite_net_v2.js），它不认 .pt、也不想在网页里解
    numpy 的 npz（那要额外一个解析器）。最省事的桥是"把每个矩阵按 float32 小端
    原样拼成二进制，再 base64 成字符串塞进一个 JS 文件"，浏览器 atob 一次就能还原
    成 Float32Array。整个权重约 3.4 MB，base64 后约 4.6 MB，对 APK 完全可接受。

键名与 export_npz_v2.py 保持一致（lstm_w_ih / lstm_w_hh / lstm_b_ih / lstm_b_hh +
w1..w4 / b1..b4），这样 JS 侧的解码逻辑不用再记一套新名字。

跑法（在 ddz/android_app/tools/ 目录下，或直接给绝对路径）：
    python export_weights_js.py ../../ckpt/qnet_v22.npz ../assets/js/weights_v22.js
"""
import base64
import json
import os
import sys

import numpy as np

TENSOR_KEYS = ["lstm_w_ih", "lstm_w_hh", "lstm_b_ih", "lstm_b_hh",
               "w1", "b1", "w2", "b2", "w3", "b3", "w4", "b4"]


def _f32_b64(arr):
    """float32 小端 → base64 字符串（浏览器 atob 后即 Float32Array 的字节）。"""
    return base64.b64encode(np.ascontiguousarray(arr.astype("<f4")).tobytes()).decode("ascii")


def build(npz_path, out_path):
    z = np.load(npz_path)
    missing = [k for k in TENSOR_KEYS if k not in z.files]
    if missing:
        raise KeyError(f"npz 缺少字段 {missing} —— 请先跑 export_npz_v2.py 重新导出")

    tensors = {}
    for k in TENSOR_KEYS:
        a = z[k]
        rows = int(a.shape[0]) if a.ndim >= 1 else 1
        cols = int(a.shape[1]) if a.ndim == 2 else 1
        tensors[k] = {"rows": rows, "cols": cols, "b64": _f32_b64(a)}

    lstm_hidden = z["lstm_w_hh"].shape[1]                 # H
    frame_dim = z["lstm_w_ih"].shape[1]                   # 93
    hidden = z["w1"].shape[0]                              # 打分头宽度
    static_dim = z["w1"].shape[1] - lstm_hidden - 90       # 反推静态块宽度：169 / 210 / 241
    head_rows = [int(z[f"w{i}"].shape[0]) for i in (1, 2, 3, 4)]
    params = sum(int(z[k].size) for k in TENSOR_KEYS)

    meta = {
        "static_dim": static_dim,
        "lstm_hidden": int(lstm_hidden),
        "frame_dim": int(frame_dim),
        "hidden": int(hidden),
        "head_rows": head_rows,
        "params": params,
        "source": os.path.basename(npz_path),
    }

    lines = []
    lines.append("/* 本文件由 tools/export_weights_js.py 自动生成，请勿手改。")
    lines.append(" * 来源：%s（静态块 %d 维 / 记忆 %d / 参数 %s）" %
                 (meta["source"], static_dim, lstm_hidden, format(params, ",")))
    lines.append(" * 数值合同：每个张量按 float32 小端 base64 存放，浏览器 atob 还原。 */")
    lines.append("(function (root) {")
    lines.append("  'use strict';")
    lines.append("  root.DDZWeights = {")
    lines.append("    meta: " + json.dumps(meta, ensure_ascii=False) + ",")
    lines.append("    tensors: {")
    items = []
    for k in TENSOR_KEYS:
        t = tensors[k]
        items.append('      "%s": { rows: %d, cols: %d, b64: "%s" }'
                     % (k, t["rows"], t["cols"], t["b64"]))
    lines.append(",\n".join(items))
    lines.append("    }")
    lines.append("  };")
    lines.append("})(typeof window !== 'undefined' ? window : globalThis);")
    text = "\n".join(lines) + "\n"

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    return meta, os.path.getsize(out_path)


if __name__ == "__main__":
    npz = sys.argv[1] if len(sys.argv) > 1 else "../../ckpt/qnet_v22.npz"
    out = sys.argv[2] if len(sys.argv) > 2 else "../assets/js/weights_v22.js"
    m, size = build(npz, out)
    print(f"已导出 {out}（{size / 1024 / 1024:.2f} MB）")
    print(f"  静态块 {m['static_dim']} 维 / 记忆 {m['lstm_hidden']} / 打分头 {m['head_rows']}"
          f" / 参数 {m['params']:,}")
