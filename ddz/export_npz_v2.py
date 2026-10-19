"""把 v2 的 LSTMQNet 权重导出成 numpy 格式（ckpt/qnet_v2.pt → ckpt/qnet_v2.npz）。

为什么单独一个文件：
    lite_net_v2.py 必须保持"零 torch"，否则 PyInstaller 会顺着 import 把 4.2 GB 的
    CUDA 版 torch 打进 exe。所以 torch 只允许出现在本文件里，而它不参与打包。

跑法（在 ddz/ 目录下）：
    python export_npz_v2.py                          # ckpt/qnet_v2.pt → ckpt/qnet_v2.npz
    python export_npz_v2.py ckpt/other.pt out.npz    # 指定输入输出

键名合同（lite_net_v2.LiteLSTMNet 认的就是这套）：
    lstm_w_ih [4H, 93] / lstm_w_hh [4H, H] / lstm_b_ih [4H] / lstm_b_hh [4H]
        四块按 PyTorch 的 i, f, g, o 顺序排列，原样存 —— 切分交给 numpy 那侧做
    w1..w4 / b1..b4
        打分头的四层全连接（顺序 = LSTMQNet.head 里的层顺序）

每次训练出新权重后都要重新导一次，人机对战和打包的 exe 才能用上新模型。
"""
import os
import sys

import numpy as np
import torch

from model_v2 import LSTMQNet


def export(pt_path, npz_path):
    """导出 LSTM 四组权重 + 打分头四层；隐藏宽度从权重文件自己推断。"""
    state = torch.load(pt_path, map_location="cpu")
    hidden = state["head.0.weight"].shape[0]                 # 打分头第一层的输出宽度
    lstm_hidden = state["lstm.weight_hh_l0"].shape[1]        # LSTM 记忆维度
    net = LSTMQNet(hidden=hidden, lstm_hidden=lstm_hidden)
    net.load_state_dict(state)
    net.eval()

    arrays = {
        "lstm_w_ih": net.lstm.weight_ih_l0.detach().cpu().numpy(),
        "lstm_w_hh": net.lstm.weight_hh_l0.detach().cpu().numpy(),
        "lstm_b_ih": net.lstm.bias_ih_l0.detach().cpu().numpy(),
        "lstm_b_hh": net.lstm.bias_hh_l0.detach().cpu().numpy(),
    }
    linears = [m for m in net.head if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 4, f"期望打分头 4 层全连接，实际 {len(linears)} —— 网络结构改过了？"
    for i, lin in enumerate(linears, 1):
        arrays[f"w{i}"] = lin.weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"b{i}"] = lin.bias.detach().cpu().numpy().astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
    np.savez(npz_path, **arrays)
    return npz_path


if __name__ == "__main__":
    args = sys.argv[1:]
    pt = args[0] if args else "ckpt/qnet_v2.pt"
    out = args[1] if len(args) > 1 else "ckpt/qnet_v2.npz"
    path = export(pt, out)
    print(f"已导出 {path}（{os.path.getsize(path) / 1024:.0f} KB）")
