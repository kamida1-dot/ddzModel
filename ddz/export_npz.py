"""把训练出来的 PyTorch 权重转成 numpy 格式（ckpt/qnet.pt → ckpt/qnet.npz）。

为什么单独一个文件：
    lite_net.py 必须保持"零 torch" —— 打包 exe 时 PyInstaller 会顺着 import
    把 torch 整个塞进包里（光 torch 就 4.2 GB）。所以 torch 只允许出现在这里，
    而这个文件不参与打包。

跑法（在 ddz/ 目录下）：
    python export_npz.py                        # ckpt/qnet.pt → ckpt/qnet.npz
    python export_npz.py ckpt/other.pt out.npz  # 指定输入输出

每次训练出新权重后都要重新导一次，人机对战（以及打包的 exe）才能用上新模型。
"""
import os
import sys

import numpy as np
import torch

from model import QNet


def export(pt_path, npz_path):
    """导出四层全连接的权重，键名 w1,b1 ... w4,b4（顺序 = QNet 里的层顺序）。

    隐藏层宽度从权重文件自己推断，所以 hidden 改成别的值（包括测试用的小网络）也能导。
    """
    state = torch.load(pt_path, map_location="cpu")
    hidden = state["net.0.weight"].shape[0]         # 第一层的输出宽度 = hidden
    net = QNet(hidden=hidden)
    net.load_state_dict(state)
    net.eval()

    linears = [m for m in net.net if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 4, f"期望 4 层全连接，实际 {len(linears)} —— 网络结构改过了？"

    arrays = {}
    for i, lin in enumerate(linears, 1):
        arrays[f"w{i}"] = lin.weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"b{i}"] = lin.bias.detach().cpu().numpy().astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
    np.savez(npz_path, **arrays)
    return npz_path


if __name__ == "__main__":
    args = sys.argv[1:]
    pt = args[0] if args else "ckpt/qnet.pt"
    out = args[1] if len(args) > 1 else "ckpt/qnet.npz"
    path = export(pt, out)
    print(f"已导出 {path}（{os.path.getsize(path) / 1024:.0f} KB）")
