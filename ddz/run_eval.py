"""评估入口：跑胜率评估，生成手机可看的 HTML 报告。

跑法（在 ddz/ 目录下）：
    python run_eval.py                 # 默认 200 局
    python run_eval.py 600             # 600 局，胜率更稳（局的越多越可信）
    python run_eval.py 300 --serve     # 跑完直接起服务器，打印手机访问地址

为什么评估跑在 CPU 上：
    每步只算一个局面的几十个候选，批量太小；这时候调用 GPU 的传输开销
    反而比计算本身还大，用 CPU 更快。
"""
import functools
import os
import socket
import sys
import time

import torch

from evaluation.evaluate import full_evaluation
from evaluation.report import write_report
from model import QNet
from train.config import Config

CKPT = "ckpt/qnet.pt"
OUT = "report/index.html"
PORT = 8126
DEFAULT_GAMES = 200


def lan_ip():
    """取本机在局域网里的 IP。

    做法：朝外网地址发一个 UDP "连一下"（不会真的发包），
    内核查路由表就能告诉我们本机用的是哪张网卡的地址。
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def load_net(device):
    net = QNet(hidden=Config().hidden)
    if os.path.exists(CKPT):
        net.load_state_dict(torch.load(CKPT, map_location=device))
        print(f"已加载权重: {CKPT}")
    else:
        print(f"没找到 {CKPT}，用未训练的网络评估（结果应接近随机基准）")
    net.to(device)
    net.eval()                      # 推理模式（我们没有 dropout，但这是好习惯）
    return net


def serve(port=PORT):
    """起一个静态服务器，让手机能通过局域网访问 report/ 目录。

    端口被别的软件独占（本机 8000 就被酷狗长期占着）时自动换一个空闲端口 ——
    实际端口以打印出来的为准。
    """
    import http.server
    import socketserver

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory="report")
    try:
        httpd = socketserver.TCPServer(("0.0.0.0", port), handler)
    except OSError:
        httpd = socketserver.TCPServer(("0.0.0.0", 0), handler)
    with httpd:
        real = httpd.server_address[1]
        print()
        print("=" * 50)
        print(f"  本机浏览器打开   http://127.0.0.1:{real}")
        print(f"  手机浏览器打开   http://{lan_ip()}:{real}")
        print("  （手机需和电脑连同一个 WiFi）")
        print("  按 Ctrl+C 停止服务")
        print("=" * 50)
        httpd.serve_forever()


def main(games, do_serve):
    device = torch.device("cpu")
    net = load_net(device)

    print(f"开始评估：模型 {games} 局 + 基准 {games} 局 ...")
    t0 = time.time()
    data = full_evaluation(net, device, games=games, seed=0)
    print(f"耗时 {time.time() - t0:.1f}s\n")

    path = write_report(data, OUT)
    m, b = data["model"], data["baseline"]
    print(f"总胜率   模型 {m['win_rate'] * 100:5.1f}%   基准 {b['win_rate'] * 100:5.1f}%")
    print(f"当地主   模型 {m['as_landlord']['win_rate'] * 100:5.1f}%   "
          f"基准 {b['as_landlord']['win_rate'] * 100:5.1f}%")
    print(f"当农民   模型 {m['as_peasant']['win_rate'] * 100:5.1f}%   "
          f"基准 {b['as_peasant']['win_rate'] * 100:5.1f}%")
    print(f"\n报告已生成: {path}")

    if do_serve:
        serve()
    else:
        print("\n想看手机版，执行：")
        print(f"  python -m http.server {PORT} --directory report")
        print(f"  然后手机打开   http://{lan_ip()}:{PORT}")


if __name__ == "__main__":
    raw = sys.argv[1:]
    nums = [a for a in raw if a.isdigit()]
    main(int(nums[0]) if nums else DEFAULT_GAMES, "--serve" in raw)
