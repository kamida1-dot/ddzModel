"""验收测试：numpy 推理后端（与 torch 数值等价 / 与 AIAgent 打分一致 / 打包保持零 torch）。

运行（在 ddz/ 目录下）：python -m pytest tests/test_lite_net.py -q

为什么这个文件最该被认真写：
    exe 能不能小到"发得出去"，全押在"人机对战这条链上没有 torch"这一件事上。
    而 numpy 版必须跟训练出来的 torch 版**逐位一致**，否则发给别人的就是另一个模型。
    所以这里两类测试：① 等价性 ② 防止 torch 被重新引进来。
"""
import pathlib
import re

import numpy as np
import pytest

from encoding import ACTION_DIM, STATE_DIM, encode_state
from env.game import Game
from lite_net import LiteAgent, LiteQNet

ROOT = pathlib.Path(__file__).resolve().parent.parent

# 只认真正的 import 语句（行首的 import/from）——注释和文档字符串里提到 torch 不算，
# 否则这条守卫会把自己文档里的"不许 import torch"当成违规。
TORCH_IMPORT = re.compile(r"^[ \t]*(?:import|from)[ \t]+torch\b", re.MULTILINE)


# ============ 守住"零 torch"这条性质 ============

def test_distributed_tool_stays_torch_free():
    """play.py / lite_net.py 都不许 import torch。

    PyInstaller 会顺着 import 把整个 torch 打进包里 —— 你的 torch 是 CUDA 版、
    目录 4.2 GB，一进来 exe 就从几十 MB 变成 1~2 GB，直接发不出去。
    这条守卫就是为了防止以后有人顺手 `import torch` 把它改回去。
    """
    for name in ("play.py", "lite_net.py"):
        src = (ROOT / name).read_text(encoding="utf-8")
        assert TORCH_IMPORT.search(src) is None, f"{name} 里 import 了 torch，exe 会变成 GB 级"


# ============ 工具 ============

def _pt_and_npz(tmp_path, hidden=32, seed=0):
    """造一个 QNet、存成 .pt、再导出 .npz，返回 (torch 网络, npz 路径)。需要 torch。"""
    torch = pytest.importorskip("torch")
    from export_npz import export
    from model import QNet

    torch.manual_seed(seed)
    net = QNet(hidden=hidden)
    net.eval()
    pt = tmp_path / "qnet.pt"
    torch.save(net.state_dict(), pt)
    return net, export(str(pt), str(tmp_path / "qnet.npz"))


# ============ 与 torch 等价 ============

def test_numpy_forward_matches_torch(tmp_path):
    """核心保证：同一组输入，numpy 前向和 torch 前向的输出必须一致。"""
    torch = pytest.importorskip("torch")
    net, npz = _pt_and_npz(tmp_path)
    lite = LiteQNet(npz)

    x = torch.randn(7, STATE_DIM + ACTION_DIM)
    with torch.no_grad():
        want = net(x).squeeze(-1).numpy()
    got = np.asarray(lite(x.numpy())).squeeze(-1)

    assert got.shape == want.shape
    assert np.allclose(got, want, atol=1e-5)


def test_lite_agent_scores_match_ai_agent(tmp_path):
    """同一个局面、同一批候选动作 → 两个 agent 的打分必须一致（逐项）。"""
    torch = pytest.importorskip("torch")
    from agents.ai_agent import AIAgent

    net, npz = _pt_and_npz(tmp_path, seed=1)
    torch_agent = AIAgent(net, device=torch.device("cpu"), epsilon=0.0, seed=7)
    lite_agent = LiteAgent(LiteQNet(npz), epsilon=0.0, seed=7)

    for seed in (2, 3, 5):
        game = Game(seed=seed)
        seat = game.current_player()
        actions = game.legal()
        s_vec = encode_state(game, seat)

        q_torch = torch_agent.score(s_vec, actions)
        q_lite = lite_agent.score(s_vec, actions)
        assert len(q_torch) == len(q_lite) > 0
        assert np.allclose(q_torch, q_lite, atol=1e-5)


def test_export_round_trip_keys(tmp_path):
    """导出的键名是 LiteQNet 认的合同，缺一个都加载不了。"""
    _, npz = _pt_and_npz(tmp_path)
    assert set(np.load(npz).files) == {
        "w1", "b1", "w2", "b2", "w3", "b3", "w4", "b4",
    }


# ============ LiteAgent 自身行为 ============

def test_lite_agent_choose_takes_argmax(tmp_path):
    """ε=0 时必须选打分最高的那个（跟 AIAgent 的控制流对齐）。"""
    lite_agent = LiteAgent(LiteQNet(_pt_and_npz(tmp_path)[1]), epsilon=0.0, seed=0)
    game = Game(seed=11)
    actions = game.legal()
    chosen = lite_agent.choose(game)

    qs = lite_agent.score(encode_state(game, game.current_player()), actions)
    assert chosen == actions[qs.index(max(qs))]


def test_lite_agent_empty_actions():
    agent = LiteAgent(None, epsilon=0.0)
    assert agent.score([0.0] * STATE_DIM, []) == []


def test_bad_npz_raises_key_error(tmp_path):
    """字段不全要报错，不能静默算出一堆垃圾分数。"""
    path = tmp_path / "bad.npz"
    np.savez(path, w1=np.zeros((4, 5), dtype=np.float32))
    with pytest.raises(KeyError):
        LiteQNet(str(path))
