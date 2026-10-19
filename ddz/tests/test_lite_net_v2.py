"""验收测试：v2 的 numpy 推理后端（与 torch 数值等价 / 与 LSTMAgent 打分一致 / 打包保持零 torch）。

运行（在 ddz/ 目录下）：python -m pytest tests/test_lite_net_v2.py -q

为什么这个文件必须写在改 play.py 之前：
    发给别人的 exe 里跑的是 numpy 版。只要它和训练出来的 torch 版有任何偏差，
    "我跟他打的那几局"分析的就是另一个模型，诊断结论全废。
    所以先把等价性钉死，再去改 play.py。
"""
import pathlib
import random
import re

import numpy as np
import pytest

from encoding_v2 import FRAME_DIM, STATIC_DIM, encode_static
from env.game import Game
from lite_net_v2 import LiteLSTMNet, LiteLSTMAgent

ROOT = pathlib.Path(__file__).resolve().parent.parent

# 只认真正的 import 语句（行首的 import/from）；注释和文档里提到 torch 不算，
# 否则这条守卫会把"不许 import torch"这句文档本身当成违规。
TORCH_IMPORT = re.compile(r"^[ \t]*(?:import|from)[ \t]+torch\b", re.MULTILINE)


# ============ 守住"零 torch"这条性质 ============

def test_distributed_tool_stays_torch_free():
    """打包链上的文件都不许 import torch（否则 exe 从几十 MB 变 1~2 GB）。"""
    for name in ("play.py", "lite_net_v2.py", "encoding_v2.py", "encoding.py"):
        src = (ROOT / name).read_text(encoding="utf-8")
        assert TORCH_IMPORT.search(src) is None, f"{name} 里 import 了 torch，exe 会变成 GB 级"


# ============ 工具 ============

def _pt_and_npz(tmp_path, hidden=32, lstm_hidden=16, seed=0):
    """造一个 LSTMQNet、存 .pt、再导出 .npz，返回 (torch 网络, npz 路径)。"""
    torch = pytest.importorskip("torch")
    from export_npz_v2 import export
    from model_v2 import LSTMQNet

    torch.manual_seed(seed)
    net = LSTMQNet(hidden=hidden, lstm_hidden=lstm_hidden)
    net.eval()
    pt = tmp_path / "qnet_v2.pt"
    torch.save(net.state_dict(), pt)
    return net, export(str(pt), str(tmp_path / "qnet_v2.npz"))


def _played_history(game, n_moves, seed):
    """先随机打几步，返回 (game, [(pid, counts, info), ...])，喂给两边当同一份历史。"""
    rng = random.Random(seed)
    moves = []
    for _ in range(n_moves):
        if game.is_over():
            break
        pid = game.current_player()
        counts, info = rng.choice(game.legal())
        moves.append((pid, counts, info))
        game.step((counts, info))
    return game, moves


# ============ 与 torch 等价 ============

def test_numpy_lstm_memory_matches_torch(tmp_path):
    """核心保证 1：同一条序列，numpy 算出的记忆向量必须和 torch 一致。

    这条同时锁住了"门顺序 i,f,g,o"——顺序搞反不会报错，只会得到一个像而不一样的模型。
    """
    torch = pytest.importorskip("torch")
    net, npz = _pt_and_npz(tmp_path)
    lite = LiteLSTMNet(npz)

    torch.manual_seed(7)
    frames = torch.randn(11, FRAME_DIM)
    with torch.no_grad():
        want = net.encode_seq(frames.unsqueeze(0))[0].numpy()
    got = lite.encode_seq(frames.numpy())

    assert got.shape == want.shape
    assert np.allclose(got, want, atol=1e-5)


def test_numpy_forward_matches_torch(tmp_path):
    """核心保证 2：同一组 (静态, 记忆, 候选动作)，numpy 和 torch 的 Q 值一致。"""
    torch = pytest.importorskip("torch")
    from encoding import ACTION_DIM
    net, npz = _pt_and_npz(tmp_path)
    lite = LiteLSTMNet(npz)

    torch.manual_seed(8)
    n = 6
    static = torch.randn(n, STATIC_DIM)
    memory = torch.randn(1, net.lstm_hidden)
    actions = torch.randn(n, ACTION_DIM)
    with torch.no_grad():
        want = net(static, memory.expand(n, -1), actions).squeeze(-1).numpy()
    got = lite(static.numpy(), memory[0].numpy(), actions.numpy()).squeeze(-1)

    assert np.allclose(got, want, atol=1e-5)


def test_empty_history_gives_zero_memory(tmp_path):
    """还没出过牌 → 记忆必须全 0（两边一致：不是"忘了"，而是本来就没有）。"""
    lite = LiteLSTMNet(_pt_and_npz(tmp_path)[1])
    assert np.all(lite.encode_seq(np.zeros((0, FRAME_DIM), dtype=np.float32)) == 0.0)


def test_lite_agent_scores_match_torch_agent(tmp_path):
    """核心保证 3：同一局面、同一批候选动作 → 两个 agent 打分逐项一致。"""
    torch = pytest.importorskip("torch")
    from agents.lstm_agent import LSTMAgent

    net, npz = _pt_and_npz(tmp_path, seed=1)
    torch_agent = LSTMAgent(net, device=torch.device("cpu"), epsilon=0.0, seed=7)
    lite_agent = LiteLSTMAgent(LiteLSTMNet(npz), epsilon=0.0, seed=7)

    for seed in (2, 3, 5):
        game, moves = _played_history(Game(seed=seed), 5, seed)
        for pid, counts, info in moves:                     # 同一份历史喂两边
            for agent in (torch_agent, lite_agent):
                agent.observe(pid, counts, info, game.landlord)

        seat = game.current_player()
        actions = game.legal()
        s_vec = encode_static(game, seat)
        q_torch = torch_agent.score(s_vec, torch_agent.memory(), actions)
        q_lite = lite_agent.score(s_vec, lite_agent.memory(), actions)
        assert len(q_torch) == len(q_lite) > 0
        assert np.allclose(q_torch, q_lite, atol=1e-5)
        torch_agent.records.clear()                         # 每局重新攒历史
        lite_agent.records.clear()


def test_lite_agent_choose_matches_torch_agent(tmp_path):
    """ε=0 时两者在同一局面必须选出同一个动作（控制流逐行对齐）。"""
    torch = pytest.importorskip("torch")
    from agents.lstm_agent import LSTMAgent

    net, npz = _pt_and_npz(tmp_path, seed=4)
    torch_agent = LSTMAgent(net, device=torch.device("cpu"), epsilon=0.0, seed=0)
    lite_agent = LiteLSTMAgent(LiteLSTMNet(npz), epsilon=0.0, seed=0)

    for seed in (11, 12, 13):
        game, moves = _played_history(Game(seed=seed), 3, seed)
        for pid, counts, info in moves:
            for agent in (torch_agent, lite_agent):
                agent.observe(pid, counts, info, game.landlord)
        assert torch_agent.choose(game) == lite_agent.choose(game)


def test_export_round_trip_keys(tmp_path):
    """导出的键名是 LiteLSTMNet 认的合同，缺一个都加载不了。"""
    _, npz = _pt_and_npz(tmp_path)
    assert set(np.load(npz).files) == {
        "lstm_w_ih", "lstm_w_hh", "lstm_b_ih", "lstm_b_hh",
        "w1", "b1", "w2", "b2", "w3", "b3", "w4", "b4",
    }


# ============ 自身行为 ============

def test_lite_agent_empty_actions(tmp_path):
    agent = LiteLSTMAgent(LiteLSTMNet(_pt_and_npz(tmp_path)[1]), epsilon=0.0)
    assert agent.score([0.0] * STATIC_DIM, np.zeros(16, dtype=np.float32), []) == []


def test_bad_npz_raises_key_error(tmp_path):
    """字段不全要报错，不能静默算出一堆垃圾分数。"""
    path = tmp_path / "bad.npz"
    np.savez(path, w1=np.zeros((4, 5), dtype=np.float32))
    with pytest.raises(KeyError):
        LiteLSTMNet(str(path))
