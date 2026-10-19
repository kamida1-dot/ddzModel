"""v2 网络验收：形状、空序列、mask 不污染记忆。

其中 mask 那两条是本项目 v2 最关键的一致性检查：
    训练时一批样本的序列长度不一、要补齐；推理时序列是原长。
    如果补齐的帧混进记忆，训练看到的记忆就和推理时的不一样 —— 模型会自我欺骗。

运行（在 ddz/ 目录下）：python -m pytest tests/test_lstm_net.py -q
"""
import torch

from encoding import ACTION_DIM
from encoding_v2 import FRAME_DIM, STATIC_DIM
from model_v2 import INPUT_DIM, LSTM_HIDDEN, LSTMQNet


def make_net(hidden=32, lstm_hidden=16):
    torch.manual_seed(0)
    net = LSTMQNet(hidden=hidden, lstm_hidden=lstm_hidden)
    net.eval()
    return net


def test_input_dim():
    assert INPUT_DIM == STATIC_DIM + LSTM_HIDDEN + ACTION_DIM        # 241 + 128 + 90 = 459


def test_forward_shapes():
    net = make_net()
    b = 5
    y = net(torch.randn(b, STATIC_DIM), torch.randn(b, net.lstm_hidden),
            torch.randn(b, ACTION_DIM))
    assert y.shape == (b, 1)
    assert torch.isfinite(y).all()


def test_empty_sequence_gives_zero_memory():
    net = make_net()
    mem = net.encode_seq(torch.zeros(3, 0, FRAME_DIM))
    assert mem.shape == (3, net.lstm_hidden)
    assert torch.all(mem == 0)


def test_mask_ignores_padded_frames():
    """补齐帧是垃圾数据，必须被 mask 挡住：只有第 1 帧有效 == 只喂第 1 帧。"""
    net = make_net()
    torch.manual_seed(1)
    real = torch.randn(2, 1, FRAME_DIM)
    padded = torch.cat([real, torch.randn(2, 2, FRAME_DIM)], dim=1)
    mask = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert torch.allclose(net.encode_seq(padded, mask), net.encode_seq(real), atol=1e-6)


def test_batched_mask_matches_per_sample():
    """变长批量（补齐 + mask）算出来的记忆，必须等于每个样本单独算。"""
    net = make_net()
    torch.manual_seed(2)
    long_seq = torch.randn(1, 3, FRAME_DIM)
    short_seq = torch.randn(1, 1, FRAME_DIM)
    frames = torch.cat([long_seq, torch.cat([short_seq, torch.randn(1, 2, FRAME_DIM)], dim=1)])
    mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    batched = net.encode_seq(frames, mask)
    assert torch.allclose(batched[0], net.encode_seq(long_seq)[0], atol=1e-6)
    assert torch.allclose(batched[1], net.encode_seq(short_seq)[0], atol=1e-6)


def test_backward_flows():
    net = make_net()
    mem = net.encode_seq(torch.randn(4, 6, FRAME_DIM))
    loss = net(torch.randn(4, STATIC_DIM), mem, torch.randn(4, ACTION_DIM)).sum()
    loss.backward()
    assert all(p.grad is not None for p in net.parameters())


def test_score_candidates_matches_forward():
    """共享段只算一次的等价路径，必须和"逐候选整条前向"逐项一致。"""
    net = make_net()
    torch.manual_seed(3)
    static = torch.randn(STATIC_DIM)
    memory = torch.randn(1, net.lstm_hidden)
    actions = torch.randn(7, ACTION_DIM)

    got = net.score_candidates(static, memory, actions)
    want = net(static.unsqueeze(0).expand(7, -1),
               memory.expand(7, -1), actions).squeeze(-1)
    assert got.shape == (7,)
    assert torch.allclose(got, want, atol=1e-5)


def test_score_candidates_single_candidate():
    """N=1 的退化情形也要对 —— 这是"能出就必须出"的常见路径。"""
    net = make_net()
    torch.manual_seed(4)
    static = torch.randn(STATIC_DIM)
    memory = torch.randn(1, net.lstm_hidden)
    actions = torch.randn(1, ACTION_DIM)

    got = net.score_candidates(static, memory, actions)
    want = net(static.unsqueeze(0), memory, actions).squeeze(-1)
    assert got.shape == (1,)
    assert torch.allclose(got, want, atol=1e-5)
