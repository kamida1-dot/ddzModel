"""验收测试：样本缓冲区。

运行（在 ddz/ 目录下）：python -m pytest tests/test_buffer.py -q
"""
import random

from encoding import ACTION_DIM, STATE_DIM
from train.buffer import Buffer


def make_samples(gs):
    """造一批样本，用 G 的值当身份标识，方便检查"谁被丢了"。"""
    return [
        ([0.1] * STATE_DIM, [0.2] * ACTION_DIM, float(g)) for g in gs
    ]


def test_add_and_len():
    buf = Buffer(capacity=10)
    assert len(buf) == 0
    buf.add(make_samples([1, 2, 3]))
    assert len(buf) == 3


def test_capacity_keeps_newest():
    buf = Buffer(capacity=3)
    buf.add(make_samples([0, 1, 2, 3, 4]))          # 塞 5 条，容量 3
    assert len(buf) == 3
    _, _, targets = buf.sample(3)
    assert sorted(targets.tolist()) == [2.0, 3.0, 4.0]   # 最旧的 0、1 被丢


def test_sample_shapes_and_dtype():
    buf = Buffer(capacity=10, seed=0)
    buf.add(make_samples(range(8)))
    states, actions, targets = buf.sample(4)
    assert states.shape == (4, STATE_DIM)
    assert actions.shape == (4, ACTION_DIM)
    assert targets.shape == (4,)
    assert states.dtype == actions.dtype == targets.dtype


def test_sample_never_exceeds_content():
    buf = Buffer(capacity=10)
    buf.add(make_samples([1, 2]))
    states, actions, _ = buf.sample(99)             # 要的比有的多
    assert states.shape[0] == 2                     # 只能给 2 条


def test_clear():
    buf = Buffer(capacity=10)
    buf.add(make_samples([1, 2, 3]))
    buf.clear()
    assert len(buf) == 0
