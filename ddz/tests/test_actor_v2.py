"""v2 多进程采集验收：2 个 worker 跑通一轮、权重广播与"沿用手上权重"两条路径都对。

这个测试比较慢（spawn 要重新导入模块），但它是"跑一晚上"之前必须过的那道关：
子进程静默崩溃/挂死是这类改造最容易翻车的地方。

运行（在 ddz/ 目录下）：python -m pytest tests/test_actor_v2.py -q
"""
import time

import torch

from encoding import ACTION_DIM
from encoding_v2 import STATIC_DIM
from model_v2 import LSTMQNet
from train.actor import ActorPool, AsyncCollector, _state_cpu
from train.config import ConfigV2


def make_cfg():
    cfg = ConfigV2()
    cfg.hidden, cfg.lstm_hidden = 32, 16
    cfg.opponent_pool_size = 2
    cfg.pool_snapshot_every = 4          # 开局几局就会存快照，顺便走到对手池分支
    return cfg


def test_actor_pool_round_trip():
    """2 个 worker、4 局、每任务 2 局 → 收齐样本，结构正确，权重广播路径通。"""
    cfg = make_cfg()
    torch.manual_seed(0)
    net = LSTMQNet(hidden=cfg.hidden, lstm_hidden=cfg.lstm_hidden)
    pool = ActorPool(2, cfg, seed_base=0, episodes_per_job=2)
    try:
        samples = pool.collect(net, 4, 0.05, 0.0, send_weights=True)
        assert len(samples) > 40                      # 4 局 × 一局几十步
        for static, recs, action, g in samples[:5]:
            assert static.shape == (STATIC_DIM,)
            assert action.shape == (ACTION_DIM,)
            assert recs.ndim == 2 and recs.shape[1] == 21
            assert isinstance(g, float)
    finally:
        pool.close()


def test_second_round_without_broadcast_uses_cached_weights():
    """第二轮不带权重（worker 沿用手上那份）也必须正常出样本 —— 这是省通信量的主路径。"""
    cfg = make_cfg()
    torch.manual_seed(0)
    net = LSTMQNet(hidden=cfg.hidden, lstm_hidden=cfg.lstm_hidden)
    pool = ActorPool(2, cfg, seed_base=1000, episodes_per_job=2)
    try:
        first = pool.collect(net, 2, 0.0, 0.0, send_weights=True)
        second = pool.collect(net, 4, 0.0, 0.0, send_weights=False)
        assert first and len(second) > 40
    finally:
        pool.close()


def test_async_collector_keeps_pipeline_fed():
    """异步采集：后台线程持续喂满任务，主线程随时 drain 到样本；局数只算真正回传的。"""
    cfg = make_cfg()
    torch.manual_seed(0)
    net = LSTMQNet(hidden=cfg.hidden, lstm_hidden=cfg.lstm_hidden)
    collector = AsyncCollector(2, cfg, seed_base=0, episodes_per_job=2, in_flight_jobs=4)
    collector.start()
    collector.set_weights(_state_cpu(net))          # 权重不先放进去，线程不会下发任何任务
    collector.set_run_params(0.0, 0.0)
    try:
        deadline = time.time() + 90
        samples = []
        episodes = 0
        while episodes < 6 and time.time() < deadline:
            samples.extend(collector.drain())
            st = collector.stats()
            episodes = st["episodes"]
            assert st["errors"] == []
            assert st["alive_workers"] == 2
            time.sleep(0.1)
        assert episodes >= 6, "异步管道没喂上样本"
        assert len(samples) > 60
        for static, recs, action, g in samples[:4]:
            assert static.shape == (STATIC_DIM,)
            assert action.shape == (ACTION_DIM,)
            assert recs.ndim == 2 and recs.shape[1] == 21
            assert isinstance(g, float)
    finally:
        collector.stop()


def test_async_without_weights_idles():
    """还没广播权重时不许下发任务（否则 worker 拿着随机权重跑出一堆废样本）。"""
    cfg = make_cfg()
    collector = AsyncCollector(2, cfg, seed_base=0, episodes_per_job=1, in_flight_jobs=2)
    collector.start()
    try:
        time.sleep(3)
        st = collector.stats()
        assert st["episodes"] == 0
        assert st["errors"] == []
    finally:
        collector.stop()
