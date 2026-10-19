"""验收测试：实时数据快照 + 本机面板服务 + 训练参数解析。

运行（在 ddz/ 目录下）：python -m pytest tests/test_live.py -q
"""
import json
import os
import urllib.request

import pytest

import live
from live import DASHBOARD_HTML, start_server
from run_train import parse_args
from train.stats import LiveStats


# ============ 数据快照 ============

def test_live_stats_writes_snapshot(tmp_path):
    path = tmp_path / "live.json"
    stats = LiveStats(str(path), total_episodes=100, config={"lr": 1e-4})
    stats.update_latest(episode=20, epsilon=0.04, loss=0.4, buffer=1234)

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["total_episodes"] == 100
    assert data["status"] == "running"
    assert data["latest"]["episode"] == 20
    assert data["latest"]["buffer"] == 1234
    assert data["points"] == []                      # 还没到评估点
    assert data["config"]["lr"] == 1e-4


def test_live_stats_appends_points_and_finishes(tmp_path):
    path = tmp_path / "live.json"
    stats = LiveStats(str(path))
    stats.add_point(episode=100, total=0.6)
    stats.add_point(episode=200, total=0.7)
    stats.finish()

    data = json.loads(path.read_text(encoding="utf-8"))
    assert [p["episode"] for p in data["points"]] == [100, 200]     # 顺序保留
    assert data["points"][1]["total"] == 0.7
    assert data["status"] == "done"


def test_flush_leaves_no_temp_residue(tmp_path):
    """原子写不能留下半成品：写完目录里只应有目标文件本身。"""
    path = tmp_path / "live.json"
    stats = LiveStats(str(path))
    stats.update_latest(episode=1)

    leftovers = [p.name for p in tmp_path.iterdir() if p.name != "live.json"]
    assert leftovers == []


def test_flush_retries_transient_replace_failure(tmp_path, monkeypatch):
    """瞬时占用（Windows 上常见）不能让 flush 抛异常：重试一次就该成功。"""
    import train.stats as stats_mod

    path = tmp_path / "live.json"
    stats = LiveStats(str(path))                      # 首次落盘正常
    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError(5, "拒绝访问（模拟被瞬时占用）")
        return real_replace(src, dst)

    monkeypatch.setattr(stats_mod.os, "replace", flaky_replace)
    stats.update_latest(episode=3)

    assert stats.dropped == 0                         # 重试成功，没丢数据
    assert calls["n"] >= 2
    assert json.loads(path.read_text(encoding="utf-8"))["latest"]["episode"] == 3


def test_flush_swallows_persistent_failure(tmp_path, monkeypatch, capsys):
    """一直失败也**不能把训练打断**：吞掉、计数、不留临时文件。"""
    import train.stats as stats_mod

    path = tmp_path / "live.json"
    stats = LiveStats(str(path))                      # 首次落盘正常

    def always_fail(src, dst):
        raise PermissionError(5, "拒绝访问（模拟一直占用）")

    monkeypatch.setattr(stats_mod.os, "replace", always_fail)
    stats.FLUSH_RETRIES = 2                           # 测试里少重试几次，快一点
    stats.update_latest(episode=9)                    # 不该抛

    assert stats.dropped >= 1
    assert "已跳过，训练继续" in capsys.readouterr().out
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []   # 临时文件都被清掉


def test_flush_still_raises_on_real_bug(tmp_path, monkeypatch):
    """不可序列化的字段是真 bug，不能被"面板无所谓"的借口吞掉。"""
    import train.stats as stats_mod

    stats = LiveStats(str(tmp_path / "live.json"))

    def boom(obj, f, **kw):
        raise TypeError("not JSON serializable")

    monkeypatch.setattr(stats_mod.json, "dump", boom)
    with pytest.raises(TypeError):
        stats.flush()


# ============ 面板页面 ============

def test_dashboard_is_self_contained():
    """零外部依赖：不能拉 CDN、不能引远程字体，靠自带脚本轮询。"""
    assert "http://" not in DASHBOARD_HTML
    assert "https://" not in DASHBOARD_HTML
    assert "<script" in DASHBOARD_HTML
    assert 'id="chart"' in DASHBOARD_HTML
    assert 'name="viewport"' in DASHBOARD_HTML


# ============ HTTP 服务 ============

def _get(url):
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.read().decode("utf-8")


def test_server_serves_dashboard_and_data(tmp_path):
    path = tmp_path / "live.json"
    LiveStats(str(path)).update_latest(episode=7)
    httpd, url = start_server(str(path), port=0, host="127.0.0.1")
    try:
        status, html = _get(url)
        assert status == 200
        assert "训练实时面板" in html
        assert "__POLL_MS__" not in html                 # 轮询间隔必须被替换掉

        status, body = _get(url + "live.json")
        assert status == 200
        assert json.loads(body)["latest"]["episode"] == 7
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_server_missing_file_gives_empty_shell(tmp_path):
    """训练还没写第一份快照时，页面应拿到合法 JSON，而不是 404/报错。"""
    httpd, url = start_server(str(tmp_path / "not_yet.json"), port=0, host="127.0.0.1")
    try:
        status, body = _get(url + "live.json")
        assert status == 200
        assert json.loads(body)["status"] == "waiting"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_server_falls_back_when_bind_denied(tmp_path, monkeypatch):
    """端口绑不上时不能崩：换一个空闲端口继续跑。

    直接拿本机真实端口做实验会依赖操作系统行为（Windows 上别人占着的端口反而可能绑成功），
    所以这里把 _Server 第一次调用强制造错，只验证「退到 port=0 并报出真实端口」这条约定。
    """
    real_server = live._Server
    addresses = []

    def flaky_server(address, handler):
        addresses.append(address)
        if len(addresses) == 1:
            raise PermissionError(10013, "以一种访问权限不允许的方式做了一个访问套接字的尝试")
        return real_server(address, handler)

    monkeypatch.setattr(live, "_Server", flaky_server)
    httpd, url = live.start_server(str(tmp_path / "live.json"), port=8000, host="127.0.0.1")
    try:
        assert addresses[1][1] == 0                       # 第二次交给系统挑空闲端口
        assert str(httpd.server_address[1]) in url        # 报出的必须是真实端口，不是 8000
        assert _get(url)[0] == 200
    finally:
        httpd.shutdown()
        httpd.server_close()


# ============ 参数解析 ============

def test_parse_args_flags_and_positional():
    opts, pos = parse_args(["3000", "--live", "--eval-every", "300", "--port=8001"])
    assert pos == ["3000"]
    assert opts["live"] == "true"                        # 纯开关
    assert opts["eval-every"] == "300"
    assert opts["port"] == "8001"


def test_parse_args_without_flags():
    opts, pos = parse_args(["200"])
    assert pos == ["200"]
    assert opts == {}


def test_parse_deadline_rolls_over_midnight():
    """--until 必须理解"跨午夜"：晚上起跑、目标时刻在明天早上。"""
    from datetime import datetime

    from run_train_v2 import _parse_deadline

    evening = datetime(2026, 10, 16, 19, 30)
    assert _parse_deadline("10:00", evening) == datetime(2026, 10, 17, 10, 0)   # 顺延到明天
    assert _parse_deadline("23:00", evening) == datetime(2026, 10, 16, 23, 0)   # 今晚还没到
    assert _parse_deadline("19:30", evening) == datetime(2026, 10, 17, 19, 30)  # 正好等于此刻也算过了
