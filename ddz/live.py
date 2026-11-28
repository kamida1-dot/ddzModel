"""本机实时面板 —— 训练时打开浏览器就能看曲线，不用等训练结束。

结构：DASHBOARD_HTML 单文件页面 + _Handler 三个路由（"/" 页面、"/live.json" 自博弈评估数据、"/douzero.json" vs DouZero 双剧本数据）+ start_server 后台线程（与训练同进程，Ctrl+C 一起停）；JS 每 2 秒 fetch 两个数据源重画。

douzero 数据源：live.json 同目录的 douzero_data.js（内容形如 "var DZ_DATA = {...};"，由 run_train_v2 定期重写）；服务端剥壳校验后转 JSON 下发，文件不存在或损坏时返回空壳，页面显示占位文案。
"""
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

DEFAULT_PORT = 8126
POLL_MS = 2000

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>斗地主 AI · 训练实时面板</title>
<style>
:root {
  --bg: #F4F5F7;
  --bg2: #FFFFFF;
  --ink: #16181D;
  --muted: #5B6068;
  --rule: rgba(22, 24, 29, 0.10);
  --track: rgba(22, 24, 29, 0.08);
  --accent: #0FDC78;
  --accent-deep: #04713A;
  --s-total: #04713A;
  --s-landlord: #2563EB;
  --s-peasant: #B45309;
  --pos: #04713A;
  --neg: #B45309;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0E1013;
    --bg2: #191C21;
    --ink: #E9EAEC;
    --muted: #9BA1AA;
    --rule: rgba(233, 234, 236, 0.12);
    --track: rgba(233, 234, 236, 0.12);
    --accent: #32F08C;
    --accent-deep: #7DF5B8;
    --s-total: #32F08C;
    --s-landlord: #8AB4FF;
    --s-peasant: #FCD34D;
    --pos: #7DF5B8;
    --neg: #FCD34D;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 15px/1.6 -apple-system, BlinkMacSystemFont, "PingFang SC", "Segoe UI", Roboto, sans-serif;
  -webkit-text-size-adjust: 100%;
}
.wrap { max-width: 880px; margin: 0 auto; padding: 20px 16px 44px; }
header { padding: 2px 0 16px; }
h1 { font-size: 22px; margin: 0 0 8px; letter-spacing: -0.01em; }
.meta { margin: 0; font-size: 13px; color: var(--muted); font-variant-numeric: tabular-nums; }
.meta b { color: var(--ink); font-weight: 600; }
.pill {
  display: inline-block; padding: 2px 9px; border-radius: 999px;
  font-size: 12px; background: var(--track); color: var(--muted);
}
.pill-run { background: var(--accent); color: #05301A; font-weight: 600; }
.cards { display: grid; gap: 12px; grid-template-columns: repeat(3, 1fr); }
.card {
  background: var(--bg2); border: 1px solid var(--rule);
  border-radius: 14px; padding: 16px;
}
.k { font-size: 12px; color: var(--muted); }
.v {
  font-size: 32px; font-weight: 700; line-height: 1.15;
  letter-spacing: -0.02em; margin: 6px 0 4px;
  font-variant-numeric: tabular-nums;
}
.s { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
.delta-pos { color: var(--pos); font-weight: 600; }
.delta-neg { color: var(--neg); font-weight: 600; }
.chart-card { margin-top: 12px; }
.chart-head {
  display: flex; justify-content: space-between; align-items: baseline;
  font-size: 14px; font-weight: 600; margin-bottom: 10px;
}
.hint { font-size: 12px; color: var(--muted); font-weight: 400; }
#chart svg { width: 100%; height: auto; display: block; }
.grid { stroke: var(--rule); stroke-width: 1; }
.axis { fill: var(--muted); font-size: 11px; }
.base-line { stroke: var(--muted); stroke-width: 1.5; stroke-dasharray: 6 5; opacity: 0.75; }
.line-total { fill: none; stroke: var(--s-total); stroke-width: 3; stroke-linejoin: round; stroke-linecap: round; }
.line-landlord { fill: none; stroke: var(--s-landlord); stroke-width: 1.6; }
.line-peasant { fill: none; stroke: var(--s-peasant); stroke-width: 1.6; }
circle.line-total { fill: var(--s-total); stroke: none; }
circle.line-landlord { fill: var(--s-landlord); stroke: none; }
circle.line-peasant { fill: var(--s-peasant); stroke: none; }
.empty { color: var(--muted); font-size: 13px; margin: 6px 0; }
.legend { display: flex; flex-wrap: wrap; gap: 16px; margin-top: 12px; font-size: 12px; color: var(--muted); }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.sw { width: 16px; height: 3px; border-radius: 2px; display: inline-block; }
.sw-total { background: var(--s-total); }
.sw-landlord { background: var(--s-landlord); }
.sw-peasant { background: var(--s-peasant); }
.sw-base { background: var(--muted); }
.sw-dzA { background: var(--s-landlord); }
.sw-dzB { background: var(--s-peasant); }
.line-dzA { fill: none; stroke: var(--s-landlord); stroke-width: 3; stroke-linejoin: round; stroke-linecap: round; }
.line-dzB { fill: none; stroke: var(--s-peasant); stroke-width: 3; stroke-linejoin: round; stroke-linecap: round; }
circle.line-dzA { fill: var(--s-landlord); stroke: none; }
circle.line-dzB { fill: var(--s-peasant); stroke: none; }
.dz-final { stroke: var(--muted); stroke-width: 1.2; stroke-dasharray: 3 4; opacity: 0.85; }
.table-wrap { overflow-x: auto; margin-top: 6px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 7px 8px; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--muted); font-weight: 500; border-bottom: 1px solid var(--rule); }
tbody tr { border-bottom: 1px solid var(--rule); }
tbody tr:last-child { border-bottom: none; }
footer {
  margin-top: 24px; padding-top: 12px;
  border-top: 1px solid var(--rule);
  font-size: 12px; color: var(--muted);
}
footer code { font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; color: var(--ink); }
@media (max-width: 640px) {
  .cards { grid-template-columns: 1fr; }
  .v { font-size: 28px; }
}
</style>
</head>
<body>
<div class="wrap">

  <header>
    <h1>斗地主 AI · 训练实时面板</h1>
    <p class="meta">
      <span id="status" class="pill">连接中…</span>
      &nbsp; 第 <b id="ep">—</b> / <span id="total">—</span> 局
      &nbsp;·&nbsp; ε <span id="eps">—</span>
      &nbsp;·&nbsp; loss <span id="loss">—</span>
      &nbsp;·&nbsp; 缓冲 <span id="buf">—</span>
    </p>
  </header>

  <div class="cards">
    <div class="card">
      <div class="k">最新评估 · 总胜率</div>
      <div class="v" id="wr">—</div>
      <div class="s" id="wrsub">还没有评估点</div>
    </div>
    <div class="card">
      <div class="k">最新评估 · 当地主</div>
      <div class="v" id="ll">—</div>
      <div class="s" id="llsub">—</div>
    </div>
    <div class="card">
      <div class="k">最新评估 · 当农民</div>
      <div class="v" id="ps">—</div>
      <div class="s" id="pssub">—</div>
    </div>
  </div>

  <div class="card chart-card">
    <div class="chart-head">
      <span>胜率曲线</span>
      <span class="hint">横轴 = 训练局数 · 每 <span id="every">—</span> 局一个评估点</span>
    </div>
    <div id="chart"></div>
    <div class="legend">
      <span><i class="sw sw-total"></i>总胜率</span>
      <span><i class="sw sw-landlord"></i>模型当地主</span>
      <span><i class="sw sw-peasant"></i>模型当农民</span>
      <span><i class="sw sw-base"></i>随机基准（虚线）</span>
    </div>
  </div>

  <div class="card chart-card">
    <div class="chart-head">
      <span>vs DouZero · 双剧本胜率</span>
      <span class="hint">横轴 = 训练局数 · 更新于 <span id="dz-upd">—</span></span>
    </div>
    <div id="chart-dz"></div>
    <div class="legend">
      <span><i class="sw sw-dzA"></i>剧本 A：模型地主</span>
      <span><i class="sw sw-dzB"></i>剧本 B：模型双农民</span>
      <span><i class="sw sw-base"></i>全 DouZero 基线（虚线）</span>
    </div>
  </div>

  <div class="card chart-card">
    <div class="chart-head">
      <span>评估点明细</span>
      <span class="hint">最新在上 · 差值 = 模型 − 随机基准（同一批牌局）</span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>局数</th><th>总胜率</th><th>当地主</th><th>当农民</th><th>相对基准</th></tr>
        </thead>
        <tbody id="tbody"></tbody>
      </table>
    </div>
  </div>

  <footer>
    每 2 秒自动刷新一次 · 数据文件 <code>report/live.json</code> · 最后更新 <span id="upd">—</span>
    <span id="conn"></span>
  </footer>

</div>

<script>
var $ = function (id) { return document.getElementById(id); };

function pct(v) { return (v == null) ? "—" : (v * 100).toFixed(1) + "%"; }
function pp(v) { return (v >= 0 ? "+" : "") + (v * 100).toFixed(1) + "pp"; }
function deltaClass(d) { return d >= 0 ? "delta-pos" : "delta-neg"; }

/* 卡片下方那行小字：随机基准 + 相对基准的差值（差值才是"有没有学到东西"的读数） */
function subText(last, key, baseKey) {
  if (last[baseKey] == null) { return "还没有评估点"; }
  return "随机基准 " + pct(last[baseKey]) + " · " + pp(last[key] - last[baseKey]);
}

function subClass(last, key, baseKey) {
  return "s " + ((last[baseKey] == null) ? "" : deltaClass(last[key] - last[baseKey]));
}

function drawChart(points, totalEpisodes) {
  var el = $("chart");
  if (!points || points.length === 0) {
    el.innerHTML = '<p class="empty">还没有评估点 —— 训练走到第一个评估点后，这里就会长出曲线。</p>';
    return;
  }
  var W = 860, H = 280, PL = 46, PR = 16, PT = 14, PB = 26;
  var xs = points.map(function (p) { return p.episode; });
  var xmax = Math.max(totalEpisodes || 0, xs[xs.length - 1], 1);
  var px = function (e) { return PL + (e / xmax) * (W - PL - PR); };
  var py = function (v) { return PT + (1 - v) * (H - PT - PB); };
  var out = "";

  [0, 0.25, 0.5, 0.75, 1].forEach(function (v) {
    var y = py(v);
    out += '<line class="grid" x1="' + PL + '" y1="' + y + '" x2="' + (W - PR) + '" y2="' + y + '"/>';
    out += '<text class="axis" x="' + (PL - 8) + '" y="' + (y + 4) + '" text-anchor="end">' + Math.round(v * 100) + '%</text>';
  });

  var bt = points[points.length - 1].base_total;
  if (bt != null) {
    var by = py(bt);
    out += '<line class="base-line" x1="' + PL + '" y1="' + by + '" x2="' + (W - PR) + '" y2="' + by + '"/>';
    out += '<text class="axis" x="' + (W - PR) + '" y="' + (by - 7) + '" text-anchor="end">基准 ' + pct(bt) + '</text>';
  }

  /* 三条模型曲线：类名与图例一一对应，别让颜色对错角色 */
  [["total", "line-total"], ["landlord", "line-landlord"], ["peasant", "line-peasant"]].forEach(function (pair) {
    var key = pair[0], cls = pair[1];
    var pts = points.filter(function (p) { return p[key] != null; })
                   .map(function (p) { return px(p.episode) + "," + py(p[key]); });
    if (pts.length > 1) {
      out += '<polyline class="' + cls + '" points="' + pts.join(" ") + '"/>';
    }
    points.forEach(function (p) {
      if (p[key] != null) {
        out += '<circle class="' + cls + '" cx="' + px(p.episode) + '" cy="' + py(p[key]) + '" r="2.6"/>';
      }
    });
  });

  out += '<text class="axis" x="' + PL + '" y="' + (H - 8) + '" text-anchor="start">0</text>';
  out += '<text class="axis" x="' + (W - PR) + '" y="' + (H - 8) + '" text-anchor="end">' + xmax + ' 局</text>';

  el.innerHTML = '<svg viewBox="0 0 ' + W + " " + H + '" role="img">' + out + '</svg>';
}

function renderTable(points) {
  var body = $("tbody");
  if (!points || points.length === 0) {
    body.innerHTML = '<tr><td colspan="5" class="empty">暂无数据</td></tr>';
    return;
  }
  body.innerHTML = points.slice().reverse().map(function (p) {
    var d = (p.total != null && p.base_total != null) ? p.total - p.base_total : null;
    var dcls = (d == null) ? "" : deltaClass(d);
    var dtxt = (d == null) ? "—" : pp(d);
    return "<tr><td>" + p.episode + "</td><td>" + pct(p.total) + "</td><td>" + pct(p.landlord) +
           "</td><td>" + pct(p.peasant) + '</td><td class="' + dcls + '">' + dtxt + "</td></tr>";
  }).join("");
}

/* vs DouZero 双剧本曲线：A = 模型地主（蓝）、B = 模型双农民（黄），
   横虚线 = 全 DouZero 基线，竖虚线 = 训练结束后的 final 复测点 */
function drawDz(d) {
  var el = $("chart-dz");
  var pts = (d && d.points) || [];
  if (!pts.length) {
    el.innerHTML = '<p class="empty">还没有 vs DouZero 评估点 —— 启用 douzero-prob 且训练到达第一个评估点后，这里会长出曲线。</p>';
    $("dz-upd").textContent = "—";
    return;
  }
  var W = 860, H = 240, PL = 46, PR = 16, PT = 14, PB = 26;
  var lastEp = pts[pts.length - 1].ep || 0;
  var finEp = (d.final && d.final.ep) || 0;
  var xmax = Math.max(lastEp, finEp, 1);
  var px = function (e) { return PL + (e / xmax) * (W - PL - PR); };
  var py = function (v) { return PT + (1 - v) * (H - PT - PB); };
  var out = "";

  [0, 0.25, 0.5, 0.75, 1].forEach(function (v) {
    var y = py(v);
    out += '<line class="grid" x1="' + PL + '" y1="' + y + '" x2="' + (W - PR) + '" y2="' + y + '"/>';
    out += '<text class="axis" x="' + (PL - 8) + '" y="' + (y + 4) + '" text-anchor="end">' + Math.round(v * 100) + '%</text>';
  });

  var b = d.baseline || {};
  [["A", b.A], ["B", b.B]].forEach(function (pair) {
    if (pair[1] == null) { return; }
    var y = py(pair[1] / 100);
    out += '<line class="base-line" x1="' + PL + '" y1="' + y + '" x2="' + (W - PR) + '" y2="' + y + '"/>';
    out += '<text class="axis" x="' + (W - PR) + '" y="' + (y - 7) + '" text-anchor="end">基线' + pair[0] + " " + pair[1] + "%</text>";
  });

  [["A", "line-dzA"], ["B", "line-dzB"]].forEach(function (pair) {
    var key = pair[0], cls = pair[1];
    var series = pts.filter(function (p) { return p[key] != null; });
    if (series.length > 1) {
      out += '<polyline class="' + cls + '" points="' +
             series.map(function (p) { return px(p.ep) + "," + py(p[key] / 100); }).join(" ") + '"/>';
    }
    series.forEach(function (p) {
      out += '<circle class="' + cls + '" cx="' + px(p.ep) + '" cy="' + py(p[key] / 100) + '" r="3"/>';
    });
  });

  if (d.final && d.final.ep != null) {
    var fx = px(d.final.ep);
    out += '<line class="dz-final" x1="' + fx + '" y1="' + PT + '" x2="' + fx + '" y2="' + (H - PB) + '"/>';
    out += '<text class="axis" x="' + fx + '" y="' + (PT + 10) + '" text-anchor="middle">final A ' +
           d.final.A + "% / B " + d.final.B + "%</text>";
  }

  out += '<text class="axis" x="' + PL + '" y="' + (H - 8) + '" text-anchor="start">0</text>';
  out += '<text class="axis" x="' + (W - PR) + '" y="' + (H - 8) + '" text-anchor="end">' + xmax + " 局</text>";

  el.innerHTML = '<svg viewBox="0 0 ' + W + " " + H + '" role="img">' + out + "</svg>";
  $("dz-upd").textContent = (d && d.updated_at) || "—";
}

function render(d) {
  var L = d.latest || {};
  $("ep").textContent = (L.episode == null) ? "—" : L.episode;
  $("total").textContent = (d.total_episodes == null) ? "—" : d.total_episodes;
  $("eps").textContent = (L.epsilon == null) ? "—" : L.epsilon.toFixed(3);
  $("loss").textContent = (L.loss == null) ? "n/a" : L.loss.toFixed(3);
  $("buf").textContent = (L.buffer == null) ? "—" : L.buffer;
  $("every").textContent = (d.config && d.config.eval_every) ? d.config.eval_every : "—";

  var pts = d.points || [];
  var last = pts.length ? pts[pts.length - 1] : {};
  $("wr").textContent = pct(last.total);
  $("wrsub").textContent = subText(last, "total", "base_total");
  $("wrsub").className = subClass(last, "total", "base_total");

  $("ll").textContent = pct(last.landlord);
  $("llsub").textContent = subText(last, "landlord", "base_landlord");
  $("llsub").className = subClass(last, "landlord", "base_landlord");

  $("ps").textContent = pct(last.peasant);
  $("pssub").textContent = subText(last, "peasant", "base_peasant");
  $("pssub").className = subClass(last, "peasant", "base_peasant");

  var st = $("status");
  if (d.status === "running") {
    st.textContent = "训练进行中";
    st.className = "pill pill-run";
  } else if (d.status === "done") {
    st.textContent = "训练已结束";
    st.className = "pill";
  } else {
    st.textContent = "等待数据";
    st.className = "pill";
  }

  drawChart(pts, d.total_episodes);
  renderTable(pts);
  $("upd").textContent = d.updated_at || "—";
}

function tick() {
  fetch("/live.json?t=" + Date.now(), { cache: "no-store" })
    .then(function (r) { return r.json(); })
    .then(function (d) { render(d); $("conn").textContent = ""; })
    .catch(function () { $("conn").textContent = " · 连接断开（训练/服务是不是停了？）"; });
}

function tickDz() {
  fetch("/douzero.json?t=" + Date.now(), { cache: "no-store" })
    .then(function (r) { return r.json(); })
    .then(function (d) { drawDz(d); })
    .catch(function () { });
}

tick();
tickDz();
setInterval(tick, __POLL_MS__);
setInterval(tickDz, __POLL_MS__);
</script>
</body>
</html>
"""


class _Server(ThreadingHTTPServer):
    """把数据文件路径挂在 server 上，handler 就能读到（handler 没法接构造参数）。"""

    stats_path = "report/live.json"
    douzero_path = "report/douzero_data.js"


class _Handler(BaseHTTPRequestHandler):
    def _respond(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = urlparse(self.path).path
        if route in ("/", "/index.html"):
            html = DASHBOARD_HTML.replace("__POLL_MS__", str(POLL_MS))
            self._respond(html.encode("utf-8"), "text/html; charset=utf-8")
        elif route == "/live.json":
            try:
                with open(self.server.stats_path, "rb") as f:
                    body = f.read()
            except OSError:
                # 训练还没写出第一份快照 —— 给一个合法的空壳，页面自己会显示"等待数据"
                body = b'{"status": "waiting", "latest": {}, "points": []}'
            self._respond(body, "application/json; charset=utf-8")
        elif route == "/douzero.json":
            body = None
            try:
                with open(self.server.douzero_path, encoding="utf-8") as f:
                    m = re.search(r"\{.*\}", f.read(), re.S)
                if m:
                    json.loads(m.group(0))          # 先校验是合法 JSON 再下发
                    body = m.group(0).encode("utf-8")
            except (OSError, ValueError):
                body = None
            if body is None:
                body = b'{"points": []}'
            self._respond(body, "application/json; charset=utf-8")
        else:
            self._respond(b"not found", "text/plain; charset=utf-8", status=404)

    def log_message(self, *args):
        """默认实现会把每个请求打到终端，会把训练日志刷乱 —— 静音。"""
        return


def start_server(stats_path, port=DEFAULT_PORT, host="127.0.0.1"):
    """在后台线程起服务，返回 (httpd, url)；port=0 表示随机挑一个空闲端口。

    默认只绑 127.0.0.1（仅本机可访问）；端口被别的软件独占时退到系统给的空闲端口（WinError 10013 就属于这种），真实端口从返回的 url 里读。
    """
    try:
        httpd = _Server((host, port), _Handler)
    except OSError:
        httpd = _Server((host, 0), _Handler)
    httpd.stats_path = stats_path
    httpd.douzero_path = os.path.join(os.path.dirname(os.path.abspath(stats_path)), "douzero_data.js")
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    real_port = httpd.server_address[1]
    return httpd, f"http://127.0.0.1:{real_port}/"
