/*
 * v2 的 JS 推理后端 —— 浏览器版，等价于 Python 的 ddz/lite_net_v2.py。
 *
 * 两个必须和 Python/torch 侧对齐的点（tools/crosscheck_encoding.js 与本文件的自检盯着）：
 *   1) 门顺序：PyTorch 的 weight_ih / weight_hh 都是 [4H, ·]，四块按 i, f, g, o
 *      （输入门 / 遗忘门 / 候选 / 输出门）排列 —— 不是 i,f,o,g。搞反不报错，
 *      只会算出一个"很像但不一样"的模型。
 *   2) 记忆来源：每步都从零重算整条序列，不做增量维护 (h, c)。推理与训练共用
 *      同一条前向路径，模型才不会自我欺骗。
 *
 * 权重合同（由 tools/export_weights_js.py 生成，键名与 export_npz_v2.py 一致）：
 *   lstm_w_ih [4H,93] / lstm_w_hh [4H,H] / lstm_b_ih [4H] / lstm_b_hh [4H]
 *   w1..w4 / b1..b4（打分头四层，顺序 = LSTMQNet.head 的层顺序）
 */
(function (root) {
  'use strict';

  var GATES = 4;                     // i, f, g, o

  function sigmoid(x) { return 1.0 / (1.0 + Math.exp(-x)); }

  // base64 → Float32Array（统一按小端解释；安卓 WebView 恒为小端）
  function decodeFloat32(b64) {
    var bin = atob(b64);
    var n = bin.length;
    var bytes = new Uint8Array(n);
    for (var i = 0; i < n; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer, bytes.byteOffset, n >> 2);
  }

  // 二维 [rows, cols] ⊕ 一维 [cols] → [rows]（矩阵乘向量）
  function matVec(m, v, rows, cols, out) {
    for (var r = 0; r < rows; r++) {
      var base = r * cols, s = 0;
      for (var c = 0; c < cols; c++) s += m[base + c] * v[c];
      out[r] = s;
    }
    return out;
  }

  // 二维 [rows, cols] @ 二维 [n, cols]^T → [n, rows]（一次给 N 个候选动作前向）
  // 输出按 [n, rows] 布局（样本优先）—— 这样下一层的输入仍是"每行一个样本"，
  // 与首层拼接时用的 [n, inDim] 布局一致，不会在层与层之间悄悄转置。
  function matMulT(m, x, rows, cols, n, out) {
    for (var j = 0; j < n; j++) {
      var xb = j * cols, ob = j * rows;
      for (var r = 0; r < rows; r++) {
        var base = r * cols, s = 0;
        for (var c = 0; c < cols; c++) s += m[base + c] * x[xb + c];
        out[ob + r] = s;
      }
    }
    return out;
  }

  function zeros(n) {
    var a = new Float32Array(n);
    return a;
  }

  function LiteLSTMNet(spec) {
    // spec = window.DDZWeights（tensors 里每项 {rows, cols, b64}）
    var t = spec.tensors;
    this.w_ih = decodeFloat32(t.lstm_w_ih.b64);   // [4H, 93]
    this.w_hh = decodeFloat32(t.lstm_w_hh.b64);   // [4H, H]
    this.b_ih = decodeFloat32(t.lstm_b_ih.b64);   // [4H]
    this.b_hh = decodeFloat32(t.lstm_b_hh.b64);   // [4H]
    this.head = [
      [decodeFloat32(t.w1.b64), decodeFloat32(t.b1.b64)],
      [decodeFloat32(t.w2.b64), decodeFloat32(t.b2.b64)],
      [decodeFloat32(t.w3.b64), decodeFloat32(t.b3.b64)],
      [decodeFloat32(t.w4.b64), decodeFloat32(t.b4.b64)]
    ];
    this.meta = spec.meta;

    this.hidden = t.lstm_w_hh.rows / GATES;                 // H
    this.frame_dim = t.lstm_w_ih.cols;                      // 93
    // 静态块宽度从打分头第一层反推：cols = 静态块 + 记忆 + 候选动作
    this.static_dim = t.w1.cols - this.hidden - root.DDZEnc.ACTION_DIM;
    if (!root.DDZEnc.ENCODERS[this.static_dim]) {
      throw new Error('权重里的静态块宽度是 ' + this.static_dim + '，没有对应编码器 —— 权重和编码版本对不上');
    }
    this._encode = root.DDZEnc.ENCODERS[this.static_dim];
    // 复用缓冲，避免每个局面重复分配
    this._gates = zeros(GATES * this.hidden);
    this._hx = zeros(this.hidden);
    this._tmp = zeros(GATES * this.hidden);
  }

  LiteLSTMNet.prototype.encodeSeq = function (frames) {
    // frames: 数组，每个元素是长度 93 的数组 → 记忆向量 [H]；L = 0 → 全 0
    var H = this.hidden;
    var h = zeros(H), c = zeros(H);
    var L = frames.length;
    if (L === 0) return h;
    var G4 = GATES * H;
    // xw[t] = W_ih @ x_t + b_ih，一次性算完所有步
    var xw = new Float32Array(L * G4);
    var step = new Float32Array(G4);                          // 长度 = 4H（不是帧维度！）
    if (frames[0].length !== this.frame_dim) {
      throw new Error('帧维度错误 ' + frames[0].length + ' ≠ ' + this.frame_dim);
    }
    for (var t = 0; t < L; t++) {
      matVec(this.w_ih, frames[t], G4, this.frame_dim, step);
      var off = t * G4;
      for (var k = 0; k < G4; k++) xw[off + k] = step[k] + this.b_ih[k];
    }
    for (var t2 = 0; t2 < L; t2++) {
      var off2 = t2 * G4;
      var gates = this._gates;
      for (var r = 0; r < G4; r++) {
        var base = r * H, s = this.b_hh[r];
        for (var kk = 0; kk < H; kk++) s += this.w_hh[base + kk] * h[kk];
        gates[r] = xw[off2 + r] + s;
      }
      var i0 = 0, f0 = H, g0 = 2 * H, o0 = 3 * H;
      for (var u = 0; u < H; u++) {
        var fi = sigmoid(gates[f0 + u]);
        var ii = sigmoid(gates[i0 + u]);
        var gg = Math.tanh(gates[g0 + u]);
        c[u] = fi * c[u] + ii * gg;
        h[u] = sigmoid(gates[o0 + u]) * Math.tanh(c[u]);
      }
    }
    return h;
  };

  LiteLSTMNet.prototype.forward = function (statics, memory, actions) {
    // statics [N, S] / memory [H] / actions [N, 90] → Q [N]
    var N = actions.length;
    var S = this.static_dim, H = this.hidden, A = root.DDZEnc.ACTION_DIM;
    var inDim = S + H + A;
    var cur = new Float32Array(N * inDim);
    for (var j = 0; j < N; j++) {
      var b = j * inDim, s = statics[j];
      for (var k = 0; k < S; k++) cur[b + k] = s[k];
      for (var k2 = 0; k2 < H; k2++) cur[b + S + k2] = memory[k2];
      var a = actions[j];
      for (var k3 = 0; k3 < A; k3++) cur[b + S + H + k3] = a[k3];
    }
    // 打分头四层：前三层 Linear+ReLU，最后一层 Linear
    var curCols = inDim;
    for (var li = 0; li < 4; li++) {
      var w = this.head[li][0], bias = this.head[li][1];
      var rows = this.meta.head_rows[li];
      var pre = new Float32Array(rows * N);
      matMulT(w, cur, rows, curCols, N, pre);
      var res = new Float32Array(rows * N);
      var isLast = (li === 3);
      for (var j2 = 0; j2 < N; j2++) {
        var bj = j2 * rows;
        for (var r = 0; r < rows; r++) {
          var v = pre[bj + r] + bias[r];
          res[bj + r] = (!isLast && v < 0) ? 0 : v;
        }
      }
      cur = res; curCols = rows;
    }
    return cur;                                               // 末层 rows = 1 → 长度 N
  };

  // ---------- 智能体：与 Python LiteLSTMAgent 同一套控制流 ----------

  function LiteLSTMAgent(net, opts) {
    opts = opts || {};
    this.net = net;
    this.epsilon = opts.epsilon === undefined ? 0.0 : opts.epsilon;
    this.records = [];                                        // 本局公共动作历史（21 维/手）
    this._encode = net._encode;
    this._seed = (opts.seed === undefined ? 12345 : opts.seed) >>> 0;
  }

  LiteLSTMAgent.prototype._rand = function () {
    // mulberry32，仅用于 ε 探索，不涉及规则
    this._seed = (this._seed + 0x6D2B79F5) | 0;
    var t = this._seed;
    t = Math.imul(t ^ (t >>> 15), 1 | t);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  LiteLSTMAgent.prototype.observe = function (pid, counts, info, landlord) {
    // 记下刚发生的一手（含 PASS）—— 和 torch 版一样，AI 需要看完整局历史
    this.records.push(root.DDZEnc.recordOfMove(pid, counts, info, landlord));
  };

  LiteLSTMAgent.prototype.encode = function (game, seat) {
    return this._encode(game, seat);
  };

  LiteLSTMAgent.prototype.memory = function () {
    if (!this.records.length) return zeros(this.net.hidden);
    return this.net.encodeSeq(root.DDZEnc.framesFromRecords(this.records));
  };

  LiteLSTMAgent.prototype.score = function (staticVec, memory, actions) {
    // 给一批候选动作打分，返回普通数组（长度 = 候选个数）
    if (!actions.length) return [];
    var statics = [], acts = [];
    for (var i = 0; i < actions.length; i++) {
      statics.push(staticVec);
      acts.push(root.DDZEnc.encodeAction(actions[i][0], actions[i][1]));
    }
    var q = this.net.forward(statics, memory, acts);
    var out = [];
    for (var j = 0; j < q.length; j++) out.push(q[j]);
    return out;
  };

  LiteLSTMAgent.prototype.choose = function (game) {
    var actions = game.legal();
    if (actions.length === 1) return actions[0];              // 只有一个选择，不打分
    if (this._rand() < this.epsilon) {
      return actions[Math.floor(this._rand() * actions.length)];
    }
    var staticVec = this._encode(game, game.currentPlayer());
    var qs = this.score(staticVec, this.memory(), actions);
    var best = 0;
    for (var i = 1; i < qs.length; i++) if (qs[i] > qs[best]) best = i;
    return actions[best];
  };

  root.DDZLite = {
    LiteLSTMNet: LiteLSTMNet,
    LiteLSTMAgent: LiteLSTMAgent,
    decodeFloat32: decodeFloat32
  };
})(typeof window !== 'undefined' ? window : globalThis);
