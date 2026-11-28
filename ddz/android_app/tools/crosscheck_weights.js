/*
 * JS 推理 vs torch 推理的数值比对（node 跑）。
 *
 * 读 gen_weight_fixture.py 生成的 report/jscheck_fixture.json：
 *   enc  —— 用开局快照重放真实流水，比 JS 编码器与 Python 编码器的静态块/帧
 *   seq  —— 比 LSTM 记忆向量与打分头输出
 * 任何一项超阈值就退出码非 0，防止"抄错但看起来正常"的模型被装进 APK。
 */
'use strict';

const fs = require('fs');
const path = require('path');

// engine.js 用 `typeof window !== 'undefined' ? window : this` 挂载，node 里 top-level
// this 是 module.exports，所以先伪造 window = globalThis，三个库才会挂到全局。
global.window = globalThis;
const JS_DIR = path.join(__dirname, '..', 'assets', 'js');
require(path.join(JS_DIR, 'engine.js'));
require(path.join(JS_DIR, 'encoding_v2.js'));
require(path.join(JS_DIR, 'lite_net_v2.js'));
const WEIGHTS = process.env.DDZ_WEIGHTS || 'weights_v25.js';
require(path.join(JS_DIR, WEIGHTS));

const DDZ = globalThis.DDZ;
const DDZEnc = globalThis.DDZEnc;
const DDZLite = globalThis.DDZLite;

const FIX = path.join(__dirname, '..', '..', 'report', 'jscheck_fixture.json');

function maxDiff(a, b) {
  if (a.length !== b.length) {
    throw new Error('长度不一致：JS ' + a.length + ' vs 参考 ' + b.length);
  }
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (!isFinite(d)) return Infinity;          // NaN/Inf 不能因为 NaN>m 恒为 false 而被漏掉
    if (d > m) m = d;
  }
  return m;
}

function main() {
  const fx = JSON.parse(fs.readFileSync(FIX, 'utf8'));
  const net = new DDZLite.LiteLSTMNet(globalThis.DDZWeights);
  console.log('JS 网络：静态块 ' + net.static_dim + ' / 记忆 ' + net.hidden
    + ' / 帧 ' + net.frame_dim + ' / 参数 ' + net.meta.params.toLocaleString());

  // ---------- 编码器：真实局面重放 ----------
  let worstStatic = 0, worstFrame = 0, nFrame = 0, nEnc = 0;
  for (const e of fx.enc) {
    const g = new DDZ.Game({ deal: { hands: e.hands, landlord: e.landlord, bottom: e.bottom } });
    for (const mv of e.moves) g.step([mv[1], mv[2]]);
    if (g.currentPlayer() !== e.player) {
      throw new Error('重放后行动者不一致：JS ' + g.currentPlayer() + ' vs ' + e.player);
    }
    worstStatic = Math.max(worstStatic, maxDiff(DDZEnc.encodeStatic(g, e.player), e.static));

    const recs = e.moves.map((mv) => DDZEnc.recordOfMove(mv[0], mv[1], mv[2], e.landlord));
    const frames = DDZEnc.framesFromRecords(recs);
    if (frames.length !== e.frames.length) {
      throw new Error('帧数不一致：JS ' + frames.length + ' vs ' + e.frames.length);
    }
    for (let i = 0; i < frames.length; i++) {
      worstFrame = Math.max(worstFrame, maxDiff(frames[i], e.frames[i]));
      nFrame++;
    }
    nEnc++;
  }

  // ---------- LSTM + 打分头 ----------
  let worstMem = 0, worstQ = 0, nQ = 0;
  for (const s of fx.seq) {
    const mem = net.encodeSeq(s.frames);
    worstMem = Math.max(worstMem, maxDiff(mem, s.memory));
    const statics = s.actions.map(() => s.static);
    const q = net.forward(statics, mem, s.actions);
    worstQ = Math.max(worstQ, maxDiff(q, s.q));
    nQ += q.length;
  }

  console.log('--- 比对结果（最大绝对误差）---');
  console.log('  静态块 ' + net.static_dim + ' 维 × ' + nEnc + ' 局面 : ' + worstStatic.toExponential(2));
  console.log('  帧  93 维 × ' + nFrame + ' 手       : ' + worstFrame.toExponential(2));
  console.log('  记忆 128 维 × ' + fx.seq.length + ' 序列 : ' + worstMem.toExponential(2));
  console.log('  Q 打分 × ' + nQ + ' 候选         : ' + worstQ.toExponential(2));

  const fail = [];
  if (!(worstStatic < 1e-6)) fail.push('静态块误差超 1e-6');
  if (!(worstFrame < 1e-6)) fail.push('帧误差超 1e-6');
  if (!(worstMem < 1e-3)) fail.push('记忆误差超 1e-3');
  if (!(worstQ < 1e-2)) fail.push('Q 误差超 1e-2');

  if (fail.length) {
    console.error('×× 不一致：' + fail.join('；'));
    process.exit(1);
  }
  console.log('√ JS 推理与 torch 推理数值一致 —— 可以打包。');
}

main();
