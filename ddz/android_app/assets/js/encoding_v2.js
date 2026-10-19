/*
 * 状态 / 动作编码 v2 —— 浏览器版（无第三方库）。
 *
 * 这是 Python 端 ddz/encoding.py + ddz/encoding_v2.py 的逐字移植。
 * 手机上的模型见过的输入必须和训练时一模一样，任何一位差都是"静默变弱"，
 * 所以这里不图省事、不做"等价改写"，只做一比一搬运。
 * 数值一致性由 ddz/android_app/tools/crosscheck_encoding.js 用同一批夹具盯着。
 *
 * 维度（v2.2，静态块 241 维 = 基础 169 + 人类基本功 41 + 信念 30 + 对手身份 1）：
 *   static 241 = 手牌60 + 底牌15 + 上家出牌90 + 各家剩牌3 | 未知牌15 + 威胁度15 + 牌权3 + 手牌结构8
 *                | 角色1 | 信念30 | 对手身份1
 *   frame   93 = 类型14 + 主点数15 + 长度1 + 牌面60 + 相对地主座位3
 *   record  21 = 相对地主座位3 + 点数计数15 + (类型, 主点数, 长度)3
 *
 * 保留三个编码器（169 / 210 / 241），按权重宽度自动选，旧权重不会静默错配。
 */
(function (root) {
  'use strict';

  var NUM_RANKS = 15;

  // 点数值 → 点数索引（PASS 的主点数 0 查不到 → 视为"没有主点数"）
  var RANK_VALUE_TO_INDEX = {};
  for (var v = 3; v <= 17; v++) RANK_VALUE_TO_INDEX[v] = v - 3;

  var ACTION_DIM = 90;
  var FRAME_DIM = 93;
  var RECORD_DIM = 21;
  var STATIC_DIM_BASE = 169;                                    // v2.0 基础块
  var STATIC_DIM_V21 = 210;                                     // v2.1 = 基础 + 人类基本功 41
  var BELIEF_DIM = 2 * NUM_RANKS;                               // 信念块 30（下家15 + 上家15）
  var OPP_DIM = 1;                                              // 对手身份位 1
  var STATIC_DIM = STATIC_DIM_V21 + BELIEF_DIM + OPP_DIM;       // v2.2 当前版本 241

  // ---------- 基础小工具 ----------

  function zeros(n) {
    var a = [];
    for (var i = 0; i < n; i++) a.push(0);
    return a;
  }

  function toMatrix(counts) {
    // 15 个计数 → 60 个数：每个点数前 counts[r] 个槽位填 1
    var vec = [];
    for (var r = 0; r < NUM_RANKS; r++) {
      var n = counts[r];
      for (var k = 0; k < 4; k++) vec.push(k < n ? 1.0 : 0.0);
    }
    return vec;
  }

  function encodeAction(counts, info) {
    // 一手牌 → 90 维：类型 one-hot 14 + 主点数 one-hot 15 + 长度 1 + 牌面 60
    var vec = zeros(14);
    vec[info[0]] = 1.0;
    var rank_vec = zeros(NUM_RANKS);
    var idx = RANK_VALUE_TO_INDEX[info[1]];
    if (idx !== undefined) rank_vec[idx] = 1.0;
    var out = vec.concat(rank_vec, [info[2] / 12.0], toMatrix(counts));
    if (out.length !== ACTION_DIM) throw new Error('encode_action 维度错误 ' + out.length);
    return out;
  }

  function lastPlayCounts(history) {
    // 最近一次真正出牌（非 PASS）的 counts —— last_move 只有 (类型,主点数,长度)，
    // 想编牌面只能回流水里翻出原样 counts
    for (var i = history.length - 1; i >= 0; i--) {
      var counts = history[i][1];
      var any = false;
      for (var r = 0; r < NUM_RANKS; r++) if (counts[r]) { any = true; break; }
      if (any) return counts;
    }
    return zeros(NUM_RANKS);
  }

  // ---------- 静态块各子块 ----------

  function staticCore(game, player) {
    // 前 168 维（不含角色位）：手牌 / 底牌 / 上家出牌 / 各家剩几张
    var vec = toMatrix(game.hands[player]);                        // 自己手牌 60
    for (var r = 0; r < NUM_RANKS; r++) vec.push(game.bottom[r] / 4.0); // 底牌 15
    if (game.last_move === null || game.last_move === undefined) {
      vec = vec.concat(encodeAction(zeros(NUM_RANKS), [0, 0, 0]));  // 新一轮：按 PASS 编
    } else {
      vec = vec.concat(encodeAction(lastPlayCounts(game.history), game.last_move));
    }
    var me = player, down = (player + 1) % 3, up = (player + 2) % 3; // 各家剩几张 3
    vec.push(sumCounts(game.hands[me]) / 20.0,
             sumCounts(game.hands[down]) / 20.0,
             sumCounts(game.hands[up]) / 20.0);
    return vec;
  }

  function unknownBlock(game, player) {
    // 剩余未知牌 15 维：外面每个点数还剩几张（人类"记牌"的核心）
    var total = [];
    for (var r = 0; r < NUM_RANKS; r++) total.push(4);
    total[13] = total[14] = 1;
    var seen = zeros(NUM_RANKS);
    for (var h = 0; h < game.history.length; h++) {
      var counts = game.history[h][1];
      for (var r2 = 0; r2 < NUM_RANKS; r2++) seen[r2] += counts[r2];
    }
    var out = [];
    for (var r3 = 0; r3 < NUM_RANKS; r3++) {
      out.push((total[r3] - game.hands[player][r3] - seen[r3]) / total[r3]);
    }
    return out;
  }

  function threatBlock(game, player) {
    // 威胁度 3×5：每家的剩牌档位 one-hot + 是否我队友（绝对座位顺序 0,1,2）
    var vec = [];
    for (var s = 0; s < 3; s++) {
      var n = sumCounts(game.hands[s]);
      var lvl = n > 5 ? 0 : (n >= 3 ? 1 : (n === 2 ? 2 : 3));
      for (var k = 0; k < 4; k++) vec.push(lvl === k ? 1.0 : 0.0);
      var teammate = (game.landlord !== player && s !== player && s !== game.landlord);
      vec.push(teammate ? 1.0 : 0.0);
    }
    return vec;
  }

  function tempoBlock(game, player) {
    // 牌权/节奏 3 维
    var leading = (game.last_move === null || game.last_move === undefined) ? 1.0 : 0.0;
    var lastIsMe = game.last_player === player ? 1.0 : 0.0;
    var streak = 0;
    for (var i = game.history.length - 1; i >= 0; i--) {
      if (game.history[i][0] !== player) break;
      streak += 1;
    }
    return [leading, lastIsMe, Math.min(streak, 10) / 10.0];
  }

  function structBlock(game, player) {
    // 手牌结构 8 维
    var hand = game.hands[player];
    var singles = 0, pairs = 0, triples = 0, quads = 0;
    for (var r = 0; r < NUM_RANKS; r++) {
      var n = hand[r];
      if (n === 1) singles++;
      else if (n === 2) pairs++;
      else if (n === 3) triples++;
      else if (n === 4) quads++;
    }
    var best = 0, cur = 0;
    for (var r2 = 0; r2 < 12; r2++) {                              // 只算 3~A 的连牌
      cur = hand[r2] >= 1 ? cur + 1 : 0;
      if (cur > best) best = cur;
    }
    var control = hand[11] + hand[12] + hand[13] + hand[14];        // A / 2 / 大小王
    return [singles / 20.0, pairs / 20.0, triples / 20.0, quads / 20.0,
            best / 12.0, hand[12] / 4.0,
            (hand[13] + hand[14]) / 2.0, control / 8.0];
  }

  function beliefBlock(game, player) {
    // 信念块 2×15：外面每个点数的未知牌，分别落在"下家 / 上家"手上的期望占比。
    // 均匀先验：每张未知牌独立等概率落在某个对手手里，权重 = 该家剩牌数。
    //   E[某家持有该点数 r 的张数] = 未知张数(r) × 该家剩牌数 / 两家剩牌数之和
    // 归一化仍除以全副张数（与"剩余未知牌"同尺度）。全部由公开信息推得，不碰对手点数。
    var total = [];
    for (var r = 0; r < NUM_RANKS; r++) total.push(4);
    total[13] = total[14] = 1;
    var seen = zeros(NUM_RANKS);
    for (var h = 0; h < game.history.length; h++) {
      var counts = game.history[h][1];
      for (var r2 = 0; r2 < NUM_RANKS; r2++) seen[r2] += counts[r2];
    }
    var unknown = [];
    for (var r3 = 0; r3 < NUM_RANKS; r3++) {
      var u = total[r3] - game.hands[player][r3] - seen[r3];
      unknown.push(u > 0 ? u : 0);                              // max(0, ·)
    }
    var down = (player + 1) % 3, up = (player + 2) % 3;
    var sizes = [sumCounts(game.hands[down]), sumCounts(game.hands[up])];
    var denom = sizes[0] + sizes[1];
    if (denom <= 0) {                                          // 两家都没牌：退化，别除零
      var z = [];
      for (var i = 0; i < BELIEF_DIM; i++) z.push(0.0);
      return z;
    }
    var vec = [];
    for (var s = 0; s < 2; s++) {
      var share = sizes[s] / denom;
      for (var r4 = 0; r4 < NUM_RANKS; r4++) vec.push(unknown[r4] * share / total[r4]);
    }
    return vec;
  }

  function encodeStaticV21(game, player) {
    // v2.1 静态块 210 维 = 基础 + 人类基本功 41 + 角色位（只为旧权重/对照存在）
    var vec = staticCore(game, player)
      .concat(unknownBlock(game, player))
      .concat(threatBlock(game, player))
      .concat(tempoBlock(game, player))
      .concat(structBlock(game, player));
    vec.push(player === game.landlord ? 1.0 : 0.0);
    if (vec.length !== STATIC_DIM_V21) throw new Error('encode_static_v21 维度错误 ' + vec.length);
    return vec;
  }

  function encodeStatic(game, player, oppFrozen) {
    // v2.2 静态块 241 维 = v2.1 的 210 + 信念块 30 + 对手身份 1
    // 部署时（手机端 / 人机对战）三家都是同一网络，oppFrozen 恒为 0 —— 与训练里占多数
    // 的纯自博弈局一致。
    var vec = encodeStaticV21(game, player)
      .concat(beliefBlock(game, player));
    vec.push(oppFrozen === undefined ? 0.0 : Number(oppFrozen));
    if (vec.length !== STATIC_DIM) throw new Error('encode_static 维度错误 ' + vec.length);
    return vec;
  }

  function encodeStaticBase(game, player) {
    // v2.0 静态块 169 维，只为对照/旧权重存在
    var vec = staticCore(game, player);
    vec.push(player === game.landlord ? 1.0 : 0.0);
    if (vec.length !== STATIC_DIM_BASE) throw new Error('encode_static_base 维度错误 ' + vec.length);
    return vec;
  }

  function sumCounts(counts) {
    var s = 0;
    for (var i = 0; i < counts.length; i++) s += counts[i];
    return s;
  }

  var ENCODERS = {};
  ENCODERS[STATIC_DIM_BASE] = encodeStaticBase;
  ENCODERS[STATIC_DIM_V21] = encodeStaticV21;
  ENCODERS[STATIC_DIM] = encodeStatic;

  // ---------- 动作历史 → 帧（LSTM 的输入） ----------

  function recordOfMove(pid, counts, info, landlord) {
    // 一手动作 → 21 维记录：相对地主座位 one-hot 3 + 点数计数 15 + (类型,主点数,长度) 3
    var seat = [0.0, 0.0, 0.0];
    seat[(pid - landlord + 3) % 3] = 1.0;
    var rec = seat.slice();
    for (var r = 0; r < NUM_RANKS; r++) rec.push(counts[r]);
    rec.push(info[0], info[1], info[2]);
    return rec;
  }

  function frameFromRecord(rec) {
    // 21 维记录 → 93 维帧（与 Python frame_from_record 逐位一致）
    var counts = rec.slice(3, 3 + NUM_RANKS);
    var info = [rec[18], rec[19], rec[20]];
    return encodeAction(counts, info).concat([rec[0], rec[1], rec[2]]);
  }

  function framesFromRecords(recs) {
    var frames = [];
    for (var i = 0; i < recs.length; i++) frames.push(frameFromRecord(recs[i]));
    return frames;
  }

  root.DDZEnc = {
    ACTION_DIM: ACTION_DIM,
    FRAME_DIM: FRAME_DIM,
    RECORD_DIM: RECORD_DIM,
    STATIC_DIM: STATIC_DIM,
    STATIC_DIM_BASE: STATIC_DIM_BASE,
    STATIC_DIM_V21: STATIC_DIM_V21,
    BELIEF_DIM: BELIEF_DIM,
    OPP_DIM: OPP_DIM,
    ENCODERS: ENCODERS,
    encodeAction: encodeAction,
    encodeStatic: encodeStatic,
    encodeStaticV21: encodeStaticV21,
    encodeStaticBase: encodeStaticBase,
    recordOfMove: recordOfMove,
    frameFromRecord: frameFromRecord,
    framesFromRecords: framesFromRecords,
    toMatrix: toMatrix,
    sumCounts: sumCounts
  };
})(typeof window !== 'undefined' ? window : globalThis);
