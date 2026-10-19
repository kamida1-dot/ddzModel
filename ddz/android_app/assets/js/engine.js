/*
 * 斗地主规则引擎 —— 浏览器可用版本（无任何 Node 专有 API，无第三方库）。
 *
 * 这是 Python 参考实现（ddz/env/cards.py、ddz/env/card_type.py、ddz/env/game.py）
 * 的逐字移植，只供安卓 WebView 使用。规则必须与训练时完全一致：
 * 详见 ddz/docs/card_types.md 与 ddz/android_app/tools/crosscheck.js 的自校验夹具。
 *
 * 牌的表示：长度 15 的点数计数数组，索引 0~14 = 3 4 5 6 7 8 9 10 J Q K A 2 小王 大王。
 * 点数值 rank_value：索引 0~12 → 3~15，小王 = 16，大王 = 17。
 */
(function (root) {
  'use strict';

  var NUM_RANKS = 15;
  // 索引 0~14 → 点数值
  var RANK_VALUES = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];

  // 与 Python env/card_type.py 的 ComboType 一一对应（值为枚举整数）
  var ComboType = {
    PASS: 0,
    SINGLE: 1,
    PAIR: 2,
    TRIPLE: 3,
    TRIPLE_ONE: 4,
    TRIPLE_PAIR: 5,
    STRAIGHT: 6,
    PAIR_STRAIGHT: 7,
    PLANE: 8,
    PLANE_SINGLE: 9,
    PLANE_PAIR: 10,
    FOUR_TWO: 11,
    BOMB: 12,
    ROCKET: 13
  };

  // ---------- classify 的内部小工具 ----------

  function _nonzero(counts) {
    // [[点数索引, 张数], ...]，只保留非零，索引升序
    var out = [];
    for (var i = 0; i < counts.length; i++) {
      if (counts[i]) out.push([i, counts[i]]);
    }
    return out;
  }

  function _consecutive(idxs) {
    // 索引列表是否连续递增（相邻差 1）。空表/单元素视为连续。
    for (var i = 1; i < idxs.length; i++) {
      if (idxs[i] - idxs[i - 1] !== 1) return false;
    }
    return true;
  }

  // 识别一手牌的类型。counts —— 长度 15 计数数组。
  // 返回 [ComboType, 主点数 rank_value, 长度参数]；不合法返回 null。
  function classify(counts) {
    var n = 0;
    for (var i = 0; i < counts.length; i++) n += counts[i];
    if (n === 0) return null;

    var items = _nonzero(counts);           // [[索引, 张数], ...]
    var idxs = [];
    for (var k = 0; k < items.length; k++) idxs.push(items[k][0]);
    var quads = [], trips = [], pairs = [], singles = [];
    for (var k2 = 0; k2 < items.length; k2++) {
      var idx = items[k2][0], c = items[k2][1];
      if (c === 4) quads.push(idx);
      else if (c === 3) trips.push(idx);
      else if (c === 2) pairs.push(idx);
      else if (c === 1) singles.push(idx);
    }

    // ===== 小牌型（n ≤ 5）：按总张数直接分派 =====
    if (n === 1) {                                    // 单张
      return [ComboType.SINGLE, RANK_VALUES[idxs[0]], 1];
    }
    if (n === 2) {                                    // 对子 / 王炸
      if (pairs.length) return [ComboType.PAIR, RANK_VALUES[pairs[0]], 1];
      if (counts[13] && counts[14]) return [ComboType.ROCKET, RANK_VALUES[14], 1];
      return null;
    }
    if (n === 3) {                                    // 三不带
      if (trips.length) return [ComboType.TRIPLE, RANK_VALUES[trips[0]], 1];
      return null;
    }
    if (n === 4) {                                    // 炸弹优先于三带一
      if (quads.length) return [ComboType.BOMB, RANK_VALUES[quads[0]], 1];
      if (trips.length && singles.length) return [ComboType.TRIPLE_ONE, RANK_VALUES[trips[0]], 1];
      return null;
    }
    if (n === 5 && trips.length && pairs.length) {    // 三带对
      return [ComboType.TRIPLE_PAIR, RANK_VALUES[trips[0]], 1];
    }

    // ===== 四带二：1 个四张 + 两单（n=6）或两对（n=8）=====
    if (quads.length === 1) {
      var q = quads[0];
      if (n === 6) return [ComboType.FOUR_TWO, RANK_VALUES[q], 1];       // 翅膀 = 任意两张（可同点）
      if (n === 8 && pairs.length === 2) return [ComboType.FOUR_TWO, RANK_VALUES[q], 2]; // 两对不同点数
    }

    // ===== 顺子：全员单张、连续、最大到 A =====
    if (singles.length === items.length && n >= 5 &&
        _consecutive(idxs) && idxs[idxs.length - 1] <= 11) {
      return [ComboType.STRAIGHT, RANK_VALUES[idxs[idxs.length - 1]], n];
    }

    // ===== 连对：全员成对、≥3 对、连续、最大到 A =====
    if (pairs.length === items.length && n >= 6 &&
        _consecutive(idxs) && idxs[idxs.length - 1] <= 11) {
      return [ComboType.PAIR_STRAIGHT, RANK_VALUES[idxs[idxs.length - 1]], Math.floor(n / 2)];
    }

    // ===== 飞机族：连续"三张段"作机体，剩余作翅膀 =====
    // 机体候选：恰好三张、且不超过 A；2/王不进机体，翅膀不用机体内的点数
    var body_pool = [];
    for (var m = 0; m < items.length; m++) {
      if (items[m][1] === 3 && items[m][0] <= 11) body_pool.push(items[m][0]);
    }
    // 机体组数从长到短尝试：长段不合法就换短段（规则：存在一种合法解释即可）
    for (var g = body_pool.length; g > 1; g--) {
      for (var start = 0; start <= body_pool.length - g; start++) {
        var seg = body_pool.slice(start, start + g);
        if (!_consecutive(seg)) continue;
        var rest = counts.slice();                    // 复制一份，机体各扣 3 张
        for (var t = 0; t < seg.length; t++) rest[seg[t]] -= 3;
        var rest_total = 0;
        for (var t2 = 0; t2 < rest.length; t2++) rest_total += rest[t2];
        var main = RANK_VALUES[seg[seg.length - 1]];  // 主点数 = 机体最大点数
        if (rest_total === 0) return [ComboType.PLANE, main, g]; // 纯飞机
        var allPairs = true;
        for (var t3 = 0; t3 < rest.length; t3++) {
          if (rest[t3] && rest[t3] !== 2) { allPairs = false; break; }
        }
        if (rest_total === 2 * g && allPairs) {         // 翅膀 = g 个整对
          return [ComboType.PLANE_PAIR, main, g];
        }
        if (rest_total === g) {                         // 翅膀 = g 张任意单
          return [ComboType.PLANE_SINGLE, main, g];
        }
      }
    }
    return null;
  }

  // 判断 a 能否压过 b（a/b 都是 classify() 返回的三元组）。
  function beats(a, b) {
    var a_type = a[0], a_main = a[1], a_len = a[2];
    var b_type = b[0], b_main = b[1], b_len = b[2];
    if (b_type === ComboType.PASS) return true;       // 上家没出牌（新一轮）
    if (a_type === ComboType.PASS) return false;      // "不要"压不了任何牌
    if (a_type === ComboType.ROCKET) return b_type !== ComboType.ROCKET; // 王炸压一切
    if (b_type === ComboType.ROCKET) return false;
    if (a_type === ComboType.BOMB && b_type !== ComboType.BOMB) return true;
    if (b_type === ComboType.BOMB && a_type !== ComboType.BOMB) return false;
    return a_type === b_type && a_len === b_len && a_main > b_main;
  }

  // ---------- legal_moves 的内部小工具 ----------

  function _countsOf(spec) {
    // {点数索引: 张数} → 长度 15 的计数数组
    var counts = [];
    for (var i = 0; i < NUM_RANKS; i++) counts.push(spec[i] || 0);
    return counts;
  }

  function _merge(base, extra) {
    var spec = {};
    for (var k in base) spec[k] = base[k];
    for (var k2 in extra) spec[k2] = (spec[k2] || 0) + extra[k2];
    return spec;
  }

  function _choose(size, pool) {
    // 从 pool=[[点数索引, 可用张数], ...] 中取 size 张的所有计数组合。
    // 返回 [{索引: 张数}, ...]，每个组合恰好 size 张，互不重复。
    if (size === 0) return [{}];
    if (!pool.length) return [];
    var r = pool[0][0], avail = pool[0][1];
    var rest = pool.slice(1);
    var combos = [];
    var maxTake = Math.min(avail, size);
    for (var take = 0; take <= maxTake; take++) {
      var subs = _choose(size - take, rest);
      for (var s = 0; s < subs.length; s++) {
        var combo = {};
        for (var k in subs[s]) combo[k] = subs[s][k];
        if (take) combo[r] = take;
        combos.push(combo);
      }
    }
    return combos;
  }

  function _combinations(arr, k) {
    // arr 中取 k 个的索引组合（与 itertools.combinations 语义一致）
    var res = [];
    function rec(start, cur) {
      if (cur.length === k) { res.push(cur.slice()); return; }
      for (var i = start; i < arr.length; i++) {
        cur.push(arr[i]);
        rec(i + 1, cur);
        cur.pop();
      }
    }
    rec(0, []);
    return res;
  }

  function _mk(r, k) { var s = {}; s[r] = k; return s; }

  // 枚举当前玩家所有合法出牌动作。
  // handCounts —— 手牌（长度 15 计数数组）
  // lastMove   —— 上家出牌的 [type, main, len]；新一轮领出为 null
  // 返回：动作列表，每个动作 = [出牌 counts, classify 三元组]
  function legalMoves(handCounts, lastMove) {
    var hand = handCounts.slice();
    var found = {};   // counts 逗号串 → [counts, info]，天然去重

    function add(spec) {
      var counts = _countsOf(spec);
      var key = counts.join(',');
      if (found[key] !== undefined) return;
      var info = classify(counts);
      if (info === null) return;                 // 生成器只产出规范形，这里是防御性兜底
      if (lastMove === null || lastMove === undefined || beats(info, lastMove)) {
        found[key] = [counts, info];
      }
    }

    var ranks = [];
    for (var r = 0; r < NUM_RANKS; r++) if (hand[r]) ranks.push(r);

    // 单张 / 对子 / 三张 / 炸弹 / 王炸
    for (var i = 0; i < ranks.length; i++) {
      var rr = ranks[i];
      add(_mk(rr, 1));
      if (hand[rr] >= 2) add(_mk(rr, 2));
      if (hand[rr] >= 3) add(_mk(rr, 3));
      if (hand[rr] >= 4) add(_mk(rr, 4));
    }
    if (hand[13] && hand[14]) add({ 13: 1, 14: 1 });

    // 三带一 / 三带对：翅膀是任意一张 / 任意一对（可含 2 和王）
    for (var a1 = 0; a1 < ranks.length; a1++) {
      var rt = ranks[a1];
      if (hand[rt] < 3) continue;
      for (var b1 = 0; b1 < ranks.length; b1++) {
        var s1 = ranks[b1];
        if (s1 === rt) continue;
        var spec1 = {}; spec1[rt] = 3; spec1[s1] = 1;
        add(spec1);
        if (hand[s1] >= 2) {
          var spec2 = {}; spec2[rt] = 3; spec2[s1] = 2;
          add(spec2);
        }
      }
    }

    // 顺子（≥5 张连续单张）/ 连对（≥3 对连续）：上限到 A（索引 11）
    for (var start1 = 0; start1 < 12; start1++) {
      for (var length1 = 5; length1 <= 12; length1++) {
        var end1 = start1 + length1 - 1;
        if (end1 > 11) break;
        var ok1 = true;
        for (var i1 = start1; i1 <= end1; i1++) if (!hand[i1]) { ok1 = false; break; }
        if (ok1) {
          var specS = {};
          for (var i2 = start1; i2 <= end1; i2++) specS[i2] = 1;
          add(specS);
        }
      }
    }
    for (var start2 = 0; start2 < 12; start2++) {
      for (var length2 = 3; length2 <= 10; length2++) {
        var end2 = start2 + length2 - 1;
        if (end2 > 11) break;
        var ok2 = true;
        for (var i3 = start2; i3 <= end2; i3++) if (hand[i3] < 2) { ok2 = false; break; }
        if (ok2) {
          var specP = {};
          for (var i4 = start2; i4 <= end2; i4++) specP[i4] = 2;
          add(specP);
        }
      }
    }

    // 四带二：四张 + 两单（任意两张，可同点、可含双王）或 两个不同点数的对子
    for (var q1 = 0; q1 < ranks.length; q1++) {
      var qr = ranks[q1];
      if (hand[qr] < 4) continue;
      var pool = [];
      for (var pr = 0; pr < ranks.length; pr++) {
        if (ranks[pr] !== qr) pool.push([ranks[pr], hand[ranks[pr]]]);
      }
      var wings = _choose(2, pool);
      for (var w1 = 0; w1 < wings.length; w1++) {
        add(_merge(_mk(qr, 4), wings[w1]));
      }
      var pair_ranks = [];
      for (var pr2 = 0; pr2 < pool.length; pr2++) if (pool[pr2][1] >= 2) pair_ranks.push(pool[pr2][0]);
      var pairCombos = _combinations(pair_ranks, 2);
      for (var pc = 0; pc < pairCombos.length; pc++) {
        var twoPair = {}; twoPair[pairCombos[pc][0]] = 2; twoPair[pairCombos[pc][1]] = 2;
        add(_merge(_mk(qr, 4), twoPair));
      }
    }

    // 飞机（纯 / 带单 / 带对）：机体是连续的三张段，翅膀不用机体内的点数
    var body_pool = [];
    for (var bp = 0; bp < ranks.length; bp++) {
      if (hand[ranks[bp]] >= 3 && ranks[bp] <= 11) body_pool.push(ranks[bp]);
    }
    for (var a2 = 0; a2 < body_pool.length; a2++) {
      for (var b2 = a2 + 1; b2 < body_pool.length; b2++) {
        var seg = body_pool.slice(a2, b2 + 1);
        if (!_consecutive(seg)) break;
        var g2 = seg.length;
        var body = {};
        for (var sg = 0; sg < seg.length; sg++) body[seg[sg]] = 3;
        add(body);                                     // 纯飞机
        var pool2 = [];
        for (var pr3 = 0; pr3 < ranks.length; pr3++) {
          if (seg.indexOf(ranks[pr3]) < 0) pool2.push([ranks[pr3], hand[ranks[pr3]]]);
        }
        var wingSingles = _choose(g2, pool2);          // 带单：任意 g 张
        for (var ws = 0; ws < wingSingles.length; ws++) {
          add(_merge(body, wingSingles[ws]));
        }
        var pair_ranks2 = [];
        for (var pr4 = 0; pr4 < pool2.length; pr4++) if (pool2[pr4][1] >= 2) pair_ranks2.push(pool2[pr4][0]);
        var wingPairs = _combinations(pair_ranks2, g2); // 带对：g 个不同点数的对子
        for (var wp = 0; wp < wingPairs.length; wp++) {
          var wingSpec = {};
          for (var wr = 0; wr < wingPairs[wp].length; wr++) wingSpec[wingPairs[wp][wr]] = 2;
          add(_merge(body, wingSpec));
        }
      }
    }

    if (lastMove !== null && lastMove !== undefined) { // 只有跟牌才可以 PASS
      var pass_counts = [];
      for (var z = 0; z < NUM_RANKS; z++) pass_counts.push(0);
      found[pass_counts.join(',')] = [pass_counts, [ComboType.PASS, 0, 0]];
    }

    var out = [];
    var keys = Object.keys(found);
    for (var ki = 0; ki < keys.length; ki++) out.push(found[keys[ki]]);
    return out;
  }

  // ---------- Game 状态机 ----------

  var NUM_PLAYERS = 3;
  var HAND_SIZE = 17;

  function _rankIndexOf(cid) {
    return cid < 52 ? Math.floor(cid / 4) : 13 + (cid - 52);
  }

  function _countsFromCards(cids) {
    var counts = [];
    for (var i = 0; i < NUM_RANKS; i++) counts.push(0);
    for (var c = 0; c < cids.length; c++) counts[_rankIndexOf(cids[c])] += 1;
    return counts;
  }

  // 简易可播种 PRNG（mulberry32）。注意：与 Python random 的洗牌序列不同，
  // 但只影响"发到哪副牌"，不影响任何规则；规则一致性由跨语言夹具保证。
  function _makeRng(seed) {
    var a = (seed >>> 0) || 1;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function _shuffle(arr, rand) {
    for (var i = arr.length - 1; i > 0; i--) {
      var j = Math.floor(rand() * (i + 1));
      var tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
    }
    return arr;
  }

  function Game(opts) {
    opts = opts || {};
    if (opts.seed === undefined || opts.seed === null) {
      this._rand = Math.random;
    } else {
      this._rand = _makeRng(opts.seed);
    }
    if (opts.deal) {
      // 注入固定牌局（供复现/自校验）：hands/landlord/bottom 为最终出牌阶段状态
      this.hands = [];
      for (var p = 0; p < NUM_PLAYERS; p++) this.hands.push(opts.deal.hands[p].slice());
      this.landlord = opts.deal.landlord;
      this.bottom = (opts.deal.bottom || []).slice();
      this._beginPlay();
    } else {
      this.reset();
    }
  }

  Game.prototype._deal = function () {
    var deck = [];
    for (var i = 0; i < 54; i++) deck.push(i);
    _shuffle(deck, this._rand);
    this.hands = [];
    for (var p = 0; p < NUM_PLAYERS; p++) {
      this.hands.push(_countsFromCards(deck.slice(p * HAND_SIZE, (p + 1) * HAND_SIZE)));
    }
    this.bottom = _countsFromCards(deck.slice(NUM_PLAYERS * HAND_SIZE));
  };

  Game.prototype._bidding = function () {
    // 定地主：v1 随机选一家，底牌并入手牌
    this.landlord = Math.floor(this._rand() * NUM_PLAYERS);
    for (var r = 0; r < NUM_RANKS; r++) this.hands[this.landlord][r] += this.bottom[r];
  };

  Game.prototype._beginPlay = function () {
    this.current = this.landlord;
    this.last_move = null;
    this.last_player = null;
    this.pass_count = 0;
    this._winner = null;
    this.history = [];
  };

  Game.prototype.reset = function () {
    this._deal();
    this._bidding();
    this._beginPlay();
  };

  Game.prototype.currentPlayer = function () {
    return this.current;
  };

  Game.prototype.legal = function () {
    return legalMoves(this.hands[this.current], this.last_move);
  };

  Game.prototype.step = function (action) {
    // action = [counts, info]，必须来自 legal()
    var counts = action[0], info = action[1];
    var player = this.current;

    if (info[0] === ComboType.PASS) {
      this.pass_count += 1;
      if (this.pass_count === 2) {      // 两家都不要 → 一轮结束
        this.last_move = null;
        this.pass_count = 0;
      }
    } else {
      var hand = this.hands[player];
      for (var r = 0; r < counts.length; r++) hand[r] -= counts[r];
      this.last_move = info;
      this.last_player = player;
      this.pass_count = 0;
    }

    this.history.push([player, counts.slice()]);

    var total = 0;
    for (var i = 0; i < this.hands[player].length; i++) total += this.hands[player][i];
    if (total === 0) {                  // 出完手牌即胜
      this._winner = player;
      return;
    }
    this.current = (player + 1) % NUM_PLAYERS;
  };

  Game.prototype.isOver = function () {
    return this._winner !== null;
  };

  Game.prototype.winner = function () {
    return this._winner;
  };

  Game.prototype.payoffs = function () {
    if (this._winner === null) return null;
    var sign = this._winner === this.landlord ? 1 : -1;
    var out = [];
    for (var p = 0; p < NUM_PLAYERS; p++) out.push(p === this.landlord ? sign : -sign);
    return out;
  };

  root.DDZ = {
    ComboType: ComboType,
    NUM_RANKS: NUM_RANKS,
    RANK_VALUES: RANK_VALUES,
    classify: classify,
    beats: beats,
    legalMoves: legalMoves,
    Game: Game
  };
})(typeof window !== 'undefined' ? window : this);
