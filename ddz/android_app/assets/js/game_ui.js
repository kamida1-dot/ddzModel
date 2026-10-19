/*
 * 斗地主人机对战的驱动层 + 渲染层（纯原生 JS，无第三方库、无网络请求）。
 *
 * 为什么这样分层：engine.js 只管规则与状态推进，本文件只负责"驱动它 + 把它画出来"。
 * 规则与界面解耦后，改 UI 不必碰规则，规则自校验也不会被界面代码污染。
 *
 * 两个必须守住的不变量：
 *   1) 每一手（含 PASS）都要先让两个 AI observe 公开历史，再 game.step ——
 *      顺序反了，AI 看到的局面就与训练时的信息集不一致，会"静默变弱"。
 *   2) 人类手牌区只在手牌本身变化时重建，选中态只切换单个节点的 class ——
 *      移动端每次刷新整块重建会闪，触屏体验差。
 */
(function () {
  'use strict';

  var RANKS = 15;

  // engine.js 缺失时也不能直接抛错（页面要能优雅提示而不是白屏）
  var PASS = (typeof DDZ !== 'undefined' && DDZ.ComboType) ? DDZ.ComboType.PASS : 0;

  var SEAT_NAMES = ['你', '电脑A', '电脑B'];

  // ---------- 小工具 ----------

  function zeros15() {
    var a = [];
    for (var i = 0; i < RANKS; i++) a.push(0);
    return a;
  }

  function sumCounts(counts) {
    var s = 0;
    for (var i = 0; i < counts.length; i++) s += counts[i];
    return s;
  }

  function sameCounts(a, b) {
    for (var i = 0; i < RANKS; i++) if (a[i] !== b[i]) return false;
    return true;
  }

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  // 点数索引 → 牌面文字（只用 RANK_VALUES，不另建映射，避免和引擎漂移）
  function rankLabel(r) {
    var v = DDZ.RANK_VALUES[r];
    if (v <= 10) return String(v);
    if (v === 11) return 'J';
    if (v === 12) return 'Q';
    if (v === 13) return 'K';
    if (v === 14) return 'A';
    if (v === 15) return '2';
    if (v === 16) return '小王';
    return '大王';
  }

  function isJoker(r) { return r >= 13; }

  // 画一组牌（桌面 / 底牌 / 历史共用）。counts 是长度 15 的计数数组。
  function renderCardsInto(container, counts, extraCls) {
    for (var r = 0; r < RANKS; r++) {
      var n = counts[r];
      for (var i = 0; i < n; i++) {
        var cls = 'card' + (extraCls ? ' ' + extraCls : '') + (isJoker(r) ? ' joker' : '');
        container.appendChild(el('div', cls, rankLabel(r)));
      }
    }
  }

  // ---------- DOM 引用 ----------

  var els = {};

  function grabEls() {
    els.turnText = document.getElementById('turnText');
    els.notice = document.getElementById('notice');
    els.btnRestart = document.getElementById('btnRestart');
    els.btnRestart2 = document.getElementById('btnRestart2');
    els.seat = { 1: document.getElementById('seat1'), 2: document.getElementById('seat2') };
    els.seatCount = {};
    els.seatBadge = {};
    els.seatBacks = {};
    for (var p = 1; p <= 2; p++) {
      els.seatCount[p] = document.querySelector('.seat-count[data-count="' + p + '"]');
      els.seatBadge[p] = document.querySelector('.role-badge[data-role="' + p + '"]');
      els.seatBacks[p] = document.querySelector('.seat-backs[data-backs="' + p + '"]');
    }
    els.humanArea = document.getElementById('humanArea');
    els.humanRole = document.querySelector('.role-badge[data-role="0"]');
    els.humanCount = document.getElementById('humanCount');
    els.bottomCards = document.getElementById('bottomCards');
    els.lastPlay = document.getElementById('lastPlay');
    els.humanHand = document.getElementById('humanHand');
    els.btnPlay = document.getElementById('btnPlay');
    els.btnPass = document.getElementById('btnPass');
    els.historyList = document.getElementById('historyList');
    els.result = document.getElementById('result');
    els.resultText = document.getElementById('resultText');
    els.toast = document.getElementById('toast');
  }

  // ---------- 运行时状态 ----------

  var game = null;
  var net = null;
  var agents = { 1: null, 2: null };   // 1/2 号位各一个 AI；0 号位是人类，不需要 agent
  var modelReady = false;
  var busy = false;                   // AI 思考/延时中，锁住人类输入
  var token = 0;                      // 重开局令牌：作废在途的 AI 定时器
  var selectedKeys = {};              // 人类已选单张牌的 key → true
  var selected = zeros15();           // 人类已选牌的计数数组（出牌合法性靠它比对）
  var cardEls = {};                   // 卡片 key → 元素，避免整块重建
  var handSig = null;                 // 当前人类手牌指纹，用于判断是否需要重建
  var historyShown = 0;               // 已渲染进历史区的条数（增量追加）
  var legalCache = null;              // 人类回合内缓存 legal()，避免每次点牌都重算
  var backsSig = { 1: -1, 2: -1 };    // AI 背面数量变化时才重建
  var toastTimer = null;

  // ---------- 出牌合法性 ----------

  function getLegal() {
    if (!game) return [];
    if (!legalCache) legalCache = game.legal();
    return legalCache;
  }

  // 找 legal 里 counts 与所选完全一致的动作（逐位比较）
  function findMatchingAction(counts) {
    var legal = getLegal();
    for (var i = 0; i < legal.length; i++) {
      if (sameCounts(legal[i][0], counts)) return legal[i];
    }
    return null;
  }

  function passAction() {
    var legal = getLegal();
    for (var i = 0; i < legal.length; i++) {
      if (legal[i][1][0] === PASS) return legal[i];
    }
    return null;
  }

  function canHumanAct() {
    return !!game && modelReady && !busy && !game.isOver() && game.currentPlayer() === 0;
  }

  // ---------- 落子 ----------

  // 两个 AI 都必须记录每一手公开动作（含 PASS）；必须在 step 之前，否则漏看刚发生的一手。
  function observeAll(pid, counts, info, landlord) {
    if (agents[1]) agents[1].observe(pid, counts, info, landlord);
    if (agents[2]) agents[2].observe(pid, counts, info, landlord);
  }

  function applyAndAdvance(action) {
    var pid = game.currentPlayer();
    observeAll(pid, action[0], action[1], game.landlord);
    game.step(action);
    legalCache = null;                // 状态已变，回合内的 legal 缓存作废
  }

  // 主循环：谁该动就驱动谁；AI 用定时器拉开节奏，人类则交还控制权等待点击。
  function pump() {
    renderHumanHand();
    renderStatus();
    renderTable();
    appendHistory();

    if (!game || game.isOver()) { finish(); return; }

    var p = game.currentPlayer();
    if (p === 0) {                     // 人类回合：解锁输入，等点击
      busy = false;
      updateActionButtons();
      return;
    }

    busy = true;
    updateActionButtons();
    var agent = agents[p];
    if (!agent) return;                // 理论上到不了（座位只有 0/1/2）

    var action = agent.choose(game);
    var delay = 500 + Math.floor(Math.random() * 300);  // 500~800ms，让用户看清
    scheduleAiMove(token, p, action, delay);
  }

  function scheduleAiMove(tk, p, action, delay) {
    setTimeout(function () {
      if (tk !== token) return;        // 期间重开过局，作废
      if (!game || game.isOver()) return;
      if (game.currentPlayer() !== p) return;
      applyAndAdvance(action);
      pump();
    }, delay);
  }

  // ---------- 人类交互 ----------

  function onCardClick(ev) {
    if (!canHumanAct()) return;        // AI 回合 / 已结束时不响应
    var card = ev.currentTarget;
    var key = card.getAttribute('data-key');
    var r = parseInt(card.getAttribute('data-rank'), 10);
    if (selectedKeys[key]) {
      delete selectedKeys[key];
      selected[r] -= 1;
      card.classList.remove('selected');
    } else {
      selectedKeys[key] = true;
      selected[r] += 1;
      card.classList.add('selected');
    }
    updateActionButtons();
  }

  function onPlayClick() {
    if (!canHumanAct()) return;
    var action = findMatchingAction(selected);
    if (!action || action[1][0] === PASS) {   // 只有与 legal 完全一致才允许出牌
      showToast('这手牌不合法');
      return;
    }
    submitHumanMove(action);
  }

  function onPassClick() {
    if (!canHumanAct()) return;
    var a = passAction();
    if (!a) return;
    submitHumanMove(a);
  }

  function submitHumanMove(action) {
    busy = true;
    selectedKeys = {};
    selected = zeros15();
    clearSelectionUI();
    updateActionButtons();
    applyAndAdvance(action);
    pump();
  }

  function clearSelectionUI() {
    for (var key in cardEls) {
      if (Object.prototype.hasOwnProperty.call(cardEls, key)) cardEls[key].classList.remove('selected');
    }
  }

  function onRestart() {
    if (!modelReady) return;
    newGame();
  }

  // ---------- 渲染 ----------

  function renderHumanHand() {
    if (!game) return;
    var h = game.hands[0];
    var sig = h.join(',');
    if (sig === handSig) return;       // 手牌没变，绝不重建（防闪）
    handSig = sig;

    clear(els.humanHand);
    cardEls = {};
    selectedKeys = {};
    selected = zeros15();
    for (var r = 0; r < RANKS; r++) {
      for (var i = 0; i < h[r]; i++) {
        var key = r + '_' + i;
        var c = el('div', 'card in-hand' + (isJoker(r) ? ' joker' : ''), rankLabel(r));
        c.setAttribute('data-key', key);
        c.setAttribute('data-rank', String(r));
        c.addEventListener('click', onCardClick);
        cardEls[key] = c;
        els.humanHand.appendChild(c);
      }
    }
  }

  function renderBacks(p, n) {
    var box = els.seatBacks[p];
    if (backsSig[p] === n) return;
    backsSig[p] = n;
    clear(box);
    var show = Math.min(n, 8);         // 只画少量背面示意，数量看文字
    for (var i = 0; i < show; i++) box.appendChild(el('div', 'back'));
  }

  function updateSeats() {
    for (var p = 1; p <= 2; p++) {
      var n = sumCounts(game.hands[p]);
      els.seatCount[p].textContent = n + ' 张';
      renderBacks(p, n);
      var isL = game.landlord === p;
      var badge = els.seatBadge[p];
      badge.textContent = isL ? '地主' : '农民';
      if (isL) badge.classList.add('landlord'); else badge.classList.remove('landlord');
      if (!game.isOver() && game.currentPlayer() === p) els.seat[p].classList.add('active');
      else els.seat[p].classList.remove('active');
    }
    var hn = sumCounts(game.hands[0]);
    els.humanCount.textContent = hn + ' 张';
    var hL = game.landlord === 0;
    els.humanRole.textContent = hL ? '地主' : '农民';
    if (hL) els.humanRole.classList.add('landlord'); else els.humanRole.classList.remove('landlord');
    if (!game.isOver() && game.currentPlayer() === 0) els.humanArea.classList.add('active');
    else els.humanArea.classList.remove('active');
  }

  function renderStatus() {
    if (!game) { els.turnText.textContent = ''; return; }
    updateSeats();
    if (game.isOver()) { els.turnText.textContent = '本局结束'; return; }
    var p = game.currentPlayer();
    els.turnText.textContent = (p === 0 ? '轮到你出牌' : '轮到 ' + SEAT_NAMES[p]);
  }

  function lastPlayCounts() {
    // last_move 只有 (类型,主点数,长度)，想还原牌面必须回流水里翻出原样 counts
    var h = game.history;
    for (var i = h.length - 1; i >= 0; i--) {
      if (sumCounts(h[i][1]) > 0) return h[i][1];
    }
    return zeros15();
  }

  function renderTable() {
    if (!game) return;
    clear(els.bottomCards);
    els.bottomCards.appendChild(el('span', 'bottom-label', '底牌'));
    renderCardsInto(els.bottomCards, game.bottom, 'mini');

    clear(els.lastPlay);
    if (game.last_move === null || game.last_move === undefined) {
      els.lastPlay.appendChild(el('div', 'hint', '新一轮，请领出'));
      return;
    }
    els.lastPlay.appendChild(el('div', 'last-label', SEAT_NAMES[game.last_player] + ' 出牌'));
    var cr = el('div', 'last-cards');
    renderCardsInto(cr, lastPlayCounts(), 'mini');
    els.lastPlay.appendChild(cr);
  }

  function appendHistory() {
    var h = game.history;
    if (historyShown > h.length) {     // 重开过局，从头渲染
      historyShown = 0;
      clear(els.historyList);
    }
    for (var i = historyShown; i < h.length; i++) {
      var pid = h[i][0], counts = h[i][1];
      var row = el('div', 'hist-row');
      row.appendChild(el('span', 'hist-who', SEAT_NAMES[pid]));
      if (sumCounts(counts) === 0) {
        row.appendChild(el('span', 'hist-move pass', '不出'));
      } else {
        var cr = el('span', 'hist-cards');
        renderCardsInto(cr, counts, '');
        row.appendChild(cr);
      }
      els.historyList.appendChild(row);
      historyShown++;
    }
    els.historyList.scrollTop = els.historyList.scrollHeight;
  }

  function updateActionButtons() {
    var can = canHumanAct();

    var playOk = false;
    if (can) {
      var m = findMatchingAction(selected);
      playOk = !!m && m[1][0] !== PASS;          // 选中牌不合法 → 置灰
    }
    els.btnPlay.disabled = !playOk;

    // 只有能跟牌（last_move 非 null）且轮到自己时才给"不出"
    var canPass = can && game.last_move !== null && game.last_move !== undefined && !!passAction();
    if (canPass) els.btnPass.classList.remove('hidden');
    else els.btnPass.classList.add('hidden');
    els.btnPass.disabled = !canPass;
  }

  function finish() {
    busy = false;
    var w = game.winner();
    var landlordWin = (w === game.landlord);
    els.resultText.textContent = (landlordWin ? '地主胜' : '农民胜') + ' · ' + SEAT_NAMES[w] + ' 先出完';
    els.result.classList.remove('hidden');
    updateActionButtons();
  }

  function showToast(msg) {
    els.toast.textContent = msg;
    els.toast.classList.remove('hidden');
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { els.toast.classList.add('hidden'); }, 1200);
  }

  function showFatal(msg) {
    els.notice.textContent = msg;
    els.notice.classList.remove('hidden');
    els.btnPlay.disabled = true;
    els.btnPass.classList.add('hidden');
    els.btnPass.disabled = true;
    els.turnText.textContent = '';
  }

  // ---------- 开局 ----------

  function newGame() {
    token++;                          // 作废在途 AI 定时器
    busy = true;
    legalCache = null;
    handSig = null;
    historyShown = 0;
    backsSig = { 1: -1, 2: -1 };
    selectedKeys = {};
    selected = zeros15();
    cardEls = {};

    clear(els.historyList);
    clear(els.humanHand);
    clear(els.bottomCards);
    clear(els.lastPlay);
    els.result.classList.add('hidden');
    els.notice.classList.add('hidden');
    els.toast.classList.add('hidden');

    game = new DDZ.Game();            // 不传 seed → 随机发牌
    agents[1] = new DDZLite.LiteLSTMAgent(net, { epsilon: 0, seed: 1 });
    agents[2] = new DDZLite.LiteLSTMAgent(net, { epsilon: 0, seed: 2 });
    pump();
  }

  function init() {
    grabEls();
    els.btnRestart.addEventListener('click', onRestart);
    els.btnRestart2.addEventListener('click', onRestart);
    els.btnPlay.addEventListener('click', onPlayClick);
    els.btnPass.addEventListener('click', onPassClick);

    if (typeof DDZ === 'undefined' || typeof DDZLite === 'undefined' || typeof DDZEnc === 'undefined') {
      showFatal('引擎脚本未加载完整（需要 engine.js / encoding_v2.js / lite_net_v2.js）。');
      return;
    }
    // 权重文件可能还没生成：优雅提示而不是写死报错
    if (typeof DDZWeights === 'undefined' || !DDZWeights) {
      showFatal('模型文件缺失：js/weights_v22.js 未找到，AI 无法行动。请先导出权重再运行。');
      return;
    }
    try {
      net = new DDZLite.LiteLSTMNet(DDZWeights);   // net 无状态，两个 agent 共享即可
      modelReady = true;
    } catch (e) {
      showFatal('模型加载失败：' + (e && e.message ? e.message : e));
      return;
    }
    newGame();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
