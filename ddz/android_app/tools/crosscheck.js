/*
 * 跨语言自校验：用浏览器版 engine.js 重算 Python 生成的全部夹具并逐项比对。
 *
 * 运行（在 ddz/android_app/ 目录下）：
 *     python tools/gen_fixtures.py && node tools/crosscheck.js
 *
 * 校验内容：
 *   1) legal_moves：数量、每项 counts 与 info 与 Python 完全一致（顺序无关）。
 *   2) 整局轨迹：每一步的玩家、合法动作数、所选动作 counts/info 一致；
 *      最终 winner 与 payoffs 一致。
 * 任何不一致都会打印最小可复现用例（hand / last_move / 期望 vs 实际）。
 */
'use strict';

const fs = require('fs');
const path = require('path');

const FIXTURE_DIR = path.join(__dirname, 'fixtures');
const ENGINE_PATH = path.join(__dirname, '..', 'assets', 'js', 'engine.js');

const loaded = require(ENGINE_PATH);
const DDZ = loaded && loaded.DDZ ? loaded.DDZ : loaded;
if (!DDZ || typeof DDZ.legalMoves !== 'function' || typeof DDZ.Game !== 'function') {
  console.error('无法加载 engine.js 的 DDZ 导出');
  process.exit(2);
}

const moveKey = (counts, info) => counts.join(',') + '|' + info.join(',');
const countsKey = (counts) => counts.join(',');

let failures = 0;
const failSamples = [];

function fail(msg, sample) {
  failures += 1;
  if (failSamples.length < 20) failSamples.push({ msg, sample });
}

// ---------------- 1) legal_moves 夹具 ----------------

function checkLegalFixtures() {
  const file = path.join(FIXTURE_DIR, 'legal_moves.json');
  const fixtures = JSON.parse(fs.readFileSync(file, 'utf8'));
  let passed = 0;

  fixtures.forEach((fx, idx) => {
    const actual = DDZ.legalMoves(fx.hand, fx.last_move);
    const expected = fx.legal.map((m) => moveKey(m[0], m[1]));
    const got = actual.map((m) => moveKey(m[0], m[1]));

    const expSet = new Set(expected);
    const gotSet = new Set(got);
    const missing = expected.filter((k) => !gotSet.has(k));
    const extra = got.filter((k) => !expSet.has(k));

    if (expected.length !== got.length || missing.length || extra.length) {
      fail('legal_moves 不一致 (fixture #' + idx + ')', {
        hand: fx.hand,
        last_move: fx.last_move,
        expected_count: expected.length,
        actual_count: got.length,
        missing,
        extra,
      });
    } else {
      passed += 1;
    }
  });

  return { total: fixtures.length, passed };
}

// ---------------- 2) 整局轨迹夹具 ----------------

function checkGames() {
  const file = path.join(FIXTURE_DIR, 'games.json');
  const games = JSON.parse(fs.readFileSync(file, 'utf8'));
  let passedGames = 0;
  let totalSteps = 0;
  let passedSteps = 0;

  games.forEach((gm, gidx) => {
    totalSteps += gm.actions.length;
    const g = new DDZ.Game({
      deal: {
        landlord: gm.start.landlord,
        bottom: gm.start.bottom,
        hands: gm.start.hands,
      },
    });

    let ok = true;
    for (let s = 0; s < gm.actions.length; s++) {
      const act = gm.actions[s];
      if (g.currentPlayer() !== act.player) {
        fail('轨迹当前玩家不一致 (game #' + gidx + ' step ' + s + ')', {
          expected_player: act.player,
          actual_player: g.currentPlayer(),
        });
        ok = false;
        break;
      }
      const legal = g.legal();
      if (legal.length !== act.n_legal) {
        fail('轨迹合法动作数不一致 (game #' + gidx + ' step ' + s + ')', {
          player: act.player,
          hand: g.hands[act.player].slice(),
          last_move: g.last_move,
          expected_n: act.n_legal,
          actual_n: legal.length,
        });
        ok = false;
        break;
      }
      const ck = countsKey(act.counts);
      let chosen = null;
      for (const mv of legal) {
        if (countsKey(mv[0]) === ck) { chosen = mv; break; }
      }
      if (!chosen) {
        fail('轨迹动作在 JS legal 中缺失 (game #' + gidx + ' step ' + s + ')', {
          player: act.player,
          hand: g.hands[act.player].slice(),
          last_move: g.last_move,
          action_counts: act.counts,
          action_info: act.info,
        });
        ok = false;
        break;
      }
      if (chosen[1].join(',') !== act.info.join(',')) {
        fail('轨迹动作 info 不一致 (game #' + gidx + ' step ' + s + ')', {
          counts: act.counts,
          expected_info: act.info,
          actual_info: chosen[1],
        });
        ok = false;
        break;
      }
      g.step(chosen);
      passedSteps += 1;
      if (g.isOver()) break;
    }

    if (ok) {
      if (!g.isOver()) {
        fail('轨迹结束时 JS 未判结束 (game #' + gidx + ')', { winner: g.winner() });
        ok = false;
      } else if (g.winner() !== gm.winner) {
        fail('winner 不一致 (game #' + gidx + ')', {
          expected: gm.winner, actual: g.winner(),
        });
        ok = false;
      } else if (JSON.stringify(g.payoffs()) !== JSON.stringify(gm.payoffs)) {
        fail('payoffs 不一致 (game #' + gidx + ')', {
          expected: gm.payoffs, actual: g.payoffs(),
        });
        ok = false;
      }
    }
    if (ok) passedGames += 1;
  });

  return { total: games.length, passed: passedGames, totalSteps, passedSteps };
}

// ---------------- 主流程 ----------------

const legal = checkLegalFixtures();
const games = checkGames();

console.log('=== DDZ 跨语言自校验 ===');
console.log('legal_moves 夹具 : ' + legal.passed + ' / ' + legal.total + ' 通过');
console.log('整局轨迹        : ' + games.passed + ' / ' + games.total + ' 局通过'
  + '（步数 ' + games.passedSteps + ' / ' + games.totalSteps + '）');

if (failures) {
  console.log('\n发现 ' + failures + ' 处不一致，以下是部分最小可复现用例：');
  for (const f of failSamples) {
    console.log('- ' + f.msg + '\n  ' + JSON.stringify(f.sample));
  }
  process.exit(1);
} else {
  console.log('\n全部通过：Python 引擎与 engine.js 语义一致。');
}
