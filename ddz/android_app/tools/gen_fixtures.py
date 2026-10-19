"""用真实 Python 引擎生成跨语言自校验夹具（测试脚本，不属于引擎本体）。

在 ddz/android_app/ 目录下运行（或直接给绝对路径）：
    python tools/gen_fixtures.py
产出：
    tools/fixtures/legal_moves.json —— (hand, last_move) → legal_moves 完整规范化结果
    tools/fixtures/games.json       —— 固定 seed 的随机整局轨迹 + winner/payoffs

设计：本脚本只"读取"Python 引擎并序列化其结果，绝不修改 ddz/ 下任何已有 .py 文件。
点数索引：0:3 1:4 2:5 3:6 4:7 5:8 6:9 7:10 8:J 9:Q 10:K 11:A 12:2 13:小王 14:大王
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ANDROID_APP = os.path.dirname(HERE)
DDZ_ROOT = os.path.dirname(ANDROID_APP)
FIXTURE_DIR = os.path.join(HERE, "fixtures")

if DDZ_ROOT not in sys.path:
    sys.path.insert(0, DDZ_ROOT)

from env.card_type import ComboType, legal_moves  # noqa: E402
from env.cards import counts_from_cards  # noqa: E402
from env.game import Game  # noqa: E402

N_LEGAL_FIXTURES = 2200   # 随机手牌夹具（≥2000）
N_GAMES = 320             # 随机整局（≥300）
LEGAL_SEED = 20241016
GAME_SEED = 777


# ---------------- legal_moves 夹具 ----------------

def rand_hand(rng):
    """生成有代表性分布的随机手牌（长度 15 计数数组）。"""
    counts = [0] * 15
    # 每个点数随机 0~4 张；王 0~1 张
    for r in range(13):
        counts[r] = rng.choice([0, 0, 1, 1, 2, 2, 3, 3, 4])
    counts[13] = rng.choice([0, 0, 0, 1])
    counts[14] = rng.choice([0, 0, 0, 1])

    # 一半概率叠加一个"特征图案"，覆盖炸弹/飞机/顺子/连对/双王等边界
    if rng.random() < 0.55:
        f = rng.randrange(6)
        if f == 0:                                   # 双王
            counts[13] = 1
            counts[14] = 1
        elif f == 1:                                 # 炸弹
            q = rng.randrange(13)
            counts[q] = 4
        elif f == 2:                                 # 连续三张（飞机机体）
            s = rng.randrange(0, 8)
            for k in range(rng.randint(2, 3)):
                counts[s + k] = 3
        elif f == 3:                                 # 顺子图案
            s = rng.randrange(0, 8)
            for k in range(rng.randint(5, 8)):
                if s + k <= 11:
                    counts[s + k] = max(counts[s + k], 1)
        elif f == 4:                                 # 四张 + 对子链
            q = rng.randrange(13)
            counts[q] = 4
            s = rng.randrange(0, 9)
            for k in range(rng.randint(2, 3)):
                counts[s + k] = max(counts[s + k], 2)
        else:                                        # 双王 + 连三张
            counts[13] = 1
            counts[14] = 1
            s = rng.randrange(0, 10)
            for k in range(rng.randint(3, 5)):
                counts[s + k] = max(counts[s + k], 3)

    for r in range(13):
        counts[r] = min(counts[r], 4)
    counts[13] = min(counts[13], 1)
    counts[14] = min(counts[14], 1)

    # 总量限制在 ≤ 20 张
    while sum(counts) > 20:
        r = rng.randrange(15)
        if counts[r]:
            counts[r] -= 1
    if sum(counts) == 0:
        counts[rng.randrange(15)] = 1
    return counts


def _last_move_pool():
    """覆盖全部 ComboType 与常见长度参数的候选 last_move 池。"""
    pool = []
    for main in range(3, 18):
        pool.append([ComboType.SINGLE, main, 1])
    for main in range(3, 16):
        pool.append([ComboType.PAIR, main, 1])
        pool.append([ComboType.TRIPLE, main, 1])
        pool.append([ComboType.TRIPLE_ONE, main, 1])
        pool.append([ComboType.TRIPLE_PAIR, main, 1])
        pool.append([ComboType.BOMB, main, 1])
        pool.append([ComboType.FOUR_TWO, main, 1])
        pool.append([ComboType.FOUR_TWO, main, 2])
    # 顺子：长度 5~12，最大到 A(14)
    for length in range(5, 13):
        for start in range(0, 12 - length + 1):
            main = start + length + 2          # RANK_VALUES[start+length-1] = 索引+3
            if main <= 14:
                pool.append([ComboType.STRAIGHT, main, length])
    # 连对：长度 3~10
    for length in range(3, 11):
        for start in range(0, 12 - length + 1):
            main = start + length + 2
            if main <= 14:
                pool.append([ComboType.PAIR_STRAIGHT, main, length])
    # 飞机及带翅膀：机体组数 2~4
    for length in range(2, 5):
        for start in range(0, 12 - length + 1):
            main = start + length + 2
            if main <= 14:
                pool.append([ComboType.PLANE, main, length])
                pool.append([ComboType.PLANE_SINGLE, main, length])
                pool.append([ComboType.PLANE_PAIR, main, length])
    pool.append([ComboType.ROCKET, 17, 1])
    return pool


def edge_cases():
    """针对验收边界手工构造的 (hand, last_move) 用例。"""
    cases = []

    def add(spec, last):
        counts = [0] * 15
        for r, k in spec.items():
            counts[r] = k
        cases.append((counts, last))

    # 王炸
    add({13: 1, 14: 1}, None)
    add({13: 1, 14: 1}, [ComboType.BOMB, 15, 1])
    add({0: 1, 13: 1, 14: 1}, [ComboType.SINGLE, 15, 1])
    # 四带二：两单可同点 / 两对必须不同点
    add({0: 4, 1: 2}, None)
    add({0: 4, 1: 1, 5: 1}, None)
    add({0: 4, 13: 1, 14: 1}, None)
    add({0: 4, 1: 2, 2: 2}, None)
    add({0: 4, 1: 2, 2: 2, 6: 1}, [ComboType.FOUR_TWO, 3, 2])
    add({0: 4, 1: 4}, None)                     # 3333+4444 不是四带二
    add({0: 4, 1: 2}, [ComboType.FOUR_TWO, 3, 2])  # 长度参数不同不可压
    add({0: 4, 1: 1}, None)                     # 4+1 非法
    # 飞机歧义 333444555
    add({0: 3, 1: 3, 2: 3, 10: 1}, None)
    add({0: 3, 1: 3, 2: 3}, [ComboType.PLANE, 5, 2])
    add({0: 3, 1: 3, 2: 3}, [ComboType.PLANE, 7, 3])
    add({0: 3, 1: 3, 2: 3, 3: 3}, None)
    # 三带一 / 三带对 翅膀宽松（含 2、双王）
    add({0: 3, 12: 1, 13: 1}, None)
    add({0: 3, 13: 1, 14: 1}, None)
    add({0: 3, 12: 2}, None)
    add({0: 3, 12: 2, 13: 1, 14: 1}, [ComboType.TRIPLE_PAIR, 3, 1])
    # 飞机翅膀含 2 / 双王
    add({0: 3, 1: 3, 13: 1, 14: 1}, None)
    add({0: 3, 1: 3, 2: 2, 12: 2}, None)
    add({0: 3, 1: 3, 12: 1, 13: 1, 14: 1}, [ComboType.PLANE_SINGLE, 4, 2])
    # 顺子/连对/飞机不含 2 和王
    add({r: 1 for r in range(13)}, None)
    add({r: 1 for r in range(7, 13)}, [ComboType.STRAIGHT, 7, 5])
    add({r: 2 for r in range(4)}, None)
    add({0: 2, 1: 2, 12: 2, 13: 1, 14: 1}, None)
    # PASS：新一轮领出必须出牌；有上家牌才可 PASS
    add({5: 1}, None)
    add({5: 1}, [ComboType.SINGLE, 3, 1])
    add({0: 4}, [ComboType.BOMB, 15, 1])
    add({13: 1, 14: 1}, [ComboType.ROCKET, 17, 1])
    # 炸弹 / 王炸 层级
    add({12: 4}, [ComboType.PAIR, 15, 1])
    add({12: 4, 13: 1, 14: 1}, [ComboType.PAIR, 15, 1])
    return cases


def gen_legal_fixtures():
    rng = random.Random(LEGAL_SEED)
    pool = _last_move_pool()
    fixtures = []

    for counts, last in edge_cases():
        moves = legal_moves(counts, last)
        fixtures.append({
            "hand": list(counts),
            "last_move": None if last is None else [int(last[0]), int(last[1]), int(last[2])],
            "legal": [[list(c), [int(i[0]), int(i[1]), int(i[2])]] for c, i in moves],
        })

    for _ in range(N_LEGAL_FIXTURES):
        counts = rand_hand(rng)
        last = None if rng.random() < 0.35 else rng.choice(pool)
        moves = legal_moves(counts, last)
        fixtures.append({
            "hand": list(counts),
            "last_move": None if last is None else [int(last[0]), int(last[1]), int(last[2])],
            "legal": [[list(c), [int(i[0]), int(i[1]), int(i[2])]] for c, i in moves],
        })

    return fixtures


# ---------------- 整局轨迹夹具 ----------------

def gen_games():
    choice_rng = random.Random(GAME_SEED)
    games = []
    for idx in range(N_GAMES):
        seed = 1000 + idx
        game = Game(seed=seed)
        start = {
            "landlord": int(game.landlord),
            "bottom": list(game.bottom),
            "hands": [list(h) for h in game.hands],
        }
        actions = []
        guard = 0
        while not game.is_over():
            guard += 1
            if guard > 500:
                raise RuntimeError("game did not terminate")
            player = int(game.current_player())
            legal = game.legal()
            action = legal[choice_rng.randrange(len(legal))]
            counts, info = action
            actions.append({
                "player": player,
                "counts": list(counts),
                "info": [int(info[0]), int(info[1]), int(info[2])],
                "n_legal": len(legal),
            })
            game.step(action)
        games.append({
            "seed": seed,
            "start": start,
            "actions": actions,
            "winner": int(game.winner()),
            "payoffs": [int(x) for x in game.payoffs()],
        })
    return games


def main():
    os.makedirs(FIXTURE_DIR, exist_ok=True)
    legal = gen_legal_fixtures()
    games = gen_games()

    legal_path = os.path.join(FIXTURE_DIR, "legal_moves.json")
    games_path = os.path.join(FIXTURE_DIR, "games.json")
    with open(legal_path, "w", encoding="utf-8") as f:
        json.dump(legal, f, ensure_ascii=False)
    with open(games_path, "w", encoding="utf-8") as f:
        json.dump(games, f, ensure_ascii=False)

    total_steps = sum(len(g["actions"]) for g in games)
    print("legal fixtures : %d  -> %s" % (len(legal), legal_path))
    print("games          : %d (steps=%d) -> %s" % (len(games), total_steps, games_path))


if __name__ == "__main__":
    main()
