"""人机对战 —— 坐下来跟模型打牌，用来"检验它的水平"（终端版）。

为什么需要它：
    自动化评估（run_eval.py）只吐一个数字，看不出模型"错在哪"。人坐下来打几局，
    能暴露三类东西：① 牌感（该留该拆、拆哪张）② 关键局面的选择 ③ 系统性怪癖。
    所以这是**定性**诊断工具。要做统计量请用 run_eval.py —— 人打几十局根本不够，
    噪声比信号还大。

三个设计取舍：
    1) 不让玩家打字面：顺子/连对/飞机的文本写法太容易错（"1010JQK" 到底什么意思）。
       改成把 game.legal() 的结果编号列出，玩家输编号。副作用是能直接看到
       "模型眼里的合法动作空间"，本身就有诊断价值。
    2) 模型出牌时可以打印它的候选打分（--show-q）—— 这是最有诊断价值的部分：
       不只知道它选了什么，还知道它把哪些选择排在后面、差距多大。
    3) 输入来源做成可注入的（ask 参数），这样测试能脚本化驱动一整局，
       不需要真的敲键盘。

跑法（在 ddz/ 目录下）：
    python export_npz_v2.py         # 先导权重：ckpt/qnet_v2.pt → ckpt/qnet_v2.npz（每次训练后都要导）
    python play.py                  # 人坐 0 号位，对手用内置权重
    python play.py 3                # 连打 3 局，最后给累计战绩
    python play.py --show-q         # 打印模型每步的候选打分（强烈建议开着看）
    python play.py --random         # 对手换成纯随机 —— 热身/对照组
    python play.py --seat 1 --ckpt ckpt/qnet_v2.npz

为什么用 numpy 权重（.npz）而不是直接读 ckpt/qnet_v2.pt：
    这样这个工具完全不依赖 PyTorch，能打包成几十 MB 的 exe 发出去。
    带 torch 的话成品会有 1~2 GB —— 你的 torch 是 CUDA 版，光它自己就 4.2 GB。
    数值上跟 torch 版**完全一致**，有 tests/test_lite_net_v2.py 盯着。

v2 与 v1 的差别（只影响这一层，玩法/界面完全没动）：
    模型的"记忆"来自 LSTM 读整局公共动作历史，所以每个 AI 座位都要有人把
    **每一手**（包括你出的牌）告诉它 —— 这就是下面 _observe_all 那三行的作用。
    v1 的固定窗口编码里没有这个需求。

打包成 exe（在 ddz/ 目录下，产物在 dist/DDZPlay.exe）：
    python -m PyInstaller --onefile --name DDZPlay --add-data "ckpt/qnet_v2.npz;ckpt" --noconfirm play.py
"""
import os
import sys

from agents.random_agent import RandomAgent
from encoding import ACTION_DIM
from env.card_type import ComboType
from env.cards import RANK_NAMES
from env.game import Game
from lite_net_v2 import LiteLSTMAgent, LiteLSTMNet

MAX_STEPS = 400                     # 保险丝：正常一局几十手，超过必然是 bug


def resource_path(*parts):
    """定位"随程序一起分发"的资源（比如内置的权重文件）。

    打包成 exe 后，资源被解到 sys._MEIPASS 这个临时目录；平时跑源码，则在本文件旁边。
    两种情况下都拿到绝对路径，所以打包后的 exe 不管被放在哪、从哪个目录启动，
    都能找到自己的权重；平时也不非得 cd 到 ddz/ 下才能跑。
    """
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, *parts)


DEFAULT_CKPT = resource_path("ckpt", "qnet_v2.npz")

TYPE_NAMES = {
    ComboType.PASS: "不要",
    ComboType.SINGLE: "单张",
    ComboType.PAIR: "对子",
    ComboType.TRIPLE: "三张",
    ComboType.TRIPLE_ONE: "三带一",
    ComboType.TRIPLE_PAIR: "三带对",
    ComboType.STRAIGHT: "顺子",
    ComboType.PAIR_STRAIGHT: "连对",
    ComboType.PLANE: "飞机",
    ComboType.PLANE_SINGLE: "飞机带单",
    ComboType.PLANE_PAIR: "飞机带对",
    ComboType.FOUR_TWO: "四带二",
    ComboType.BOMB: "炸弹",
    ComboType.ROCKET: "王炸",
}


# ---------- 显示 ----------

def fmt_cards(counts):
    """计数数组 → 牌面文本，按点数升序。如 [0,0,3,0...] → '5 5 5'。

    只写点数不写花色：斗地主不看花色，写花色只是噪音。
    """
    return " ".join(RANK_NAMES[r] for r, n in enumerate(counts) for _ in range(n))


def fmt_move(counts, info):
    """一个动作 → 人看的文本。如 (三带一) → '三带一 6 6 6 3'。"""
    if info[0] == ComboType.PASS:
        return "不要"
    return f"{TYPE_NAMES[info[0]]} {fmt_cards(counts)}".strip()


def seat_label(seat, human_seat):
    """座位在玩家眼里叫什么 —— 下家 = (人+1)%3，跟编码块 5 的约定一致。"""
    if seat == human_seat:
        return "你"
    return "下家" if seat == (human_seat + 1) % 3 else "上家"


def fmt_state(game, human_seat):
    """把当前局面画成人看的一屏。

    信息全部是"该玩家能看到的东西"：自己手牌、底牌（公开）、各家剩几张、桌上那手牌。
    """
    down = (human_seat + 1) % 3
    up = (human_seat + 2) % 3
    if game.landlord == human_seat:
        role = "你"
    elif game.landlord == down:
        role = "下家"
    else:
        role = "上家"
    # 注意 hands 是长度 15 的"点数计数数组"，张数要 sum 而不是 len
    left = " + ".join(f"{seat_label(s, human_seat)} {sum(game.hands[s])} 张"
                      for s in (human_seat, down, up))
    lines = [
        f"地主：{role}   剩牌：{left}",
        f"底牌：{fmt_cards(game.bottom)}",
        f"你的手牌（{sum(game.hands[human_seat])} 张）：{fmt_cards(game.hands[human_seat])}",
    ]
    if game.last_move is None:
        lines.append("桌面上：空 —— 由你领出，必须出牌（不能不要）")
    else:
        lines.append(f"桌面上：{seat_label(game.last_player, human_seat)} 出了 "
                     f"{fmt_move(_last_counts(game), game.last_move)}")
    return "\n".join(lines)


def _last_counts(game):
    """牌桌上那手牌的具体牌面。last_move 只存 (类型, 主点数, 长度)，牌面得从流水里取。"""
    for player, counts in reversed(game.history):
        if any(counts):
            return counts
    return [0] * len(RANK_NAMES)


# ---------- 交互 ----------

def ask_move(game, ask=input, out=print):
    """把当前所有合法动作编号列出让人选，返回选中的 (counts, info)；输入 q 返回 None。

    编号方案而不是打字面，就是为了不让人在"顺子的写法"上翻车 ——
    而且列表本身就是信息：你一眼能看到这局能出哪些牌、模型也只能在这些里选。
    """
    actions = game.legal()
    while True:
        out("")
        lead = "本轮领出（必须出牌）" if game.last_move is None else "跟牌（可以不要）"
        out(f"—— {lead}，可选动作 {len(actions)} 个 ——")
        for i, (counts, info) in enumerate(actions, 1):
            out(f"  [{i}] {fmt_move(counts, info)}")
        raw = ask("输入编号（直接回车重列，q 退出）: ").strip().lower()
        if raw == "q":
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(actions):
            return actions[int(raw) - 1]
        out(f"  ！'{raw}' 不是合法编号，请输入 1~{len(actions)}")


def _make_agent(net, opponent, seed):
    if opponent == "random" or net is None:
        return RandomAgent(seed=seed)
    return LiteLSTMAgent(net, epsilon=0.0, seed=seed)


def _observe_all(agents, pid, counts, info, landlord):
    """把刚发生的一手（含 PASS）告诉所有 AI 座位。

    v2 的模型要读整局公共动作历史，所以连"你出的牌"也得让它看到 ——
    少喂一手，它的记忆就和训练时不一样了（诊断出来的"水平"就不作数）。
    随机玩家没有 observe（不需要记忆），这里静默跳过。
    """
    for ag in agents.values():
        observe = getattr(ag, "observe", None)
        if observe is not None:
            observe(pid, counts, info, landlord)


def _model_move(game, seat, agent, show_q, out, human_seat):
    """模型出牌。

    决策必须走 agent.choose() —— 跟自博弈采集、评估完全同一条路径，
    否则"我看到的模型"就不是"被评估的模型"，诊断结论会失真。
    """
    actions = game.legal()
    chosen = agent.choose(game)
    if show_q and len(actions) > 1:
        qs = agent.score(agent.encode(game, seat), agent.memory(), actions)
        top = sorted(zip(actions, qs), key=lambda pair: pair[1], reverse=True)[:3]
        out("  " + seat_label(seat, human_seat) + "的候选前三：" +
            "  ".join(f"{fmt_move(c, i)} {q:+.3f}" for (c, i), q in top))
    out(f"  {seat_label(seat, human_seat)}：{fmt_move(*chosen)}")
    return chosen


def play_one(net, human_seat=0, opponent="model", seed=None,
             ask=input, out=print, show_q=False):
    """打一整局。返回结果字典（含 human_won / landlord / steps；中途退出时 finished=False）。"""
    game = Game(seed=seed)
    agents = {seat: _make_agent(net, opponent, seed if seed is None else seed + seat)
              for seat in range(3) if seat != human_seat}
    steps = 0
    while not game.is_over():
        p = game.current_player()
        if p == human_seat:
            out("")
            out("=" * 46)
            out(fmt_state(game, human_seat))
            action = ask_move(game, ask, out)
            if action is None:
                return {"finished": False, "human_seat": human_seat,
                        "landlord": game.landlord, "steps": steps}
        else:
            action = _model_move(game, p, agents[p], show_q, out, human_seat)
        counts, info = action
        _observe_all(agents, p, counts, info, game.landlord)    # 让所有 AI 记住这一手
        game.step(action)
        steps += 1
        if steps > MAX_STEPS:
            raise RuntimeError(f"一局打了 {steps} 步还没结束，必然有 bug")
    winner = game.winner()
    human_is_landlord = game.landlord == human_seat
    human_won = (winner == human_seat) if human_is_landlord else (winner != game.landlord)
    return {
        "finished": True,
        "winner": winner,
        "landlord": game.landlord,
        "human_seat": human_seat,
        "human_is_landlord": human_is_landlord,
        "human_won": human_won,
        "steps": steps,
    }


# ---------- 统计 ----------

def summarize(results):
    """按角色统计人机战绩。

    必须分角色：地主和农民的胜率基准差 30 多个百分点，混在一起看会被座位比例带偏。
    """
    stats = {
        "games": 0, "human_wins": 0,
        "as_landlord": {"games": 0, "wins": 0},
        "as_peasant": {"games": 0, "wins": 0},
    }
    for r in results:
        if not r or not r.get("finished"):
            continue
        key = "as_landlord" if r["human_is_landlord"] else "as_peasant"
        stats["games"] += 1
        stats["human_wins"] += int(r["human_won"])
        stats[key]["games"] += 1
        stats[key]["wins"] += int(r["human_won"])
    return stats


def fmt_summary(stats):
    def rate(w, g):
        return f"{w * 100 / g:.0f}%" if g else "—"
    return (
        f"共 {stats['games']} 局：你赢 {stats['human_wins']} 局（{rate(stats['human_wins'], stats['games'])}）\n"
        f"  当农民 {stats['as_peasant']['wins']}/{stats['as_peasant']['games']} 局"
        f"（{rate(stats['as_peasant']['wins'], stats['as_peasant']['games'])}）\n"
        f"  当地主 {stats['as_landlord']['wins']}/{stats['as_landlord']['games']} 局"
        f"（{rate(stats['as_landlord']['wins'], stats['as_landlord']['games'])}）"
    )


# ---------- 入口 ----------

def load_net(path):
    """加载 numpy 权重。找不到 / 格式不对 / 维度对不上就返回 None，由调用方决定怎么处理。

    这里必须把话说清楚，不能"悄悄换个对手接着跑" —— 否则你以为在跟训练过的模型打，
    得出的结论会全反。
    """
    if not os.path.exists(path):
        print(f"！找不到权重文件：{path}")
        print("   → 先把训练好的权重导出成 numpy 格式：python export_npz_v2.py")
        print("   → 或者用 --random 跟随机对手打（那个不需要权重）")
        return None

    try:
        net = LiteLSTMNet(path)
    except (KeyError, OSError, ValueError) as e:
        print(f"！权重文件读不了：{e}")
        print("   → 若这个 npz 是 v1（MLP）导出的，v2 的工具加载不了它："
              "要用 v2 训练出的权重重新导出 python export_npz_v2.py")
        return None

    # 维度自检：编码改过的话，旧权重会"能加载但全是错的"，这里把它拦下来。
    # v2 的输入 = 静态块（169 = v2.0 / 210 = v2.1 加了人类基本功特征）+ 记忆 H + 候选动作 90。
    expect_in = net.static_dim + net.hidden + ACTION_DIM
    w0 = net.head[0][0]
    got_in = w0.shape[1]
    if got_in != expect_in:
        print(f"！权重和当前编码对不上：权重输入 {got_in} 维，现在编码是 {expect_in} 维")
        print("   → 说明编码改过、模型还没按新编码训练过。要重新训练再导出。")
        return None

    print(f"已加载权重: {os.path.abspath(path)}")
    print(f"  网络形状 LSTM({net.frame_dim} → {net.hidden}) → 静态{net.static_dim} + 记忆{net.hidden}"
          f" + 动作{ACTION_DIM} → {' → '.join(str(w.shape[0]) for w, _ in net.head)}")
    return net


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="人机对战：检验模型水平的定性工具")
    ap.add_argument("games", nargs="?", type=int, default=1, help="打几局（默认 1）")
    ap.add_argument("--seat", type=int, default=0, choices=(0, 1, 2), help="你坐哪个座位")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT, help="numpy 权重路径（默认用内置权重）")
    ap.add_argument("--random", action="store_true", help="对手换成纯随机（对照组）")
    ap.add_argument("--show-q", action="store_true", help="打印模型每步的候选打分")
    ap.add_argument("--seed", type=int, default=None, help="固定牌局种子（复现某一局）")
    args = ap.parse_args(argv)

    net = None if args.random else load_net(args.ckpt)
    if not args.random and net is None:
        return 1                                    # 权重问题已经在 load_net 里说清楚了
    opponent = "random" if args.random else "model"

    print(f"你坐 {args.seat} 号位；对手：{'纯随机' if args.random else '模型'}。"
          f"出牌输编号，q 退出。\n")

    results = []
    for i in range(args.games):
        seed = None if args.seed is None else args.seed + i
        print(f"\n{'#' * 46}\n# 第 {i + 1} 局\n{'#' * 46}")
        try:
            result = play_one(net, human_seat=args.seat, opponent=opponent,
                              seed=seed, show_q=args.show_q)
        except (EOFError, KeyboardInterrupt):
            print("\n（已中断）")
            break
        if not result["finished"]:
            print("\n（本局未打完）")
            break
        results.append(result)
        print(f"\n本局结束：{seat_label(result['landlord'], args.seat)}当地主，"
              f"{'你赢' if result['human_won'] else '模型方赢'}（{result['steps']} 手）")

    if results:
        print("\n" + "=" * 46)
        print(fmt_summary(summarize(results)))
        print("\n人打几十局不足以当统计结论，只能定性看：模型哪类局面明显乱打。")
        print("要数字请用：python run_eval.py 300")


if __name__ == "__main__":
    # 发给别人时对方不一定是中文 Windows：控制台编码可能装不下中文字符。
    # 兜底成"打不出来的字符变问号"，总比整个程序 UnicodeEncodeError 崩掉好。
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

    code = main()
    # 打包成 exe 双击运行时，窗口会在程序一结束就消失 —— 留个暂停，让人来得及看完战绩。
    # 只在这种情况暂停：管道/重定向喂输入时不打扰（自动化测试要用）。
    if getattr(sys, "frozen", False) and sys.stdin.isatty():
        try:
            input("\n按回车关闭窗口")
        except (EOFError, KeyboardInterrupt):
            pass
    sys.exit(code)
