"""验收测试：人机对战工具（显示格式化 / 输入校验 / 整局脚本化驱动 / 战绩统计）。

运行（在 ddz/ 目录下）：python -m pytest tests/test_play.py -q

说明：
    1) 交互式 input() 没法在测试里敲键盘，所以 play.py 把"问人"抽成了可注入的 ask 参数 ——
       测试用一个脚本化的 ask 就能把一整局跑完，这才是端到端验收。
    2) 这个文件**刻意不依赖 torch**（跟 play.py 一样）—— 权重要是手搓的 numpy 数组，
       保证"人机对战工具可以完全脱离 torch 运行"这条性质被测试盯着。
"""
import numpy as np

from encoding import ACTION_DIM
from encoding_v2 import FRAME_DIM, STATIC_DIM
from env.card_type import ComboType
from env.game import Game
from lite_net_v2 import LiteLSTMNet
from play import (ask_move, fmt_cards, fmt_move, fmt_state, fmt_summary,
                  play_one, summarize)

SILENT = lambda *args, **kwargs: None          # noqa: E731  （测试里就是要个静音输出）


class ScriptedAsk:
    """按剧本依次回答的 ask；剧本用完后一直回答 '1'。

    '1' 永远是合法输入（跟牌时=不要，领出时=最小的一手），所以"清空剧本"就等于
    "让这个人一直随便出牌"，足以把一整局跑完 —— 这是端到端验收的关键。
    """

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else "1"


def make_npz(tmp_path, hidden=8, lstm_hidden=4, name="qnet_v2.npz"):
    """手搓一个形状正确的 v2 随机权重（不经过 torch），返回路径。

    LSTM 四组（i,f,g,o 四块拼成 4H 行）+ 打分头四层，输入 = 静态 169 + 记忆 H + 动作 90。
    """
    rng = np.random.default_rng(0)
    arrays = {
        "lstm_w_ih": rng.standard_normal((4 * lstm_hidden, FRAME_DIM)).astype(np.float32),
        "lstm_w_hh": rng.standard_normal((4 * lstm_hidden, lstm_hidden)).astype(np.float32),
        "lstm_b_ih": rng.standard_normal(4 * lstm_hidden).astype(np.float32),
        "lstm_b_hh": rng.standard_normal(4 * lstm_hidden).astype(np.float32),
    }
    dims = [STATIC_DIM + lstm_hidden + ACTION_DIM, hidden, hidden, hidden, 1]
    for i in range(4):
        arrays[f"w{i + 1}"] = rng.standard_normal((dims[i + 1], dims[i])).astype(np.float32)
        arrays[f"b{i + 1}"] = rng.standard_normal(dims[i + 1]).astype(np.float32)
    path = tmp_path / name
    np.savez(path, **arrays)
    return str(path)


# ============ 显示格式化 ============

def test_fmt_cards_ascending():
    counts = [0] * 15
    counts[2] = 3                                   # 三张 5
    counts[3] = 1                                   # 一张 6
    assert fmt_cards(counts) == "5 5 5 6"


def test_fmt_move_pass_and_combo():
    empty = [0] * 15
    assert fmt_move(empty, (ComboType.PASS, 0, 0)) == "不要"
    single = [0] * 15
    single[2] = 1
    assert fmt_move(single, (ComboType.SINGLE, 5, 1)) == "单张 5"


def test_fmt_state_shows_own_hand_and_counts():
    game = Game(seed=1)
    text = fmt_state(game, game.landlord)           # 让"你"当本地主，手牌应为 20 张
    assert "地主：你" in text
    assert "你的手牌（20 张）" in text
    assert "桌面上：" in text
    assert "剩牌：" in text


# ============ 输入校验 ============

def test_ask_move_returns_numbered_action():
    game = Game(seed=2)
    actions = game.legal()
    chosen = ask_move(game, ScriptedAsk(["2"]), SILENT)
    assert chosen == actions[1]


def test_ask_move_rejects_bad_input_then_accepts():
    game = Game(seed=3)
    actions = game.legal()
    ask = ScriptedAsk(["99", "0", "abc", "1"])
    assert ask_move(game, ask, SILENT) == actions[0]
    assert len(ask.prompts) == 4                    # 三次非法输入都重新问了


def test_ask_move_quit_returns_none():
    game = Game(seed=4)
    assert ask_move(game, ScriptedAsk(["q"]), SILENT) is None


# ============ 整局驱动 ============

def test_play_one_finishes_against_random():
    """脚本化 ask 一直选 [1]：跟牌时=不要，领出时=最小的一手。牌局必须能收尾。"""
    result = play_one(None, human_seat=0, opponent="random", seed=5,
                      ask=ScriptedAsk([]), out=SILENT)
    assert result["finished"] is True
    assert result["winner"] in (0, 1, 2)
    assert result["human_won"] in (True, False)
    assert result["steps"] > 0


def test_play_one_finishes_against_model(tmp_path):
    net = LiteLSTMNet(make_npz(tmp_path))
    result = play_one(net, human_seat=1, opponent="model", seed=6,
                      ask=ScriptedAsk([]), out=SILENT)
    assert result["finished"] is True
    assert result["steps"] > 0


def test_play_one_shows_model_candidates(tmp_path):
    """--show-q 打开时必须打印模型的候选打分（这是诊断价值所在）。"""
    net = LiteLSTMNet(make_npz(tmp_path))
    lines = []
    play_one(net, human_seat=0, opponent="model", seed=7,
             ask=ScriptedAsk([]), out=lines.append, show_q=True)
    text = "\n".join(lines)
    assert "的候选前三：" in text
    assert "不要" in text or "单张" in text          # 打印的是人看得懂的动作名


def test_play_one_quit_midway():
    result = play_one(None, human_seat=0, opponent="random", seed=8,
                      ask=ScriptedAsk(["q"]), out=SILENT)
    assert result["finished"] is False               # 人退出 → 本局作废
    assert result["steps"] >= 0                      # 轮到自己之前，别人可能已经走了几步


# ============ 战绩统计 ============

FAKE_RESULTS = [
    {"finished": True, "human_won": True, "human_is_landlord": False, "steps": 30},
    {"finished": True, "human_won": False, "human_is_landlord": False, "steps": 40},
    {"finished": True, "human_won": True, "human_is_landlord": True, "steps": 25},
    {"finished": False, "human_won": False, "human_is_landlord": True, "steps": 3},
]


def test_summarize_splits_by_role_and_skips_unfinished():
    stats = summarize(FAKE_RESULTS)
    assert stats["games"] == 3                       # 没打完的那局不算
    assert stats["human_wins"] == 2
    assert stats["as_peasant"] == {"games": 2, "wins": 1}
    assert stats["as_landlord"] == {"games": 1, "wins": 1}


def test_fmt_summary_shows_rates():
    text = fmt_summary(summarize(FAKE_RESULTS))
    assert "共 3 局" in text
    assert "当农民" in text and "当地主" in text
    assert "67%" in text                             # 2/3
    assert "50%" in text                             # 农民 1/2
