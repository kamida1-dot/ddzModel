"""胜率评估 —— 模型 vs 随机基准（net=None 即纯随机基准，代码路径一致，比较公平）。

固定一组 seed + 座位轮换 + 分地主/农民统计（两角色基准差 30+ 个百分点，必须拆开看）。
"""
import random

from agents.ai_agent import AIAgent
from agents.random_agent import RandomAgent
from env.game import Game

DEFAULT_GAMES = 200
SEAT_STRIDE = 1000          # 相邻两局 seed 的间隔，保证牌局互不相关


def _make_agent(net, device, seat, seed):
    """给某个座位造玩家：模型座位用 AIAgent，其余座位用 RandomAgent。"""
    if net is None:
        return RandomAgent(seed=seed)
    return AIAgent(net, device=device, epsilon=0.0, seed=seed)


def play_one(net, device, model_seat, seed):
    """打一局：model_seat 坐模型（net=None 时为随机），另两个座位也是随机。

    返回 (winner, landlord)，交给上层去判断"模型这一方是否赢"。
    """
    game = Game(seed=seed)
    agents = [
        _make_agent(net, device, seat, seed + seat * 7) if seat == model_seat
        else RandomAgent(seed=seed + 100 + seat)
        for seat in range(3)
    ]
    while not game.is_over():
        p = game.current_player()
        game.step(agents[p].choose(game))
    return game.winner(), game.landlord


def _seat_won(winner, landlord, seat):
    """seat 这一方是否获胜：当地主看自己赢没赢，当农民看地主输没输。"""
    if seat == landlord:
        return winner == landlord
    return winner != landlord


def _rate(wins, games):
    return wins / games if games else 0.0


def evaluate(net=None, device=None, games=DEFAULT_GAMES, seed=0):
    """跑评估，返回原始统计（不含百分比，便于上层拼装）。

    net=None → 纯随机基准。
    """
    stats = {
        "games": 0, "wins": 0,
        "as_landlord": {"games": 0, "wins": 0},
        "as_peasant": {"games": 0, "wins": 0},
    }
    for i in range(games):
        seat = i % 3                                   # 座位轮换
        winner, landlord = play_one(net, device, seat, seed + i * SEAT_STRIDE)
        won = _seat_won(winner, landlord, seat)
        stats["games"] += 1
        stats["wins"] += int(won)
        key = "as_landlord" if seat == landlord else "as_peasant"
        stats[key]["games"] += 1
        stats[key]["wins"] += int(won)
    return stats


def _with_rates(s):
    """把 wins/games 折成胜率，方便报告层直接用。"""
    return {
        "games": s["games"],
        "win_rate": _rate(s["wins"], s["games"]),
        "as_landlord": {
            "games": s["as_landlord"]["games"],
            "win_rate": _rate(s["as_landlord"]["wins"], s["as_landlord"]["games"]),
        },
        "as_peasant": {
            "games": s["as_peasant"]["games"],
            "win_rate": _rate(s["as_peasant"]["wins"], s["as_peasant"]["games"]),
        },
    }


def full_evaluation(net, device=None, games=DEFAULT_GAMES, seed=0, baseline=None):
    """模型评估 + 随机基准，打包成报告需要的字典；baseline 可传已算好的基准复用（基准与训练无关）。"""
    model = _with_rates(evaluate(net, device, games, seed))
    if baseline is None:
        baseline = _with_rates(evaluate(None, None, games, seed))
    return {
        "games": games,
        "seed": seed,
        "model": model,
        "baseline": baseline,
    }
