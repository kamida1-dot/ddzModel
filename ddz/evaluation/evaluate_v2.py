"""v2 评估 —— 对随机 / 贪心两个固定参照物各评一次；沿用 v1 的固定 seed、座位轮换、分地主/农民统计。"""
from agents.greedy_agent import GreedyAgent
from agents.lstm_agent import LSTMAgent, observe_all
from agents.random_agent import RandomAgent
from env.game import Game
from evaluation.evaluate import _seat_won, _with_rates

DEFAULT_GAMES = 150
SEAT_STRIDE = 1000          # 相邻两局 seed 的间隔，保证牌局互不相关


def _opponent(kind, seed):
    return RandomAgent(seed=seed) if kind == "random" else GreedyAgent(seed=seed)


def play_one(net, device, model_seat, seed, opponent):
    """打一局：model_seat 坐模型（net=None 时退化成该对手自己），另两个座位用指定对手。"""
    game = Game(seed=seed)
    agents = []
    for seat in range(3):
        if net is not None and seat == model_seat:
            agents.append(LSTMAgent(net, device=device, epsilon=0.0, seed=seed + seat * 7))
        else:
            agents.append(_opponent(opponent, seed + 100 + seat))
    while not game.is_over():
        p = game.current_player()
        action = agents[p].choose(game)
        counts, info = action
        observe_all(agents, p, counts, info, game.landlord)   # LSTM 玩家需要记整局动作
        game.step(action)
    return game.winner(), game.landlord


def evaluate(net, device=None, games=DEFAULT_GAMES, seed=0, opponent="random"):
    """跑评估，返回原始统计（不含百分比，便于上层拼装）。net=None → 该对手的自对局基准。"""
    stats = {
        "games": 0, "wins": 0,
        "as_landlord": {"games": 0, "wins": 0},
        "as_peasant": {"games": 0, "wins": 0},
    }
    for i in range(games):
        seat = i % 3                                   # 座位轮换
        winner, landlord = play_one(net, device, seat, seed + i * SEAT_STRIDE, opponent)
        won = _seat_won(winner, landlord, seat)
        stats["games"] += 1
        stats["wins"] += int(won)
        key = "as_landlord" if seat == landlord else "as_peasant"
        stats[key]["games"] += 1
        stats[key]["wins"] += int(won)
    return stats


def full_evaluation(net, device=None, games=DEFAULT_GAMES, seed=0, baselines=None):
    """模型 vs 随机 / vs 贪心，返回 (data, baselines)；baselines 与训练无关，可传回复用。

    data[kind] = {"model": _with_rates(...), "baseline": _with_rates(...)}。
    """
    data, new_baselines = {}, {}
    for kind in ("random", "greedy"):
        model = _with_rates(evaluate(net, device, games, seed, kind))
        base = (baselines or {}).get(kind) or _with_rates(evaluate(None, None, games, seed, kind))
        data[kind] = {"model": model, "baseline": base}
        new_baselines[kind] = base
    return data, new_baselines
