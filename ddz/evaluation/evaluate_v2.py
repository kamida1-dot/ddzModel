"""v2 评估 —— 对两个固定参照物：随机 agent 和贪心 agent。

为什么加了贪心基线：
    v1 唯一的指标是"对随机 agent 的胜率"，参考价值很低（赢一个乱打的对手说明不了会打牌）。
    贪心玩家（能出就出、出最小、留炸弹）是**固定不变、可复现**的参照物，
    它不会随模型变强而变强，所以胜率的变化才真的说明模型在变。

设计沿用 v1 的三条（这三条是对的，不重造）：
    1) 固定 seed → 每次评估面对同一批牌局，前后可比
    2) 座位轮换 → 模型轮流坐 0/1/2 位，地主和农民都经历
    3) 分角色统计 → 地主/农民基准天差地别，混在一起会被座位比例扭曲
"""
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
    """模型 vs 随机 / vs 贪心，并给出两条基准线。

    返回 (data, baselines)：
        data[kind] = {"model": _with_rates(...), "baseline": _with_rates(...)}
        baselines 里的东西与训练无关，训练中反复评估时传回来复用（省一半时间）。
    """
    data, new_baselines = {}, {}
    for kind in ("random", "greedy"):
        model = _with_rates(evaluate(net, device, games, seed, kind))
        base = (baselines or {}).get(kind) or _with_rates(evaluate(None, None, games, seed, kind))
        data[kind] = {"model": model, "baseline": base}
        new_baselines[kind] = base
    return data, new_baselines
