"""验收测试：Game 状态机（发牌 / 出牌循环 / 结算）。

运行（在 ddz/ 目录下）：python -m pytest tests -q
"""
import random

from env.card_type import ComboType
from env.game import Game

TOTAL_CARDS = 54


def play_random_game(seed, max_steps=500):
    """随机对打一整局；全程顺带检查两条不变量，返回结束后的 game。"""
    rng = random.Random(seed)
    game = Game(seed=seed)
    for _ in range(max_steps):
        if game.is_over():
            return game
        actions = game.legal()
        has_pass = any(info[0] == ComboType.PASS for _, info in actions)
        assert has_pass == (game.last_move is not None)   # 领出无 PASS，跟牌必有 PASS
        game.step(rng.choice(actions))
        total = sum(sum(h) for h in game.hands) + sum(sum(c) for _, c in game.history)
        assert total == TOTAL_CARDS                       # 手牌守恒
    raise AssertionError(f"seed={seed} 的一局超过 {max_steps} 步，疑似死循环")


# ============ 开局 ============

def test_setup():
    game = Game(seed=0)
    assert sum(sum(h) for h in game.hands) == TOTAL_CARDS
    assert sum(game.bottom) == 3
    assert sum(game.hands[game.landlord]) == 20          # 地主拿底牌
    for p in range(3):
        if p != game.landlord:
            assert sum(game.hands[p]) == 17
    assert game.current_player() == game.landlord        # 地主先出
    assert game.last_move is None and game.pass_count == 0
    assert game.is_over() is False and game.winner() is None
    assert game.history == []


def test_seed_reproducible():
    a, b = Game(seed=7), Game(seed=7)
    assert a.landlord == b.landlord
    assert a.hands == b.hands
    assert a.bottom == b.bottom


# ============ 整局对打 ============

def test_random_games_run_to_completion():
    for seed in range(30):
        game = play_random_game(seed)
        assert game.is_over() is True
        assert sum(game.hands[game.winner()]) == 0       # 赢家手牌为空


def test_payoffs():
    for seed in range(10):
        game = play_random_game(seed)
        payoffs = game.payoffs()
        peasants = [p for p in range(3) if p != game.landlord]
        if game.winner() == game.landlord:
            assert payoffs[game.landlord] == 1
            assert payoffs[peasants[0]] == payoffs[peasants[1]] == -1
        else:
            assert payoffs[game.landlord] == -1
            assert payoffs[peasants[0]] == payoffs[peasants[1]] == 1


def test_both_sides_can_win():
    landlord_wins = 0
    for seed in range(30):
        game = play_random_game(seed)
        if game.winner() == game.landlord:
            landlord_wins += 1
    assert 0 < landlord_wins < 30                        # 随机对打两边都赢过


def test_round_reset_after_two_passes():
    """观察到"两连 PASS → 清空 last_move"时，下一手必须是 last_player 领出。"""
    saw_reset = False
    for seed in range(10):
        rng = random.Random(seed)
        game = Game(seed=seed)
        prev_last = game.last_move
        while not game.is_over():
            game.step(rng.choice(game.legal()))
            if prev_last is not None and game.last_move is None:
                saw_reset = True
                assert game.pass_count == 0
                assert game.current_player() == game.last_player
            prev_last = game.last_move
    assert saw_reset