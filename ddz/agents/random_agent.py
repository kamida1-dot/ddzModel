"""随机玩家 —— 评估的"下限"基准（随机对局地主胜率约 33.7%，模型必须明显高于它）。"""
import random


class RandomAgent:
    """每一步在所有合法动作里均匀随机挑一个（包括 PASS）。"""

    def __init__(self, seed=None):
        self._rng = random.Random(seed)

    def choose(self, game):
        """返回一个合法动作 (counts, info)。"""
        return self._rng.choice(game.legal())
