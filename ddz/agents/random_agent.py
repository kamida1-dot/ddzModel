"""随机玩家 —— 评估的"下限"基准。

它存在的意义：任何模型的胜率都必须明显高于它，才算学到了东西。
（阶段 1 随机对打的统计：地主胜率约 33.7%，这个数就是基准线。）
"""
import random


class RandomAgent:
    """每一步在所有合法动作里均匀随机挑一个（包括 PASS）。"""

    def __init__(self, seed=None):
        self._rng = random.Random(seed)

    def choose(self, game):
        """返回一个合法动作 (counts, info)。"""
        return self._rng.choice(game.legal())
