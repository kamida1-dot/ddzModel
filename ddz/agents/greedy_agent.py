"""固定启发式基线 —— 确定零随机，给模型一个不随时间变化的参照物。

打法：能出牌就不 PASS；能出的里挑张数最少、主点数最小的一手；炸弹/王炸留到最后。
"""
from env.card_type import ComboType

BOMB_TYPES = (ComboType.BOMB, ComboType.ROCKET)


class GreedyAgent:
    """能出就出、出最小、留炸弹 —— 确定性基线。"""

    def __init__(self, seed=None):
        pass                                        # 完全确定，不需要随机源

    def choose(self, game):
        actions = game.legal()
        plays = [a for a in actions if a[1][0] != ComboType.PASS]
        if not plays:
            return actions[0]                       # 只能 PASS（legal 里一定含 PASS）

        def cost(action):
            counts, info = action
            return (1 if info[0] in BOMB_TYPES else 0,   # 炸弹最后
                    sum(counts),                        # 张数少优先
                    info[1])                            # 主点数小优先

        return min(plays, key=cost)
