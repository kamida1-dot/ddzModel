"""固定启发式基线 —— 给模型一个不会随时间变化的参照物。

为什么需要它：
    "对随机 agent 的胜率"参考价值很低（随机玩家太弱，赢它说明不了会不会打牌）。
    但要判断"训练到多少局算够"，就必须有一个**固定**的、可复现的对手。
    这个贪心玩家就是那条基准线：它不会因为模型变强而变强，所以胜率的变化
    真的是模型在变。

它怎么打（刻意做得简单、确定、零随机）：
    1) 能出牌就不 PASS；
    2) 在能出的牌里挑"最便宜"的一手：先按张数少，再按主点数小；
    3) 炸弹/王炸排在最后 —— 手里有炸弹也先留着，不轻易拆家。
这条规则很弱（不会配合、不会控牌），但它足够稳定，适合当尺子。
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
