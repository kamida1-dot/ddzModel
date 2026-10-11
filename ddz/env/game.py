"""斗地主整局状态机 —— RL 里的"环境"（Environment）。

一局的四个状态：发牌 → 叫地主 → 出牌循环 → 结算

对外接口（训练循环就靠这几个方法）：
    game = Game(seed=42)
    game.reset()                    # 洗牌发牌、定地主，回到开局
    while not game.is_over():
        action = random.choice(game.legal())
        game.step(action)
    game.winner(), game.payoffs()

数据流：
    cards.py       牌的表示（长度 15 的计数数组）
    card_type.py   牌型识别 / 比较 / 合法动作枚举
    game.py        本文件：把上面两者组装成一局可玩的游戏

内部状态（都是 self.xxx）：
    hands        list[3]       三家手牌（长度 15 计数数组）
    landlord     int           地主玩家 id（0/1/2）
    bottom       list          底牌（阶段 2 编码会用到）
    current      int           当前该谁行动
    last_move    tuple | None  牌桌上那手牌的 (type, main, len)；None = 新一轮领出
    last_player  int | None    最后一个"真正出牌"（非 PASS）的玩家
    pass_count   int           当前连续 PASS 次数
    history      list          出牌流水 [(玩家 id, counts)]；PASS 记全 0 counts
    _winner      int | None    赢家玩家 id

约定：
    - 玩家 id 固定 0/1/2，行动顺序 0→1→2→0…；出牌阶段第一手由地主领出
    - step(action) 的 action 必须是 legal() 的返回值之一（为性能不做校验）
    - v1 简化：地主随机指定、得分固定 ±1（叫分、炸弹翻倍以后再加）
"""
import random

from env.card_type import ComboType, legal_moves
from env.cards import counts_from_cards, full_deck

NUM_PLAYERS = 3      # 固定三家
HAND_SIZE = 17       # 每人起手 17 张
BOTTOM_SIZE = 3      # 底牌 3 张


class Game:
    """一局斗地主：发牌 → 定地主 → 出牌循环 → 结算。"""

    def __init__(self, seed=None):
        """seed 用于复现：同一个 seed 会得到完全相同的一局。"""
        self._rng = random.Random(seed)
        self.reset()

    # ---------- 开局 ----------

    def reset(self):
        """重开一局：洗牌发牌、定地主、初始化出牌阶段的状态。"""
        self._deal()
        self._bidding()
        self.current = self.landlord
        self.last_move = None
        self.last_player = None
        self.pass_count = 0
        self._winner = None
        self.history = []

    def _deal(self):
        """洗牌：三家各 17 张，另留 3 张底牌。"""
        deck = full_deck()
        self._rng.shuffle(deck)
        self.hands = [
            counts_from_cards(deck[p * HAND_SIZE:(p + 1) * HAND_SIZE])
            for p in range(NUM_PLAYERS)
        ]
        self.bottom = counts_from_cards(deck[NUM_PLAYERS * HAND_SIZE:])

    def _bidding(self):
        """定地主：v1 随机选一家，底牌并入手牌。

        以后想换真正的叫分逻辑只改这一个函数，step / legal 都不用动。
        """
        self.landlord = self._rng.randrange(NUM_PLAYERS)
        for r, n in enumerate(self.bottom):
            self.hands[self.landlord][r] += n

    # ---------- 行动者与合法动作 ----------

    def current_player(self):
        """返回当前该行动的玩家 id。"""
        return self.current

    def legal(self):
        """当前玩家的全部合法动作 [(出牌 counts, 三元组), ...]。"""
        return legal_moves(self.hands[self.current], self.last_move)

    # ---------- 核心推进 ----------

    def step(self, action):
        """应用一个动作并推进状态（唯一会改变游戏状态的地方）。

        action 必须来自 legal()：
          - PASS：counts 全 0，三元组类型为 ComboType.PASS
          - 出牌：从当前玩家手牌扣除 counts，更新牌桌
        两家连续 PASS 视为一轮结束：清空 last_move，由 last_player 重新领出。
        """
        counts, info = action
        player = self.current

        if info[0] == ComboType.PASS:
            self.pass_count += 1
            if self.pass_count == 2:        # 两家都不要 → 一轮结束
                self.last_move = None       # 轮转顺序会绕回 last_player，由他领出
                self.pass_count = 0
        else:
            hand = self.hands[player]
            for r, n in enumerate(counts):
                hand[r] -= n
            self.last_move = info
            self.last_player = player
            self.pass_count = 0

        self.history.append((player, list(counts)))

        if sum(self.hands[player]) == 0:    # 出完手牌即胜（PASS 不可能清空手牌）
            self._winner = player
            return
        self.current = (player + 1) % NUM_PLAYERS

    # ---------- 结束与结算 ----------

    def is_over(self):
        """这一局是否已经结束。"""
        return self._winner is not None

    def winner(self):
        """赢家玩家 id；未结束时返回 None。"""
        return self._winner

    def payoffs(self):
        """三家得分：地主赢 → 地主 +1、两农民 -1；农民赢则相反。

        未结束时返回 None。约定：固定 ±1，不做炸弹翻倍。
        """
        if self._winner is None:
            return None
        sign = 1 if self._winner == self.landlord else -1
        return [sign if p == self.landlord else -sign for p in range(NUM_PLAYERS)]