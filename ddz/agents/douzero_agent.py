"""DouZero 公开预训练权重适配层（Zha et al., ICML 2021, Apache-2.0）—— 训练时当固定对手用。

权重：baselines/douzero_WP/ 下三个 ckpt（HuggingFace 镜像 palemoky/douzero-baselines）。
座位映射：DouZero 行动序 landlord → landlord_down → landlord_up 对应本项目
    landlord = game.landlord，landlord_down = (landlord + 1) % 3，landlord_up = (landlord - 1) % 3。
"""
import os

import numpy as np
import torch
from torch import nn

from env.card_type import ComboType, classify

# ---------- DouZero 的牌面编号（3~14 = 3~A，17 = 2，20 = 小王，30 = 大王）----------

_RANK_TO_DZ = {r: r + 3 for r in range(12)}          # 点数索引 0~11 → 3~14
_RANK_TO_DZ[12] = 17                                  # 2
_RANK_TO_DZ[13] = 20                                  # 小王
_RANK_TO_DZ[14] = 30                                  # 大王
_DZ_TO_RANK = {v: k for k, v in _RANK_TO_DZ.items()}

_CARD2COLUMN = {3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7,
                11: 8, 12: 9, 13: 10, 14: 11, 17: 12}
_NUM_ONES = {0: np.array([0, 0, 0, 0]),
             1: np.array([1, 0, 0, 0]),
             2: np.array([1, 1, 0, 0]),
             3: np.array([1, 1, 1, 0]),
             4: np.array([1, 1, 1, 1])}

_POSITIONS = ("landlord", "landlord_up", "landlord_down")


# ---------- 模型定义（与 DouZero/douzero/dmc/models.py 逐行一致）----------

class LandlordLstmModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(162, 128, batch_first=True)
        self.dense1 = nn.Linear(373 + 128, 512)
        self.dense2 = nn.Linear(512, 512)
        self.dense3 = nn.Linear(512, 512)
        self.dense4 = nn.Linear(512, 512)
        self.dense5 = nn.Linear(512, 512)
        self.dense6 = nn.Linear(512, 1)


class FarmerLstmModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(162, 128, batch_first=True)
        self.dense1 = nn.Linear(484 + 128, 512)
        self.dense2 = nn.Linear(512, 512)
        self.dense3 = nn.Linear(512, 512)
        self.dense4 = nn.Linear(512, 512)
        self.dense5 = nn.Linear(512, 512)
        self.dense6 = nn.Linear(512, 1)


# ---------- 牌面编码工具（与 DouZero/douzero/env/env.py 一致）----------

def counts_to_dz(counts):
    """本项目 counts[15] → DouZero 牌面列表。"""
    cards = []
    for r, n in enumerate(counts):
        if n:
            cards.extend([_RANK_TO_DZ[r]] * int(n))
    return cards


def dz_to_counts(cards):
    """DouZero 牌面列表 → 本项目 counts[15]。"""
    counts = [0] * 15
    for c in cards:
        counts[_DZ_TO_RANK[c]] += 1
    return counts


def _cards2array(cards):
    """牌面列表 → 54 维特征（4×13 的列向量 + 两张王）。"""
    if len(cards) == 0:
        return np.zeros(54, dtype=np.float32)
    matrix = np.zeros([4, 13], dtype=np.float32)
    jokers = np.zeros(2, dtype=np.float32)
    for c in cards:
        if c < 20:
            col = _CARD2COLUMN[c]
            matrix[:, col] += 1
        elif c == 20:
            jokers[0] = 1
        else:
            jokers[1] = 1
    # 每列按"有几张"截成 one-hot（与 DouZero 的 NumOnes2Array 等价）
    for col in range(13):
        n = int(matrix[0, col])
        matrix[:, col] = _NUM_ONES[n]
    return np.concatenate((matrix.flatten("F"), jokers))


def _one_hot(n, width):
    out = np.zeros(width, dtype=np.float32)
    out[n - 1] = 1
    return out


def _one_hot_bomb(bomb_num):
    out = np.zeros(15, dtype=np.float32)
    out[bomb_num] = 1
    return out


def _action_seq_array(seq, length=15):
    """最近 15 手动作 → 5×162（每 3 手拼一行）。PASS 就是空列表。"""
    seq = seq[-length:]
    seq = [[] for _ in range(length - len(seq))] + [list(x) for x in seq]
    arr = np.zeros((len(seq), 54), dtype=np.float32)
    for row, cards in enumerate(seq):
        arr[row] = _cards2array(cards)
    return arr.reshape(5, 162)


class DouZeroAgent:
    """把 DouZero 预训练权重包成"能坐进本项目牌桌的对手"。"""

    def __init__(self, model_dir="baselines/douzero_WP", device=None):
        self.device = device if device is not None else torch.device("cpu")
        self.nets = {
            "landlord": LandlordLstmModel(),
            "landlord_up": FarmerLstmModel(),
            "landlord_down": FarmerLstmModel(),
        }
        for pos, net in self.nets.items():
            path = os.path.join(model_dir, f"{pos}.ckpt")
            if not os.path.exists(path):
                raise FileNotFoundError(f"找不到 DouZero 权重：{path}")
            state = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            net.load_state_dict(state)
            net.to(self.device).eval()

    # ---------- 对外接口（与 LSTMAgent 对齐：只实现 choose）----------

    def choose(self, game):
        """当前局面选一个动作，返回 game.legal() 里的元素。"""
        player = game.current_player()
        actions = game.legal()
        pos = self._position(game, player)
        x_batch, z = self._obs(game, player, pos, actions)
        scores = self._score(pos, x_batch, z)
        return actions[int(torch.argmax(scores))]

    # ---------- 观测构造 ----------

    @staticmethod
    def _position(game, player):
        if player == game.landlord:
            return "landlord"
        if player == (game.landlord + 1) % 3:
            return "landlord_down"
        return "landlord_up"

    def _obs(self, game, player, pos, actions):
        """按 DouZero 的三套布局分别拼 x_batch；z 三家相同。"""
        # --- 公共信息：谁出过什么、每家最后一手、整条动作序列 ---
        played = {0: [], 1: [], 2: []}
        last_dict = {0: [], 1: [], 2: []}
        seq = []
        bomb_num = 0
        for pid, counts in game.history:
            cards = counts_to_dz(counts)
            seq.append(cards)
            last_dict[pid] = cards
            if cards:
                played[pid].extend(cards)
                combo = classify(counts)
                if combo is not None and combo[0] in (ComboType.BOMB, ComboType.ROCKET):
                    bomb_num += 1

        # 牌桌上那一手：两家 PASS 后 game.last_move 为 None（新一轮领出）
        last_move = []
        if game.last_move is not None:
            for _, counts in reversed(game.history):
                if any(counts):
                    last_move = counts_to_dz(counts)
                    break

        # 未知牌 = 全部 54 张 − 我的手牌 − 已打出的牌（等价于另两家手牌的并集，公开信息）
        total = np.array([4] * 13 + [1, 1], dtype=np.int32)
        mine = np.asarray(game.hands[player], dtype=np.int32)
        played_all = np.zeros(15, dtype=np.int32)
        for cards in played.values():
            played_all += np.asarray(dz_to_counts(cards), dtype=np.int32)
        other = total - mine - played_all
        if (other < 0).any():
            raise RuntimeError(f"观测构造出错：未知牌为负 {other.tolist()}")

        my_arr = _cards2array(counts_to_dz(mine))
        other_arr = _cards2array(counts_to_dz(other))
        last_arr = _cards2array(last_move)
        bomb_arr = _one_hot_bomb(bomb_num)

        landlord = game.landlord
        left = (landlord - 1) % 3        # landlord_up
        right = (landlord + 1) % 3       # landlord_down
        num_left = {p: int(sum(game.hands[p])) for p in range(3)}

        if pos == "landlord":
            shared = np.concatenate([
                my_arr, other_arr, last_arr,
                _cards2array(played[left]), _cards2array(played[right]),
                _one_hot(num_left[left], 17), _one_hot(num_left[right], 17),
                bomb_arr,
            ])
        else:
            # landlord_up 的队友是 landlord_down（右手边），反之亦然
            teammate = left if pos == "landlord_down" else right
            shared = np.concatenate([
                my_arr, other_arr,
                _cards2array(played[landlord]), _cards2array(played[teammate]),
                last_arr,
                _cards2array(last_dict[landlord]), _cards2array(last_dict[teammate]),
                _one_hot(num_left[landlord], 20), _one_hot(num_left[teammate], 17),
                bomb_arr,
            ])

        acts = np.stack([_cards2array(counts_to_dz(c)) for c, _ in actions])
        x_batch = np.concatenate([np.repeat(shared[np.newaxis, :], len(actions), axis=0),
                                  acts], axis=1)
        z = _action_seq_array(seq)
        return x_batch.astype(np.float32), z

    # ---------- 前向 ----------

    @torch.no_grad()
    def _score(self, pos, x_batch, z):
        """LSTM 只跑一次（所有候选共享同一段历史），再和每个候选的动作特征拼接。"""
        net = self.nets[pos]
        zt = torch.from_numpy(z).unsqueeze(0).to(self.device)      # [1, 5, 162]
        _, (h_n, _) = net.lstm(zt)
        memory = h_n[-1]                                           # [1, 128]
        xt = torch.from_numpy(x_batch).to(self.device)
        feat = torch.cat([memory.expand(xt.shape[0], -1), xt], dim=1)
        x = torch.relu(net.dense1(feat))
        x = torch.relu(net.dense2(x))
        x = torch.relu(net.dense3(x))
        x = torch.relu(net.dense4(x))
        x = torch.relu(net.dense5(x))
        return net.dense6(x).squeeze(-1)
