"""自博弈采集 —— 跑一整局，产出一批训练样本（actor 干的活）。

一条样本 = (状态向量 169, 动作向量 30, 回报 G)

本文件的核心是"回报折算"：把终局的 ±1 按折扣因子往回折算到每一步。
这是整个 DMC 算法的数学心脏 —— 名字里"蒙特卡洛"就是指"直接用实际结果当目标"。

====================================================================
实现提示（按顺序做，写一段验证一段）
====================================================================

函数签名：
    collect_episode(net, device, epsilon, gamma, seed=None)
    返回：按时间顺序排列的样本列表 [(s_vec, a_vec, G), ...]

【第 1 步】开局
    game = Game(seed=seed)
    agent = AIAgent(net, device=device, epsilon=epsilon, seed=seed)

【第 2 步】一边打一边记
    records = []                       # [(s_vec, a_vec, player), ...]
    while not game.is_over():
        p = game.current_player()                  # 当前该谁行动
        s_vec = encode_state(game, p)              # 注意：用 p 的视角编码
        action = agent.choose(game)                # (counts, info)
        counts, info = action
        records.append((s_vec, encode_action(counts, info), p))
        game.step(action)
    坑：编码和记录必须在 step 之前 —— step 之后局面就变了，编码出来的是"下一步的视角"

【第 3 步】拿终局得分（关键：三家视角不同）
    z = game.payoffs()                 # 长度 3 的列表，按玩家 id 排
    例：地主赢 → 地主看到 +1、两个农民各看到 -1
    每个决策点要用「它自己玩家」的那个 z：z[p]

【第 4 步】回报折算（核心数学）
    设 N = len(records)，规则是：
        G_i = γ^(N-1-i) · z[records[i].player]
    含义：离终局越远，就多乘一次 γ（因为中间每一步的即时奖励都是 0，
          唯一非零的奖励 z 发生在终局）。

    推荐用「反向累乘」写，更简洁而且不容易算错下标：
        mult = 1.0
        targets = [0.0] * N
        for i in range(N - 1, -1, -1):
            targets[i] = mult * z[records[i][2]]
            mult *= gamma
    自查：i = N-1 时 mult = 1.0 → G = z（终局那一步不打折）✓
          往前每退一步多乘一次 γ ✓

【第 5 步】组装并返回
    return [(records[i][0], records[i][1], targets[i]) for i in range(N)]
    （必须按时间顺序返回 —— 测试会按下标检查折扣次幂）

验收：
    python -m pytest tests/test_collector.py -q
"""
from agents.ai_agent import AIAgent
from encoding import encode_action, encode_state
from env.game import Game


def collect_episode(net, device, epsilon, gamma, seed=None):
    """自博弈一整局，返回按时间顺序的样本列表 [(s_vec, a_vec, G), ...]。"""
    game = Game(seed=seed)
    agent = AIAgent(net, device=device, epsilon=epsilon, seed=seed)
    records = []                      
    while not game.is_over():
        p = game.current_player()          
        s_vec = encode_state(game, p)         
        action = agent.choose(game)                
        counts, info = action
        records.append((s_vec, encode_action(counts, info), p))
        game.step(action)
    z = game.payoffs()  
    targets = [ 0.0 ] * len (records)
    mult = 1.0
    for i in range(len(records)-1,-1,-1):
        targets[i] = mult *z[records[i][2]]
        mult *= gamma
    return [(s_vec, a_vec, targets[i])
            for i,(s_vec, a_vec, _)in enumerate(records)]