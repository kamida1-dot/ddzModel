# 斗地主 AI 项目规则总览

> 本文是整个 ddz 项目的规则与约定汇总。整体思路在前，模块合同在后。
> 代码里只保留单行注释和关键警示；成段的原理与设计取舍一律以本文为准。

---

## 一、整体思路

### 1. 项目目标

从零自博弈训练斗地主 AI（model-free Q 学习，DMC 风格），并以 DouZero 公开预训练权重作为外部强对手做剧本对练；训练成果可导出为纯 numpy / 纯 JS 前向，落到桌面程序、浏览器和安卓 APK。

### 2. 核心设计选择（为什么是现在这个形状）

1. **环境自写、规则刻意简化**：地主随机指定、得分固定 ±1（无叫牌、无炸弹翻倍）。先把闭环跑通，规则增强只改 `env/game.py` 的 `_bidding` / `payoffs`，训练与编码层不动。
2. **回报 = λ-return，不需要目标网络**：整局只有终局一个非零奖励 z。每个决策点的目标沿"同一座位的决策链"反向递推，自举值 V = max_a Q 在**采集时物化成常数**存进样本。因此训练侧没有移动靶，也不需要重要性采样。
3. **记忆公共、records 各自维护**：谁出过什么牌是公开信息，三家读同一条动作序列；但每个玩家各自记一份 records（各自要在自己的决策时刻重放历史）。
4. **对手多样化三件套，互斥**：DouZero 剧本对练 > 历史快照对手 > 纯自博弈。目的都是打断"三家同一网络共同漂移"的自博弈病。
5. **异步多进程采集**：牌局模拟是纯 Python 代码，多线程并行度为 0（GIL），必须多进程；采集与训练重叠，权重按"块"下发控制通信成本。
6. **部署三轨、逐位对齐**：torch 权重 → npz（纯 numpy 前向，配 play.py / exe）→ JS 权重（浏览器 / APK）。导出链每一步都有 fixtures 对拍，前向必须逐位一致。

### 3. 模块地图（数据流）

```
env/           环境状态机（cards / card_type / game）
encoding.py    v1 编码（状态 445 / 动作 90）
encoding_v2.py v2 编码（静态块 169→210→241→1051；记录 21；帧 93）
model.py       v1 QNet（torch）
model_v2.py    LSTMQNet（torch，静态块宽度可变）
lite_net*.py   纯 numpy 前向（零 torch 铁律）
agents/        random / greedy / ai(v1) / lstm(v2) / douzero 适配层
train/         config / collector(v1,v2) / buffer(v1,v2) / trainer(v1,v2) / actor / stats
run_train_v2.py 训练入口（异步采集 + λ-return + 评估 + 断点续跑）
evaluation/    vs 随机 / vs 贪心 评估 + 网页报告
live.py        实时面板（训练同进程起 HTTP 服务）
export_npz*.py torch → npz
android_app/   JS 权重导出 + APK 重打包 + 网页前端
```

---

## 二、环境规则（env/）

- 玩家 id 固定 0/1/2，行动顺序 0→1→2→0…；出牌阶段第一手由地主领出。
- **牌表示**：长度 15 的点数计数数组。索引 0~11 = 3~A，12 = 2，13 = 小王，14 = 大王。
- `history` 记 `(玩家id, counts)`，PASS 记全 0 counts。
- **两家连续 PASS = 一轮结束**：清空 `last_move`，由 `last_player` 重新领出。
- `step(action)` 的 action 必须来自 `legal()`，为性能不做校验——测试外的调用方自己保证。
- 得分 `payoffs()`：地主赢 → 地主 +1 / 农民各 −1；农民赢相反。固定 ±1。
- `Game(seed)` 同 seed 完全复现一整局（发牌 + 地主）。

## 三、编码合同（encoding*.py）

### 铁律

1. **状态编码不许含对手手牌**——只能用公开信息（已出牌、动作历史）+ 自己的手牌 + 底牌推断。
2. **编码必须在 `step` 之前**——编码的是决策前视角；step 之后局面已变。
3. record 不做二次牌型识别，直接存 `info` 三元组。

### 维度速查

| 对象 | 维度 | 构成 |
|---|---|---|
| 动作向量 | 90 | MOVE 30 + CARD 60 |
| v1 状态 | 445 | 见 `encoding.STATE_DIM` |
| v1 序列步 | 18 | 15 点数 + 3 座位 one-hot |
| v2 记录 record | 21 | 3 相对地主座位 one-hot + 15 点数计数 + 3 牌型三元组 |
| v2 帧 frame | 93 | encode_action(90) + 3 座位 |
| 静态块 v2.0 | 169 | 手牌+底牌+动作+计数+角色 |
| 静态块 v2.1 | 210 | +未知牌/威胁/tempo/结构块 |
| 静态块 v2.2 | 241 | +信念块 + opp_frozen 身份位（当前版本） |
| 静态块 v2.3 | 1051 | +DouZero z 块 5×162=810 |

### opp_frozen 身份位

- 语义："这局我的对手是不是冻结对手"（DouZero 对练局 / 快照对手局 = 1.0，纯自博弈 = 0.0）。
- **决策打分用的静态向量必须和入库样本完全一致**；训练见 1、评估就必须见 1，否则这一维成了只在训练分布里出现的噪声。
- 冻结对手座位的决策不进样本，其编码给默认 0 即可。

### DouZero z 块（v2.3）

- 最近 15 手 → 5×162：每 3 手拼一行，每手 = 54 维 DouZero 牌面（4×13 列向量 + 双王）。
- 编码与 DouZero 官方 obs **逐位一致**（直接复用 `agents/douzero_agent.py` 的编码器）；PASS = 空手牌。
- 历史不足 15 手时左侧补空行。

## 四、训练规则（train/）

### 样本采集

- **只收 learner 的决策**。冻结快照对手、DouZero 的 (s, a) 绝不进训练集——它们是"另一套策略的行为价值"，混进去等于把 Q 往别人的策略上带偏。
- 纯自博弈局三家都是同一个 net，三家决策全收。
- 三类局互斥，优先级：**DouZero 剧本 > 快照对手 > 纯自博弈**。
- DouZero 剧本摆座：先读发牌定好的地主，再按剧本放人。
  - 剧本 A = 模型当地主 vs DouZero 双农民（产 1 条地主链）
  - 剧本 B = 模型打双农民 vs DouZero 地主（产 2 条农民链）
  - A 的概率默认 2/3，使两类样本 ≈ 1:1。
- DouZero 座位不建 LSTMAgent：它不维护 records、不产生训练样本，只实现 `choose`。
- DouZero 的 z 块状态是**无记忆的**（obs 里自带最近 15 手），适配层不做 LSTM。

### λ-return（按座位分链）

```
G_链尾  = γ^(N-1-step_尾) · z[p]
G_k     = γ^(step_{k+1}-step_k) · [ (1-λ)·V(s_{k+1}) + λ·G_{k+1} ]
V(s)    = max_a Q(s, a)（采集时已算好，物化进样本）
```

- k+1 必须是**同一座位 p 的下一次决策**，不是时间序上的下一条样本——三家混在时间轴上，对手视角的 V 零和下符号相反，接错链等于把"对手处境好"当正信号。
- λ=1 逐位退化为纯蒙特卡洛；λ=0 为一步 TD。默认 λ=0.7。
- 折扣基准永远是整局手数 N（相邻决策点隔着对手的手）。

### 缓冲与更新

- 样本 = (static, records [L,21], action 90, G)，变长序列采样时 pad 成 [B,T,93] + mask。
- 容量 12 万条（≈250 MB）；每 5000 局清空一次（对抗样本陈旧化）。
- 每采集 8 局做 1 次参数更新；主循环每次迭代最多 4 次更新（保持响应性）。
- **优化器只在 Trainer `__init__` 建一次**（Adam 动量不能每步清零）；`update()` 里不许加 `@torch.no_grad()`。

### 对手池

- 每个 worker **本地**维护自己的池（容量 8）；每 500 局把当前权重 snapshot 一份。
- 快照必须连同**它那一刻的 ε** 一起冻结——冻结权重还跟全局 ε 走就不是固定靶。
- 快照对手 = learner 随机坐一个座位，另两家共用同一份冻结快照。

## 五、多进程规则（train/actor.py）

Windows 是 spawn，三条硬要求：

1. worker 函数必须在模块顶层，参数必须可 pickle（传 Config，不传 net）；
2. 顶层不许建网络、不碰 GPU——每个子进程会重新 import 本模块；
3. worker 里 `torch.set_num_threads(1)`，否则 N 个进程抢核。

调度与通信：

- 一个任务 = (权重快照, 起始 seed, 局数, ε, 对手概率)；worker 连跑 N 局再回传，不为每局传权重（3 MB state_dict 会吃光收益）。
- 陈旧度上限 = in_flight 任务数 × 每任务局数，由 `broadcast_every_episodes` 控制。
- **worker 任何异常打包成 ("ERROR", traceback) 回传主进程**，绝不静默死亡。
- 卡死双保险：存活 worker 数为 0 超 120 秒 → 报错退出；超过 300 秒无任何回传 → 报错退出。退出前都先存权重。
- worker 崩溃自动重启；丢失的在飞任务按 in_flight/worker 数估算并从计数扣除，防止管道饿死。
- seed 由主进程 `_seed_next` 顺序分配；resume 时 `seed_base = cfg.seed + offset`，续跑不重放旧局。

## 六、评估与报告规则

- 自博弈评估：固定 seed=0 可比；分总/地主/农民三档报胜率；vs随机 + vs贪心双基线；随机基准算一次复用。
- vs DouZero 专项评估：双剧本各 `eval_douzero_games` 局、ε=0、seed 随 ep 前进、不入训练集；learner 侧 `opp_frozen=1.0`（与训练侧一致）。
- 公平基线（不随训练变化）：`DZ_BASELINE = {A: 40.4, B: 59.6, n: 240}`（三 DouZero 互打，2026-10-20 测定）。
- `douzero_data.js` 重写时**必须保留手工写入的 final 复测点**；续跑必须先读回历史评估点，否则轨迹被覆盖成只剩起点。
- 实时面板的 `/douzero.json` 路由读取 `live.json` 同目录的 `douzero_data.js`（剥壳校验后下发，文件缺失/损坏返回空壳）；前端 2 秒轮询画出双剧本曲线 + 基线 + final 竖虚线。
- LiveStats 构造即落盘覆盖旧文件——续跑必须**先读旧曲线再构造**，最后 flush。
- `--until HH:MM` 按墙上时钟停，不用局数（速率波动会跑偏）；到点/异常/Ctrl+C 一律先存权重再退出。

## 七、导出与部署规则

- **lite_net 零 torch 铁律**：play.py / 打包 exe / JS 三处的纯前向都不许 import torch；对齐误差要求 <1e-5。
- torch 只许出现在 model*.py / export / 训练侧；npz 键名合同以 `lite_net_v2.LiteLSTMNet` 为准，export 不另造命名。
- JS 权重文件（weights_vXX.js）由 `tools/export_weights_js.py` 自动生成，**勿手改**；数值合同：每个张量按 float32 小端 base64 存放，浏览器 atob 还原。
- net 的 `static_dim` 显式随权重走（169/210/241/1051），编码器按宽度自动挑选，宽度对不上直接报错，不允许静默错配。
- APK 重打包两个坑：aapt2 在 Windows 会把 asset 存成反斜杠路径（AssetManager 只认正斜杠）；targetSdk ≥ 30 要求 resources.arsc 未压缩（STORED）且 4 字节对齐。
- 门顺序（LSTM 权重布局）i,f,g,o——搞反不报错但结果全错，JS/Python 两侧都有关键警示。

## 八、注释规范（2026-11 全项目清理后定稿）

- **删**：成段原理推导、"为什么……"教学叙述、设计动机长篇、与行为无关的背景科普——这类内容归 docs/。
- **留**：
  - 单行事实性注释（干什么、单位、magic number 含义）；
  - 正确性依赖的约定与坑警示（如"编码必须在 step 之前""决策打分与入库样本必须同值"）；
  - `# --- 分节 ---` 结构注释；
  - 来源 / 许可证 / "本文件由 xx 自动生成，勿手改"。
- docstring ≤ 2 行内容：做什么 + 关键约定。
- 不在代码里写方案对比和取舍叙述；要写就写进 docs/。

## 九、已知问题（2026-11-28 审查结论）

1. **v2.3 编码器未接线**：`run_train_v2.py` 建网没传 `static_dim=STATIC_DIM_V23`，`encode_static_v23` 目前是死代码；启用即架构变更，旧 241 维权重无法直接 resume。
2. 默认 `ckpt_path = ckpt/qnet_v22.pt` 与 v2.3 架构不符；resume 老权重会得到 torch 原始 shape mismatch 报错，建议 resume 前校验 head 输入宽度给出清晰提示。
3. `Game(seed)` 与探索 `random.Random(seed)` 同 seed——发牌序列与 ε 探索决策相关（影响小，可给探索 RNG 换派生 seed）。
4. `douzero_prob > 0` 但 `baselines/douzero_WP/` 缺失时，worker 启动即死，主循环要等 120 秒才报错；建议主进程启用前先 fail-fast 检查目录。
5. v1 `collector.py` 对手局把冻结对手的 (s,a,G) 也收进训练集（v1 遗留设计，v2 已修正）；只要 v1 不再用就无影响。
6. 生成物 `douzero_eval_report.html`（≈1 MB）建议加入 `.gitignore`。

---

*维护约定：改了任何"合同"（维度、键名、样本结构、优先级、阈值），先改本文再改代码；本文与代码不一致时，以能跑通测试的那份为准，另一份立刻修。*
