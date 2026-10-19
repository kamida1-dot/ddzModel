# 斗地主强化学习系统 · 纯数学参考

> 本文档是 `ddz/` 目录下整套代码的数学表达——用公式、向量空间、概率框架重写
> 每一行逻辑。不出现任何 Python 变量名、任何模块名、任何 API 调用。
>
> 版本跨度：v1（MLP + 固定窗口 + 同步采集）→ v2.0（LSTM + 公共序列 + 异步多进程）
> → v2.1（追加人类基本功四块特征）。
>
> 记号约定：
>
> | 记号 | 含义 |
> |------|------|
> | $\mathbb{R}^d$ | 维度 $d$ 的实向量空间 |
> | $\mathbf{x} \in \mathbb{R}^{d}$ | 列向量；用粗体小写 |
> | $X \in \mathbb{R}^{m \times n}$ | 矩阵；用粗体大写 |
> | $\odot$ | 逐元素乘法（Hadamard） |
> | $\circ$ | 函数复合 |
> | $\boldsymbol{0}_d$ | $d$ 维零向量 |
> | $\boldsymbol{e}_i \in \mathbb{R}^m$ | 第 $i$ 分量为 1 其余为 0 的 one-hot 向量 |
> | $\mathbb{1}[\mathcal{P}]$ | 指示函数，命题 $\mathcal{P}$ 为真取 1 否则 0 |
> | $\|x\|_0$ | L0 范数（非零分量个数） |
> | $\text{ReLU}(x) = \max(0, x)$ | 逐元素 ReLU |
> | $\sigma(x) = 1/(1+e^{-x})$ | Sigmoid |
> | $\gamma \in [0,1)$ | 折扣因子（$\gamma = 0.99$） |
> | $\theta$ | 神经网络全部可学习参数的集合 |
> | $z \in \mathbb{R}^3$ | 终局三家得分（地主胜 → $[+1, -1, -1]^T$；农民胜相反） |

---

## §1 游戏环境——有限状态马尔可夫决策过程

一局斗地主是一个有限时间步的 MDP $\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, P, R, \gamma, \mathcal{S}_0, \mathcal{S}_f \rangle$：

- **状态空间** $\mathcal{S}$：一局内所有合法局面。完整状态包含——
  - 三家手牌计数 $\mathbf{H}_p \in \mathbb{N}^{15}$，$p \in \{0,1,2\}$，$\sum_r H_p[r] \le 20$
  - 底牌计数 $\mathbf{B} \in \mathbb{N}^{15}$，$\sum_r B[r] = 3$
  - 当前行动者 $c \in \{0,1,2\}$
  - 上家出牌类型 $\ell$（含 $0=$PASS 表示新一轮领出）
  - 出牌流水 $\mathcal{H} = [(p_t, \mathbf{k}_t)]_{t=1}^T$，$T$ 是已进行的步数

- **动作空间** $\mathcal{A}$：合法出牌集合 $\mathcal{A}(s)$，由当前局面 $s$ 决定。每个动作是一个计数向量 $\mathbf{k} \in \mathbb{N}^{15}$，$\sum_r k[r] > 0$（领出）或 $\mathbf{k} = \boldsymbol{0}$（PASS，仅跟牌时可用）。

- **转移** $P(s_{t+1} | s_t, a_t)$：确定性规则——出牌扣除手牌、更新上家、轮转行动者、两家 PASS 则新一轮清空上家、出牌者出完手牌则终局。

- **奖励** $R(s_t, a_t, s_{t+1})$：每步即时奖励恒为 0；终局 $s_f$ 时唯一非零奖励——

  $$z_p = \begin{cases} +1 & \text{若玩家 } p \text{ 赢（地主赢 ∧ } p=\text{地主）∨（农民赢 ∧ } p \neq \text{地主）} \\ -1 & \text{否则} \end{cases}$$

- **初始分布** $\mathcal{S}_0$：均匀洗牌发牌 + 随机指定地主。
- **终止状态** $\mathcal{S}_f$：任意一家手牌清空。

### 1.1 计数向量与点数索引

全副 54 张牌，点数索引 $r \in \{0,1,\dots,14\}$：

| 索引 $r$ | 点数 | 总张数 |
|-----------|------|--------|
| 0~11      | 3,4,5,6,7,8,9,10,J,Q,K,A | 各 4 张 |
| 12        | 2    | 4 张 |
| 13        | 小王 | 1 张 |
| 14        | 大王 | 1 张 |

点数计数值 $v(r) = \begin{cases} r+3 & r \le 12 \\ 16 & r=13 \\ 17 & r=14 \end{cases}$，用于牌型比较。

### 1.2 出牌推进规则

给定局面 $s_t$ 和动作 $a_t = \mathbf{k}_t$：

1. **出牌**（$\|\mathbf{k}_t\|_1 > 0$）：
   - $\mathbf{H}_{c_t}[r] \leftarrow \mathbf{H}_{c_t}[r] - k_t[r]$ 对所有 $r$
   - 上家更新 $\ell \leftarrow \text{classify}(\mathbf{k}_t)$
   - 领出者 $\text{leader} \leftarrow c_t$
   - 行动者轮转 $c_{t+1} = (c_t + 1) \bmod 3$

2. **PASS**（$\mathbf{k}_t = \boldsymbol{0}$，仅在跟牌时可用）：
   - 若连续两次 PASS：$\ell \leftarrow 0$（新一轮），$c_{t+1} = \text{leader}$
   - 否则 $c_{t+1} = (c_t + 1) \bmod 3$

3. **终止判定**：$\|\mathbf{H}_{c_t}\|_1 = 0 \implies t_f = t$，$z$ 由地主身份决定。

---

## §2 牌型识别——分类树与比较序

### 2.1 classify：计数向量 → 类型三元组

给定 $\mathbf{k} \in \mathbb{N}^{15}$，$n = \|\mathbf{k}\|_1$，定义非零集合：

- $\mathcal{Q}(\mathbf{k}) = \{r : k[r] = 4\}$（四张点数集合）
- $\mathcal{T}(\mathbf{k}) = \{r : k[r] = 3\}$（恰好三张）
- $\mathcal{P}(\mathbf{k}) = \{r : k[r] = 2\}$（恰好一对）
- $\mathcal{S}(\mathbf{k}) = \{r : k[r] = 1\}$（恰好一张）

**连续判定**：$\text{Consecutive}(R) \iff \max R - \min R = |R| - 1$。

**classify 分类树**（深度优先）：

```
n = 0           → PASS
n = 1           → SINGLE, main = v(r₀), len = 1
n = 2
  |P| = 1       → PAIR, main = v(r_P), len = 1
  k[13]=1 ∧ k[14]=1 → ROCKET, main = 17, len = 1
n = 3           → TRIPLE, main = v(r_T), len = 1
n = 4
  |Q| = 1       → BOMB, main = v(r_Q), len = 1
  |T|=1 ∧ |S|≥1 → TRIPLE_ONE, main = v(r_T), len = 1
n = 5 ∧ |T|=1 ∧ |P|=1 → TRIPLE_PAIR, main = v(r_T), len = 1

len(Q) = 1
  n = 6         → FOUR_TWO, main = v(r_Q), len = 1（任意两单/对拆单）
  n = 8 ∧ |P|=2 → FOUR_TWO, main = v(r_Q), len = 2（两对）

len(S)=|nonzero| ∧ n≥5 ∧ Consecutive(S) ∧ max S ≤ 11
  → STRAIGHT, main = v(max S), len = n

len(P)=|nonzero| ∧ n≥6 ∧ Consecutive(P) ∧ max P ≤ 11
  → PAIR_STRAIGHT, main = v(max P), len = n/2

飞机族（对 body_pool = {r : k[r]=3 ∧ r≤11} 从长到短尝试连续段）
  纯飞机        rest = 0                 → PLANE, main = v(max seg), len = |seg|
  飞机带对       rest = 2g ∧ 剩余全成对  → PLANE_PAIR, main = v(max seg), len = g
  飞机带单       rest = g                  → PLANE_SINGLE, main = v(max seg), len = g
```

### 2.2 beats：比较函数

beats$(\ell_a, \ell_b) = \text{True}$ 当且仅当——

$$\ell_b = \text{PASS} \implies \text{True}$$
$$\ell_a = \text{ROCKET} \land \ell_b \neq \text{ROCKET} \implies \text{True}$$
$$\ell_a = \text{BOMB} \land \ell_b \notin \{\text{BOMB, ROCKET}\} \implies \text{True}$$
$$\ell_a.\text{type} = \ell_b.\text{type} \land \ell_a.\text{len} = \ell_b.\text{len} \land \ell_a.\text{main} > \ell_b.\text{main}$$

### 2.3 legal_moves：合法动作枚举

给定手牌 $\mathbf{H}_c$ 和上家 $\ell$，输出集合 $\mathcal{A}(\mathbf{H}_c, \ell)$。

**领出**（$\ell = 0$）：从 $\mathbf{H}_c$ 枚举所有能组成合法牌型的 $\mathbf{k}$。

**跟牌**（$\ell \neq 0$）：领出集合 $\setminus$ 不能 beats $\ell$ 的那些 $\cup$ {PASS}。

枚举顺序：单张→对子→三张→炸弹→王炸→三带一→三带对→顺子→连对→四带二→飞机族。

---

## §3 状态与动作编码——从局面到向量空间

### 3.1 _to_matrix：计数 → 15×4 摊平

$$\phi_{\text{flatten}}(\mathbf{c} \in \mathbb{N}^{15}) \in \mathbb{R}^{60}$$

$$\phi_{\text{flatten}}(\mathbf{c})[4r + k] = \mathbb{1}[k < c[r]], \quad r \in \{0,\dots,14\},\ k \in \{0,1,2,3\}$$

语义：每个点数 4 张槽位，$c[r] = 3 \implies$ 该行 $[1,1,1,0]$。

### 3.2 动作编码 $\phi_a(\mathbf{k}, \ell) \in \mathbb{R}^{90}$

$$\phi_a(\mathbf{k}, \ell) = \boldsymbol{e}_{\ell.\text{type}}^{\top} \oplus \boldsymbol{e}_{\ell.\text{rank}}^{\top} \oplus \left[\frac{\ell.\text{len}}{12}\right] \oplus \phi_{\text{flatten}}(\mathbf{k})$$

- $\boldsymbol{e}_{\ell.\text{type}} \in \mathbb{R}^{14}$：类型 one-hot，下标 = `ComboType` 枚举值
- $\boldsymbol{e}_{\ell.\text{rank}} \in \mathbb{R}^{15}$：主点数 one-hot；PASS 的 rank=0，查不到则全 0
- $\phi_{\text{flatten}}(\mathbf{k}) \in \mathbb{R}^{60}$：具体牌面（**这是 v2 补的，v1 只有前 30 维**）

### 3.3 v1 状态编码 $\phi_s^{v1}(s, p) \in \mathbb{R}^{445}$

7 块顺序拼接：

| # | 块 | 维度 | 公式 |
|---|-----|------|------|
| 1 | 自己手牌 | 60 | $\phi_{\text{flatten}}(\mathbf{H}_p)$ |
| 2 | 已出牌（累加） | 60 | $\phi_{\text{flatten}}\left(\sum_{t} \mathbf{k}_t\right)$ |
| 3 | 底牌 | 15 | $[B[r]/4]_{r=0}^{14}$ |
| 4 | 上家出牌 | 90 | $\phi_a(\mathbf{k}_{\text{last}}, \ell)$；新一轮按 PASS 编码 |
| 5 | 三家剩几张 | 3 | $[\|\mathbf{H}_p\|_1/20,\ \|\mathbf{H}_{(p+1)\bmod 3}\|_1/20,\ \|\mathbf{H}_{(p+2)\bmod 3}\|_1/20]$ |
| 6 | 出牌流水（最近 12 手） | 216 | 见下 |
| 7 | 是否地主 | 1 | $\mathbb{1}[p = \text{landlord}]$ |

**块 6 流水**（216 维 = 12 × 18）：

$$\phi_{\text{seq}}(\mathcal{H}, p)[i] = \left[\underbrace{k_{t-12+i}[r]/4}_{r=0}^{14},\ \underbrace{\mathbb{1}[(p_t - p) \bmod 3 = s]}_{s=0}^{2}\right]$$

语义：最近 12 手（旧→新），每手 15 维点数计数/4 + 3 维相对座位 one-hot；补位行全 0（与真 PASS 区分——真 PASS 的座位位有 1）。

### 3.4 v2.0 静态块 $\phi_{\text{static}}^{v2.0}(s, p) \in \mathbb{R}^{169}$

与 v1 的区别：**去掉块 6 流水窗口**（LSTM 自己读），其余相同。

| # | 块 | 维度 | 公式 |
|---|-----|------|------|
| 1 | 自己手牌 | 60 | $\phi_{\text{flatten}}(\mathbf{H}_p)$ |
| 2 | 底牌 | 15 | $[B[r]/4]$ |
| 3 | 上家出牌 | 90 | $\phi_a(\mathbf{k}_{\text{last}}, \ell)$ |
| 4 | 三家剩几张 | 3 | 同 v1 块 5 |
| 5 | 是否地主 | 1 | 同 v1 块 7 |

### 3.5 v2.1 静态块 $\phi_{\text{static}}^{v2.1}(s, p) \in \mathbb{R}^{210}$

= v2.0 基础 168 维 + 角色位 + 4 块追加特征（合计 41 维）。

#### 追加 1：剩余未知牌 $\phi_{\text{unknown}}(s, p) \in \mathbb{R}^{15}$

$$\phi_{\text{unknown}}[r] = \frac{\tau[r] - H_p[r] - \sum_t k_t[r]}{\tau[r]}$$

其中 $\tau[r]$ 是全副牌该点数张数（$\tau[0\!\sim\!12]=4,\ \tau[13]=1,\ \tau[14]=1$）。

**数学含义**：归一化的"外面还剩几张"——人类记牌的核心信号，可以从公开信息直接算出，但让 LSTM 从几十帧里自己聚合出这个量非常吃样本。

#### 追加 2：威胁度 $\phi_{\text{threat}}(s, p) \in \mathbb{R}^{15}$

对每个座位 $s \in \{0,1,2\}$（固定 $[自己, 下家, 上家]$），4 档位 + 1 队友标记：

$$\text{lvl}(n) = \begin{cases} 0 & n > 5 \\ 1 & 3 \le n \le 5 \\ 2 & n = 2 \\ 3 & n = 1 \end{cases}$$

$$\phi_{\text{threat}}^{(s)} = \underbrace{\boldsymbol{e}_{\text{lvl}(\|\mathbf{H}_s\|_1)}^\top}_{\in \mathbb{R}^4} \oplus \underbrace{\mathbb{1}[\text{landlord} \neq p \land s \neq p \land s \neq \text{landlord}]}_{\in \mathbb{R}^1}$$

**数学含义**：离散档位比 v1 里 3 个连续标量（$/20$）粒度更细，配合队友标记，把"配合"套路显式化。

#### 追加 3：牌权/节奏 $\phi_{\text{tempo}}(s, p) \in \mathbb{R}^3$

$$\phi_{\text{tempo}} = \left[\begin{array}{c} \mathbb{1}[\ell = 0] \\ \mathbb{1}[p_{\text{last}} = p] \\ \min(\text{streak}, 10)/10 \end{array}\right]$$

其中 $\text{streak}$ 是玩家 $p$ 连续出牌的手数（从 $\mathcal{H}$ 尾部反查）。

**数学含义**：把人类"出牌权 > 盲目出牌"经验显式化。

#### 追加 4：手牌结构 $\phi_{\text{struct}}(s, p) \in \mathbb{R}^{8}$

对 $\mathbf{H}_p$：

$$\begin{aligned}
\text{singles} &= \sum_r \mathbb{1}[H_p[r] = 1],\quad \text{pairs} = \sum_r \mathbb{1}[H_p[r] = 2], \\
\text{triples} &= \sum_r \mathbb{1}[H_p[r] = 3],\quad \text{quads} = \sum_r \mathbb{1}[H_p[r] = 4], \\
\text{best\_run} &= \max_{0 \le i \le j \le 11} (j - i + 1) \cdot \mathbb{1}[\forall k \in [i,j]: H_p[k] \ge 1], \\
\text{twos} &= H_p[12],\quad \text{jokers} = H_p[13] + H_p[14], \\
\text{control} &= H_p[11] + H_p[12] + H_p[13] + H_p[14].
\end{aligned}$$

$$\phi_{\text{struct}} = \left[\frac{\text{singles}}{20},\ \frac{\text{pairs}}{20},\ \frac{\text{triples}}{20},\ \frac{\text{quads}}{20},\ \frac{\text{best\_run}}{12},\ \frac{\text{twos}}{4},\ \frac{\text{jokers}}{2},\ \frac{\text{control}}{8}\right]$$

**数学含义**：原始计数矩阵给"有哪些牌"，但没给"这些牌能组成什么形状"——结构向量是形状特征的粗代理。

### 3.6 动作帧 $\phi_f(p, \mathbf{k}, \ell, l) \in \mathbb{R}^{93}$

给 LSTM 读的帧：

$$\phi_f = \phi_a(\mathbf{k}, \ell) \oplus \boldsymbol{e}_{(p - l) \bmod 3}^{\top}$$

其中 $l$ 是地主座位。语义：出了什么牌（90 维）+ 谁出的（3 维 one-hot）。

### 3.7 存储记录 $\phi_r(p, \mathbf{k}, \ell, l) \in \mathbb{R}^{21}$

采集时存这个，训练时由它还原帧：

$$\phi_r = \boldsymbol{e}_{(p - l) \bmod 3}^{\top} \oplus \mathbf{k} \oplus [\ell.\text{type},\ \ell.\text{main},\ \ell.\text{len}]$$

**关键设计决策**：还原帧时**不做二次 classify**——像 `333444555` 这种多解牌型，classify 可能给出另一种解释（纯飞机 vs 飞机带单），一旦还原出的帧和采集时喂给 LSTM 的不一样，训练与推理就悄悄错开。

---

## §4 Q 网络——从向量到分数

### 4.1 v1 MLP：$Q_\theta: \mathbb{R}^{535} \to \mathbb{R}$

$$\begin{aligned}
\mathbf{h}^{(0)} &= \phi_s^{v1}(s, p) \oplus \phi_a(\mathbf{k}, \ell) \in \mathbb{R}^{535} \\
\mathbf{h}^{(1)} &= \text{ReLU}(W_1 \mathbf{h}^{(0)} + \mathbf{b}_1) \in \mathbb{R}^{512} \\
\mathbf{h}^{(2)} &= \text{ReLU}(W_2 \mathbf{h}^{(1)} + \mathbf{b}_2) \in \mathbb{R}^{512} \\
\mathbf{h}^{(3)} &= \text{ReLU}(W_3 \mathbf{h}^{(2)} + \mathbf{b}_3) \in \mathbb{R}^{512} \\
Q_\theta(s, a) &= W_4 \mathbf{h}^{(3)} + b_4 \in \mathbb{R}
\end{aligned}$$

参数规模：$859{,}500$（= $535 \times 512 + 512 + 512 \times 512 + 512 + 512 \times 512 + 512 + 512 \times 1 + 1$）。

### 4.2 v2 LSTM + MLP：$\text{LSTM}_\phi(\cdot) + \text{Head}_\psi(\cdot)$

#### LSTM 记忆编码

给定公共动作历史 $\mathcal{F} = [\phi_f^{(1)}, \phi_f^{(2)}, \dots, \phi_f^{(T)}]$，每个 $\phi_f^{(t)} \in \mathbb{R}^{93}$：

$$\mathbf{h}^{(t)}_i = \sigma\left(W_{ih} [\mathbf{x}^{(t)}; \mathbf{h}^{(t-1)}] + \mathbf{b}_{ih}\right) \odot \mathbf{c}^{(t-1)} + \sigma\left(W_{fh} [\mathbf{x}^{(t)}; \mathbf{h}^{(t-1)}] + \mathbf{b}_{fh}\right) \odot \tanh\left(W_{gh} [\mathbf{x}^{(t)}; \mathbf{h}^{(t-1)}] + \mathbf{b}_{gh}\right)$$

$$\mathbf{c}^{(t)} = \sigma\left(W_{oh} [\mathbf{x}^{(t)}; \mathbf{h}^{(t-1)}] + \mathbf{b}_{oh}\right) \odot \tanh\left(\mathbf{h}^{(t)}_i\right)$$

门序：**输入门 $i$ → 遗忘门 $f$ → 候选门 $g$ → 输出门 $o$**（PyTorch 约定）。

$$\mathbf{x}^{(t)} = \phi_f^{(t)} \in \mathbb{R}^{93}, \quad \mathbf{h}^{(t)} \in \mathbb{R}^{128}, \quad \mathbf{c}^{(t)} \in \mathbb{R}^{128}$$

初始 $\mathbf{h}^{(0)} = \boldsymbol{0}_{128},\ \mathbf{c}^{(0)} = \boldsymbol{0}_{128}$。最终记忆向量 $\mathbf{m} = \mathbf{h}^{(T)} \in \mathbb{R}^{128}$。

**变长处理**：用 `pack_padded_sequence` 把变长序列（不同玩家历史长度不同）一次喂进 LSTM——长度为 0 的开局步直接返回 $\boldsymbol{0}_{128}$。

**训练/推理一致性**：推理和训练都**从零重算整条序列**（不做增量维护 $(\mathbf{h}, \mathbf{c})$）。序列只有几十帧，LSTM 开销 ≈ 候选动作 MLP 的 3%，路径唯一，杜绝了"训练目标来自 A 策略、实际执行的是 B 策略"的自我欺骗。

#### 打分头

$$\begin{aligned}
\mathbf{z}^{(0)} &= \phi_{\text{static}}^{v2}(s, p) \oplus \mathbf{m} \oplus \phi_a(\mathbf{k}, \ell) \in \mathbb{R}^{d_{\text{static}} + 128 + 90} \\
\mathbf{z}^{(1)} &= \text{ReLU}(W_1 \mathbf{z}^{(0)} + \mathbf{b}_1) \in \mathbb{R}^{512} \\
\mathbf{z}^{(2)} &= \text{ReLU}(W_2 \mathbf{z}^{(1)} + \mathbf{b}_2) \in \mathbb{R}^{512} \\
\mathbf{z}^{(3)} &= \text{ReLU}(W_3 \mathbf{z}^{(2)} + \mathbf{b}_3) \in \mathbb{R}^{512} \\
Q_\theta(s, a) &= W_4 \mathbf{z}^{(3)} + b_4 \in \mathbb{R}
\end{aligned}$$

v2.0 的 $d_{\text{static}} = 169$，头输入维度 $169 + 128 + 90 = 387$；v2.1 的 $d_{\text{static}} = 210$，头输入维度 $428$。

**推理时的批处理**：同一个局面 $(\phi_{\text{static}}, \mathbf{m})$ 广播到所有 $|\mathcal{A}(s)|$ 个候选动作，拼成 $[N, d_{\text{head}}]$ 一次前向，取 $\arg\max_{a \in \mathcal{A}(s)} Q_\theta(s, a)$。

---

## §5 蒙特卡洛回报折算——DMC 的数学心脏

### 5.1 回报定义

一局长度 $N$，终局三家得分 $\mathbf{z} = [z_0, z_1, z_2]^\top \in \{-1, +1\}^3$。

第 $i$ 步（$i = 0, 1, \dots, N-1$，从发完牌开始计）做出决策的玩家是 $p_i$，该局末局的终局得分是 $z_{p_i}$。

**蒙特卡洛目标**（不 bootstrapping，直接用实际终局结果当目标）：

$$G_i = \gamma^{N-1-i} \cdot z_{p_i}$$

**反向累乘计算**（更简洁且不易算错下标）：

$$\text{mult} \leftarrow 1.0$$
$$\text{for } i \text{ from } N-1 \text{ down to } 0:$$
$$\quad G_i \leftarrow \text{mult} \cdot z_{p_i}$$
$$\quad \text{mult} \leftarrow \text{mult} \cdot \gamma$$

**下标自查**：$i = N-1$（终局那一步）mult = 1 → $G_{N-1} = z_{p_{N-1}}$（不打折）✓；往前每退一步多乘一次 $\gamma$ ✓。

### 5.2 为什么只对"实际执行的那个动作"算损失

一条样本 = $(\phi_s^{v1}(s_i, p_i), \phi_a(\mathbf{k}_i, \ell_i), G_i)$。$G_i$ 是"出了 $\mathbf{k}_i$ 之后真实发生的结果"，天然只对应 $(s_i, a_i)$ 这一个组合。候选动作里其他那些没被执行的，我们没有它们的回报。

这是 DMC 与 DQN 的关键区别：DQN 用 $\max_{a'} Q(s', a')$ bootstrapping，需要对所有候选动作估计 Q 值；DMC 直接用终局结果当目标，只对实际执行的那个动作拟合。

---

## §6 训练循环——从样本到参数更新

### 6.1 损失函数

$$\mathcal{L}(\theta) = \frac{1}{B} \sum_{i=1}^B \left( Q_\theta(x_i) - G_i \right)^2$$

其中 $x_i$ 是拼接后的输入向量（v1: $\phi_s^{v1} \oplus \phi_a$；v2: $\phi_{\text{static}} \oplus \text{LSTM}(\mathcal{F}) \oplus \phi_a$）。

### 6.2 Adam 更新

对每个参数张量 $W \in \theta$，梯度 $\mathbf{g} = \nabla_W \mathcal{L}$，一阶矩 $\mathbf{m}$、二阶矩 $\mathbf{v}$：

$$\mathbf{m} \leftarrow \beta_1 \mathbf{m} + (1 - \beta_1) \mathbf{g}$$
$$\mathbf{v} \leftarrow \beta_2 \mathbf{v} + (1 - \beta_2) \mathbf{g} \odot \mathbf{g}$$
$$\hat{\mathbf{m}} \leftarrow \mathbf{m} / (1 - \beta_1^t),\quad \hat{\mathbf{v}} \leftarrow \mathbf{v} / (1 - \beta_2^t)$$
$$W \leftarrow W - \alpha \cdot \hat{\mathbf{m}} / (\sqrt{\hat{\mathbf{v}}} + \epsilon)$$

默认 $\beta_1 = 0.9,\ \beta_2 = 0.999,\ \alpha = 10^{-4},\ \epsilon = 10^{-8}$。

**Adam 只在 `__init__` 里建一次并持久化**，update 里不重建——否则动量 $\mathbf{m}, \mathbf{v}$ 每步清零，相当于退化成 SGD。

### 6.3 缓冲区——滑动窗口对抗样本陈旧化

定容量 $C$ 的 FIFO 队列。第 $j$ 条样本的时间戳 $t_j$。

$$\text{Buffer} = \{j : t_j \in [t_{\text{now}} - \Delta T, t_{\text{now}}]\}$$

满了从最旧开始丢。定期全清空（每 5000 局）。

**为什么需要清空**：权重一更新，旧样本里的回报目标 $G$ 就不再对应"当前权重下的状态"了（off-policy 陈旧化）。滑动窗口 + 定期清空是对抗手段。

### 6.4 ε-greedy 探索

$$\varepsilon(e) = \varepsilon_{\text{start}} + \min(1, e / N_{\text{decay}}) \cdot (\varepsilon_{\text{end}} - \varepsilon_{\text{start}})$$

v1 默认 $\varepsilon_{\text{start}} = 0.05 \to \varepsilon_{\text{end}} = 0.01$（5000 局内衰减）；
v2 默认 $\varepsilon_{\text{start}} = 0.15 \to \varepsilon_{\text{end}} = 0.02$（20 万局内衰减，按百万局量级拉长）。

---

## §7 自博弈采集——三家共用 vs 对手池

### 7.1 纯自博弈

三家都用当前网络 $\theta_{\text{current}}$：

$$\text{seat\_nets} = [\theta_{\text{current}}, \theta_{\text{current}}, \theta_{\text{current}}]$$

问题：我变强对手立刻同步变强，两个策略一起漂移（共同适应）。典型症状是策略循环（今天克昨天）或一起塌到某个局部套路。

### 7.2 对手池——冻结历史快照

容量 $K = 8$ 的池子 $\mathcal{P} = \{\theta_{t_1}, \theta_{t_2}, \dots, \theta_{t_K}\}$，每 500 局 snapshot 一份当前权重。

以 $\rho_{\text{opp}} = 0.3$ 的概率这一局变成**对手局**：

$$\text{seat\_nets}[p] = \begin{cases} \theta_{\text{current}} & p = p_{\text{learner}} \sim \text{Uniform}(\{0,1,2\}) \\ \theta_{\text{frozen}} \sim \text{Uniform}(\mathcal{P}) & \text{otherwise} \end{cases}$$

其余情况三家都用当前网络（纯自博弈）。

**数学含义**：梯度不只朝"打败此刻的自己"走，还要兼顾"不被过去的自己打崩"。冻结快照是固定靶，打破了共同适应环路。

---

## §8 多进程异步采集——吞吐 × 1.5

### 8.1 同步 vs 异步

**同步 ActorPool**：下发一轮 $N_{\text{workers}}$ 个任务 → 阻塞等全部回传 → 训练 → 再下发。训练那段时间所有 worker 空转。

**异步 AsyncCollector**：后台线程持续保持 $N_{\text{in\_flight}} = \max(2 \cdot N_{\text{workers}}, 8)$ 个任务在飞。回传了就顺手补新任务。主线程随时 `drain()` 一把已完成的样本去训练。两者重叠。

### 8.2 陈旧度分析

任务里带的是"下发那一刻"的权重快照 $\theta_{\text{dispatched}}$，所以 worker 回传的样本对应的 Q 值来自 $\theta_{\text{dispatched}}$，而训练用的是 $\theta_{\text{now}}$。

**最大陈旧度**：最坏情况落后 $N_{\text{in\_flight}} \times N_{\text{episodes\_per\_job}}$ 局。

v2 默认 $N_{\text{workers}} = 12$（自动：CPU 核数 − 8 留核给主进程/系统），$N_{\text{episodes\_per\_job}} = 6$，$N_{\text{in\_flight}} = 24$ → 最大落后 $24 \times 6 = 144$ 局。

相对一晚上几百万局的训练，$\rho_{\text{staleness}} = 144 / 2{,}000{,}000 = 7.2 \times 10^{-5}$，可忽略。

### 8.3 权重广播

**不是每局都传**：`state_dict` ≈ 3 MB，按 150 局/秒算就是 500 MB/s 的 pickle 流量。按 2000 局一块（chunk）下发：一个任务 = (权重快照, 起始 seed, 局数, ε, 对手概率)。

---

## §9 评估——固定参照物

### 9.1 随机基线

$\pi_{\text{rand}}(s) = \text{Uniform}(\mathcal{A}(s))$：从所有合法动作里均匀随机挑一个。

### 9.2 贪心基线

$\pi_{\text{greedy}}(s)$：能出就出最小牌，留炸弹/王炸到最后。是固定不变、可复现的参照物。

### 9.3 评估协议

1. **固定 seed** $\times i \times 1000$：每次评估面对同一批牌局，前后可比
2. **座位轮换**：第 $i$ 局模型坐 $i \bmod 3$ 位，地主和农民都经历
3. **分角色统计**：地主/农民基准天差地别，混在一起会被座位比例扭曲

胜负判定（座位轮换时）：

$$\text{won}(\text{winner}, \text{landlord}, \text{seat}) = \begin{cases} \mathbb{1}[\text{winner} = \text{seat}] & \text{seat} = \text{landlord} \\ \mathbb{1}[\text{winner} \neq \text{landlord}] & \text{seat} \neq \text{landlord} \end{cases}$$

---

## §10 数值对齐——JS 推理 ↔ PyTorch 推理

### 10.1 权重格式

PyTorch `.pt` → numpy `.npz` → JS base64 float32 小端：

$$w_{\text{js}}[k] = \text{base64}(\text{to\_bytes}(\text{float32} \mapsto \text{little-endian}))$$

JS 侧还原：`Float32Array` 从 `atob(base64)` 得到的字节串按 4 字节切片。

### 10.2 LSTM 门序

PyTorch `nn.LSTM` 的权重布局：

$$\begin{aligned}
W_{ih} &= [W_i;\ W_f;\ W_g;\ W_o] \in \mathbb{R}^{4H \times D} \\
W_{hh} &= [U_i;\ U_f;\ U_g;\ U_o] \in \mathbb{R}^{4H \times H} \\
\mathbf{b}_{ih} &= [\mathbf{b}_i;\ \mathbf{b}_f;\ \mathbf{b}_g;\ \mathbf{b}_o] \in \mathbb{R}^{4H} \\
\mathbf{b}_{hh} &= [\mathbf{c}_i;\ \mathbf{c}_f;\ \mathbf{c}_g;\ \mathbf{c}_o] \in \mathbb{R}^{4H}
\end{aligned}$$

四块按 **输入门 $i$ → 遗忘门 $f$ → 候选门 $g$ → 输出门 $o$** 排列。

### 10.3 数值一致性验证

训练侧逐位前向 vs 推理侧增量记忆，逐条检查：

| 检查项 | 误差阈值 |
|--------|----------|
| 静态块逐位 | ≤ 3.33e-8 |
| 帧逐位 | ≤ 3.33e-8 |
| LSTM 记忆向量 | ≤ 1.02e-7 |
| Q 值 | ≤ 6.40e-7 |

**NaNs 漏检风险**：`Math.abs(NaN - x)` 返回 NaN，而 `NaN > m` 恒为 false。`maxDiff` 必须加 `if (!isFinite(d)) return Infinity`。

---

## §11 值校准诊断——蒙特卡洛真值 vs 网络 Q 值

### 11.1 校准夹具生成

固定一批局面 $s$ 和候选动作 $a \in \mathcal{A}(s)$，每个 $(s, a)$ 跑 2000 次蒙特卡洛得到真值 $\hat{G}(s, a)$。

### 11.2 校准指标

$$\text{MSE} = \frac{1}{M} \sum_{m=1}^M \left( Q_\theta(s_m, a_m) - \hat{G}(s_m, a_m) \right)^2$$

$$\text{Corr} = \frac{\sum_m (Q - \bar{Q})(\hat{G} - \overline{\hat{G}})}{\sqrt{\sum_m (Q - \bar{Q})^2 \cdot \sum_m (\hat{G} - \overline{\hat{G}})^2}}$$

$$\text{Match} = \frac{1}{M} \sum_m \mathbb{1}\left[\arg\max_a Q_\theta(s_m, a) = \arg\max_a \hat{G}(s_m, a)\right]$$

### 11.3 v2.0 → v2.1 校准对比（349 个夹具）

| 指标 | v2.0 (169 维) | v2.1 (210 维) | 变化 |
|------|---------------|---------------|------|
| MSE vs 随机真值 | 0.2995 | 0.1635 | ↓ 46% |
| 相关系数 | 0.4713 | 0.5694 | ↑ 21% |
| 首选一致率 | 31.2% | 38.8% | ↑ 24% |

**结论**：平台期真因是值函数未校准（缺基本功维度），不是局数不够。

---

## §12 训练超参总表

### v1 默认

| 参数 | 值 | 含义 |
|------|----|------|
| $\alpha$ (lr) | 1e-3 | 学习率 |
| $B$ (batch) | 256 | 每批样本数 |
| $\gamma$ | 0.99 | 折扣因子 |
| $\varepsilon_{\text{start}} \to \varepsilon_{\text{end}}$ | 0.05 → 0.01 | 探索率衰减 |
| $N_{\text{decay}}$ | 5000 | ε 衰减到几局内 |
| $C_{\text{buf}}$ | 200,000 | 缓冲区容量 |
| $N_{\text{clear}}$ | 2000 | 每多少局清空 buffer |
| $\rho_{\text{opp}}$ | 0.0 | 对手池概率（v1 未启用） |
| $K_{\text{pool}}$ | 8 | 对手池容量 |

### v2 默认

| 参数 | 值 | 含义 |
|------|----|------|
| $\alpha$ (lr) | 1e-4 | 学习率 |
| $B$ (batch) | 512 | 每批样本数（v2 更大） |
| $\gamma$ | 0.99 | 折扣因子 |
| $\varepsilon_{\text{start}} \to \varepsilon_{\text{end}}$ | 0.15 → 0.02 | 探索率（更激进） |
| $N_{\text{decay}}$ | 200,000 | ε 衰减（拉长到百万局量级） |
| $C_{\text{buf}}$ | 120,000 | 缓冲区（样本带序列，单条更大） |
| $N_{\text{clear}}$ | 5,000 | 清空间隔 |
| $\rho_{\text{opp}}$ | 0.3 | 对手池概率（v2 启用） |
| $K_{\text{pool}}$ | 8 | 对手池容量 |
| $N_{\text{workers}}$ | 自动（CPU − 8） | 采集进程数 |
| $N_{\text{episodes\_per\_update}}$ | 8 | 每多少局做一次参数更新 |
| $N_{\text{broadcast}}$ | 2,000 | 每多少局广播权重 |

---

## §13 实验对局数建议

| 实验类型 | 对局数 | 物理时间（150 局/秒） | 判据 |
|----------|--------|----------------------|------|
| 短验证（跑通/不 crash） | 5 万 | ≈ 5.5 分钟 | 看 loss 下降 |
| 长周期 | 20 万 | ≈ 22 分钟 | 看评估曲线 |
| 特征/超参 A/B | 20~30 万 | ≈ 22~33 分钟 | MSE/相关（方差极小） |
| 算法级改动 | 100~200 万 | ≈ 1.8~3.7 小时 | 胜率曲线做最终确认 |

**判据优先级**：校准 MSE/相关（方差极小，几百局就能看出差异）> 胜率曲线（噪声大，至少 150 局评估）。
