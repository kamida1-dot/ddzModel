# 斗地主 AI（DDZ · RL）

从零自博弈训练斗地主 AI（DMC 风格 Q 学习 + LSTM 历史建模），接入 DouZero 公开预训练权重做剧本对练；训练成果可导出为纯 numpy / 纯 JS 前向，落到桌面程序、浏览器和安卓 APK。

> ## 📌 两个重要入口
>
> | 入口 | 位置 | 说明 |
> |---|---|---|
> | **📖 项目规则总览** | [docs/rules.md](ddz/docs/rules.md) | 整体思路、各模块合同、注释规范、已知问题——改代码前先读这个 |
> | **📈 实时面板** | 训练时运行 `python run_train_v2.py --live`，浏览器打开 `http://127.0.0.1:8126/` | 每 2 秒刷新：vs 随机 / vs 贪心胜率曲线 + **vs DouZero 双剧本实时胜率**（剧本 A 模型地主 / 剧本 B 模型双农民，含全 DouZero 基线与 final 复测标记） |

## 快速开始

```bash
cd ddz
python -m pytest tests -q            # 跑全量测试（205 个）

# 训练（--live 起实时面板，端口被占会自动换，地址看日志）
python run_train_v2.py 3000000 --live --resume --douzero-prob 0.3
```

## 目录结构

```
ddz/
├── docs/rules.md          # 项目规则总览（整体思路在前）
├── env/                   # 环境状态机（发牌 / 牌型 / 整局）
├── encoding*.py           # 状态编码（静态块 169 → 210 → 241 → 1051）
├── model*.py / lite_net*.py   # torch 网络 / 纯 numpy 前向（零 torch）
├── agents/                # random / greedy / LSTM 玩家 / DouZero 适配层
├── train/                 # 采集 / 缓冲 / λ-return 训练 / 多进程调度
├── run_train_v2.py        # 训练入口（异步采集 + 评估 + 断点续跑）
├── evaluation/ live.py    # 评估与实时面板
└── android_app/           # JS 权重导出 + APK 重打包 + 网页前端
```

## 数据与报告

- `report/live_v2.json` —— 实时面板数据（自博弈评估曲线）
- `report/douzero_data.js` —— vs DouZero 双剧本评估点（每 10 万局刷新，重写时自动保留 final 复测点）
- `douzero_eval_report.html` —— 专项评估静态报告（2026-10-20 口径）

## 测试

```bash
python -m pytest tests -q
```
