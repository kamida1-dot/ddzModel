# 跨语言规则自校验

用真实 Python 引擎生成夹具，再用浏览器版 `assets/js/engine.js` 重算并逐项比对，保证手机上跑的是模型被训练的那个游戏。

在 `ddz/android_app/` 目录下一条命令跑完：

```bash
python tools/gen_fixtures.py && node tools/crosscheck.js
```

（`gen_fixtures.py` 只读取 `ddz/env/` 下的 Python 引擎并序列化结果，不改动任何已有 `.py` 文件。）
