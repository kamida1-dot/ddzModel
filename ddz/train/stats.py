"""训练实时数据 —— 把当前进度写成一份 JSON 快照，供本地面板轮询。

为什么用"写文件"当传输方式：
    训练跑在 python 进程里，面板跑在浏览器里，两者是隔离的。用文件当信箱最省事：
    训练每写完一次，面板下一次轮询就拿到最新值。没有队列、没有依赖、没有额外进程，
    而且哪怕训练中途崩了，已经落盘的数据还在，随时能看到进度。

两类写入（面板上的两类信息）：
    update_latest()：更新顶部那几个"每秒都在变"的数字（局数 / ε / 近期 loss / 缓冲区）
    add_point()    ：追加剧数-胜率曲线上的一个采样点（评估点，比较贵，间隔大）

原子写：先写同目录临时文件再 os.replace 覆盖。
    os.replace 在同一文件系统内是原子操作，因此浏览器永远不会读到"写了一半"的 JSON。
"""
import json
import os
import tempfile
import time
from datetime import datetime


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class LiveStats:
    """一份内存快照 + 落盘。字段随用随加，面板按需读取。"""

    FLUSH_RETRIES = 5              # 落盘失败时的短重试次数（见 flush 的说明）

    def __init__(self, path, total_episodes=None, config=None):
        self.path = path
        self.dropped = 0           # 面板数据被跳过的次数（只用于提示，不影响训练）
        self.data = {
            "started_at": _now(),
            "updated_at": _now(),
            "status": "running",          # running / done
            "total_episodes": total_episodes,
            "config": config or {},
            "latest": {},                 # 顶部实时数字
            "points": [],                 # 评估点（画曲线用）
        }
        self.flush()

    def update_latest(self, **fields):
        """更新顶部实时数字（局数、epsilon、近期 loss、缓冲区长度…）。"""
        self.data["latest"].update(fields)
        self.flush()

    def add_point(self, **fields):
        """追加一个评估点。字段名由调用方定，面板按约定名读取。"""
        self.data["points"].append(fields)
        self.flush()

    def finish(self):
        """训练正常结束：把状态改成 done，面板据此显示"已结束"。"""
        self.data["status"] = "done"
        self.flush()

    def flush(self):
        """原子写一份快照 —— 失败不能连累训练。

        Windows 的坑：os.replace 在目标文件被任何进程**瞬时占用**时（杀毒扫描、
        索引器、或另一个写同一路径的进程）会抛 PermissionError。这个异常一旦冒到
        主循环，就会把整轮训练打断（实测发生过：白跑一整晚）。
        所以这里短重试几次；仍不成就**吞掉并计数** —— 面板数据丢了没关系，训练不能停。

        注意只吞 OSError（环境性失败）。像"字段不可 JSON 序列化"这种真 bug 照旧
        往上抛，不能让它藏在"面板无所谓"的借口里。
        """
        self.data["updated_at"] = _now()
        d = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(d, exist_ok=True)
        last_err = None
        for attempt in range(self.FLUSH_RETRIES):
            fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(self.data, f, ensure_ascii=False)
                os.replace(tmp, self.path)
                return
            except OSError as e:                      # 环境性失败（占用等）：重试
                last_err = e
                if os.path.exists(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
                time.sleep(0.05 * (attempt + 1))
            except BaseException:                     # 真 bug：清理临时文件后照常抛
                if os.path.exists(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
                raise
        self.dropped += 1
        print(f"[live] 面板快照落盘失败（累计 {self.dropped} 次）：{last_err} —— 已跳过，训练继续")
