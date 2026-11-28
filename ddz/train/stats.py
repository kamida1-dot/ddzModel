"""训练实时数据 —— 把当前进度写成 JSON 快照供本地面板轮询。

update_latest() 更新顶部实时数字；add_point() 追加评估曲线点。原子写（临时文件 + os.replace），浏览器不会读到写一半的 JSON。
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

        OSError（环境性失败，如 Windows 下文件被瞬时占用）短重试几次后吞掉并计数；其他异常清理临时文件后照常抛。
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
