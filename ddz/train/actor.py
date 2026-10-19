"""多进程采集 —— 主进程只训练，牌局模拟分给 N 个常驻 worker 进程。

为什么要多进程而不是多线程（细节见 docs/v2_lstm_and_multiprocess.md §3.1）：
    CPython 有 GIL，牌局模拟几乎全是 Python 层代码，多线程并行度为 0。
    实测 v1：采集 21.4 局/秒，而参数更新 130.5 次/秒（batch 256）→
    训练只占 0.4% 的时间，GPU 92% 以上在等 CPU。瓶颈就在这儿。

权重怎么下发（最容易把收益吃光的地方）：
    **不是每局都传**。state_dict 有 3 MB 多，按 150 局/秒算就是 500 MB/s 的
    pickle 流量，比省下来的计算还贵。这里按"一块（chunk）"下发：
        一个任务 = (权重, 起始 seed, 局数, ε, 对手概率)
    worker 拿着这份权重连着跑 N 局再回传；权重为 None 表示"沿用你手上那份"。
    代价是最多落后若干块（staleness）—— 由主循环的 broadcast 间隔控制，
    相对一晚上几百万局可以忽略。

Windows 是 spawn，不是 fork（三条硬要求）：
    1) worker 函数必须在模块顶层，参数必须可 pickle（所以传 Config，不传 net）；
    2) 顶层不许建网络、碰 GPU —— 否则每个子进程都会重复初始化；
    3) worker 里 torch.set_num_threads(1)：主进程单跑时默认 14 线程，
       N 个进程各开 14 线程会互相抢到只剩零头。

两种调度（都在本文件里，跑训练用异步那个）：
    ActorPool     —— 同步轮次：下发一轮 → 收齐 → 训练 → 下一轮。简单、好调试，
                     但训练那段时间十几个 worker 全在空转（实测每轮 72 局里约 1/3 时间训练）。
    AsyncCollector—— 异步：后台线程持续保持若干任务在飞，主线程随时能拿走已完成的样本去训练。
                     两者重叠后吞吐约 ×1.5，而且 GPU 不再空转 —— 于是可以放心把
                     "每几局更新一次"调小、多要一些梯度步数。
"""
import multiprocessing as mp
import queue
import threading
import time
import traceback
from collections import deque

import torch

# worker 进程里要用的东西：模型与采集循环（延迟构建，不在导入期建网络）
from train.collector import OpponentPool
from train.collector_v2 import collect_episode_lstm


def _state_cpu(net):
    """当前权重的 CPU 副本（广播给 worker 用；worker 侧是 CPU 推理）。"""
    return {k: v.detach().to("cpu").clone() for k, v in net.state_dict().items()}


def _rss_mb(pid):
    """某个进程的常驻内存（MB）；读不到返回 None。

    免装 psutil：Windows 上直接问 psapi。为什么要这个东西 —— 长训练最怕
    "跑着跑着内存涨上去把机器拖死"，日志里留下内存曲线才说得清。
    """
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        handle = k32.OpenProcess(0x1000, False, int(pid))       # QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return None
            return pmc.WorkingSetSize / 1024 / 1024
        finally:
            k32.CloseHandle(ctypes.c_void_p(handle))
    except Exception:                                            # noqa: BLE001 —— 只是日志，不值得失败
        return None


def _worker_main(job_q, out_q, cfg, worker_id):
    """worker 主循环：收任务 → 跑几局 → 回传样本。

    任何异常都打包成 ("ERROR", traceback) 回传 —— 子进程静默崩溃是这类改造
    最坑的地方，宁可让主进程拿到 traceback 直接报错。
    """
    torch.set_num_threads(1)                     # 见文件头第 3 条
    device = torch.device("cpu")                 # worker 只做小批量前向，CPU 足够，也不抢显存

    from model_v2 import LSTMQNet                # 延迟 import：避免顶层建网络
    net = LSTMQNet(hidden=cfg.hidden, lstm_hidden=cfg.lstm_hidden).to(device)
    net.eval()
    pool = OpponentPool(cfg.opponent_pool_size)  # 每个 worker 本地维护自己的对手池
    episodes_done = 0

    while True:
        job = job_q.get()
        if job is None:                          # 收工信号
            return
        weights, seed_start, n_episodes, epsilon, opponent_prob = job
        try:
            if weights is not None:
                net.load_state_dict(weights)
            out = []
            for i in range(n_episodes):
                if cfg.pool_snapshot_every and episodes_done % cfg.pool_snapshot_every == 0:
                    pool.snapshot(net, epsilon)     # ε 一起冻住：快照得是"固定靶"
                out.extend(collect_episode_lstm(
                    net, device, epsilon, cfg.gamma, seed=seed_start + i,
                    pool=pool, opponent_prob=opponent_prob, lam=cfg.lam,
                ))
                episodes_done += 1
            out_q.put((worker_id, out, n_episodes))
        except Exception:                        # noqa: BLE001 —— 要的就是把所有异常都带回主进程
            out_q.put((worker_id, ("ERROR", traceback.format_exc()), 0))


def _spawn(ctx, job_q, out_q, cfg, worker_id):
    """起一个 worker 进程（spawn 语义：子进程会重新 import 本模块）。"""
    proc = ctx.Process(target=_worker_main, args=(job_q, out_q, cfg, worker_id), daemon=True)
    proc.start()
    return proc


class ActorPool:
    """N 个常驻 worker。主进程侧只管下发任务和收样本（同步轮次）。"""

    def __init__(self, n_workers, cfg, seed_base=0, episodes_per_job=6):
        ctx = mp.get_context("spawn")
        self.ctx = ctx
        self.cfg = cfg
        self.n_workers = n_workers
        self.episodes_per_job = episodes_per_job
        self._seed_next = seed_base
        self._job_q = ctx.Queue()
        self._out_q = ctx.Queue()
        self._workers = [_spawn(ctx, self._job_q, self._out_q, cfg, w)
                         for w in range(n_workers)]

    def collect(self, net, episodes, epsilon, opponent_prob, send_weights, timeout=900):
        """下发一轮任务并收齐样本，返回样本列表。

        收结果时带超时 + 存活检查：worker 挂掉要**立刻报错**，
        不能让主进程永远卡在 out_q.get() 上（一晚上的训练最怕这种静默挂起）。
        """
        n_jobs = max(1, -(-episodes // self.episodes_per_job))     # 向上取整
        per_job = -(-episodes // n_jobs)
        weights = _state_cpu(net) if send_weights else None

        for k in range(n_jobs):
            self._job_q.put((weights, self._seed_next + k * per_job,
                             per_job, epsilon, opponent_prob))
        self._seed_next += n_jobs * per_job

        samples = []
        deadline = time.time() + timeout
        for _ in range(n_jobs):
            while True:
                try:
                    _wid, out, _n = self._out_q.get(timeout=5)
                    break
                except queue.Empty:
                    dead = [w.pid for w in self._workers if not w.is_alive()]
                    if dead:
                        raise RuntimeError(f"worker 进程异常退出（pid {dead}）—— "
                                           "多半是采集代码报错了，用 1 个 worker 跑一遍复现")
                    if time.time() > deadline:
                        raise TimeoutError(f"等 worker 回传超过 {timeout}s，可能有 worker 卡死")
            if isinstance(out, tuple) and out and out[0] == "ERROR":
                raise RuntimeError("worker 采集失败：\n" + out[1])
            samples.extend(out)
        return samples

    def close(self):
        """收工：发退出信号并回收子进程。"""
        for _ in self._workers:
            self._job_q.put(None)
        for w in self._workers:
            w.join(timeout=10)
            if w.is_alive():
                w.terminate()


class AsyncCollector:
    """异步采集 —— 后台线程喂任务 / 收结果，主线程专心训练。

    与 ActorPool 的差别只有"谁在等谁"：
        同步：主线程下发一轮 → 阻塞等全部回传 → 训练 → 再下发。训练时 worker 全空转。
        异步：后台线程维持 in_flight 个任务在飞，回传了就顺手补新任务；
              主线程想训练时 drain() 一把已完成的样本就行。两者重叠。
    线程为什么可行（GIL 不是障碍）：
        这个线程只做队列 I/O 和 pickle（都会释放 GIL），真正吃 CPU 的牌局模拟在子进程里。
    陈旧度（staleness）：
        任务里带的是"下发那一刻"的权重快照，所以最坏落后 in_flight × episodes_per_job 局。
        in_flight 默认 2×worker 数，相对几十万局的训练可以忽略。
    """

    def __init__(self, n_workers, cfg, seed_base=0, episodes_per_job=6, in_flight_jobs=None):
        self.cfg = cfg
        self.n_workers = n_workers
        self.episodes_per_job = episodes_per_job
        self.in_flight = in_flight_jobs or max(n_workers * 2, 8)
        self._ctx = mp.get_context("spawn")
        self._job_q = self._ctx.Queue()
        self._out_q = self._ctx.Queue()
        self._workers = [_spawn(self._ctx, self._job_q, self._out_q, cfg, w)
                         for w in range(n_workers)]
        self._lock = threading.Lock()
        self._weights = None            # 主线程放的权重快照（只换引用，不改内容）
        self._epsilon = 0.0
        self._opponent_prob = 0.0
        self._samples = []
        self._episodes = 0
        self._errors = []
        self._revived = 0
        self._rates = deque(maxlen=200)         # (时刻, 累计局数)，用来算近期速率
        self._last_result = time.time()
        self._seed_next = seed_base
        self._stop = threading.Event()
        self._thread = None

    # ---------- 主线程接口 ----------

    def start(self):
        self._thread = threading.Thread(target=self._loop, name="async-collect", daemon=True)
        self._thread.start()
        return self

    def set_weights(self, state):
        """换一份权重（只换引用：后台线程拿到的是不可变快照，不会被改到一半）。"""
        with self._lock:
            self._weights = state

    def set_run_params(self, epsilon, opponent_prob):
        """更新 ε 与对手概率（它们随局数变，而任务是在后台持续下发的）。"""
        with self._lock:
            self._epsilon = epsilon
            self._opponent_prob = opponent_prob

    def drain(self):
        """取走已回传的样本（取走即清空）。没有就返回空列表，不阻塞。"""
        with self._lock:
            out, self._samples = self._samples, []
        return out

    def stats(self):
        """采集侧状态：完成局数 / 近期速率 / 错误 / 存活 worker / 内存。"""
        with self._lock:
            eps, errs, revived, rates = (self._episodes, list(self._errors),
                                         self._revived, list(self._rates))
            last_result = self._last_result
        rate = 0.0
        if len(rates) >= 2:
            (t0, e0), (t1, e1) = rates[0], rates[-1]
            rate = (e1 - e0) / max(1e-9, t1 - t0)
        alive = [w for w in self._workers if w.is_alive()]
        mem = [m for m in (_rss_mb(w.pid) for w in alive) if m is not None]
        return {
            "episodes": eps,
            "rate": rate,
            "errors": errs,
            "revived_workers": revived,
            "alive_workers": len(alive),
            "worker_rss_mb": round(sum(mem), 1) if mem else None,
            "sec_since_result": time.time() - last_result,
        }

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        for _ in self._workers:
            self._job_q.put(None)
        for w in self._workers:
            w.join(timeout=5)
            if w.is_alive():
                w.terminate()

    # ---------- 后台线程 ----------

    def _loop(self):
        dispatched = 0
        while not self._stop.is_set():
            dead_jobs = self._revive_dead_workers()
            dispatched = max(0, dispatched - dead_jobs)

            try:                                        # 收结果（短超时，保证 stop 及时响应）
                _wid, out, n = self._out_q.get(timeout=0.05)
                dispatched = max(0, dispatched - 1)
                if isinstance(out, tuple) and out and out[0] == "ERROR":
                    with self._lock:
                        self._errors.append(out[1])
                    continue
                with self._lock:
                    self._samples.extend(out)
                    self._episodes += n
                    self._rates.append((time.time(), self._episodes))
                    self._last_result = time.time()
            except queue.Empty:
                pass

            with self._lock:                            # 喂任务，始终保持 in_flight 个在飞
                weights, eps, opp = self._weights, self._epsilon, self._opponent_prob
            while weights is not None and dispatched < self.in_flight and not self._stop.is_set():
                self._job_q.put((weights, self._seed_next, self.episodes_per_job, eps, opp))
                self._seed_next += self.episodes_per_job
                dispatched += 1

    def _revive_dead_workers(self):
        """worker 崩了就重新拉起来 —— 挂一个不能让整晚白跑。

        返回"因为这次重启而丢失的在飞任务数（估算）"：死掉的 worker 手上那几局永远
        不会回传，所以要把它从在飞计数里扣掉，否则管道会慢慢饿死。
        数量只能估（主进程不知道队列里的任务被谁领走了），按 in_flight/worker 数算。
        """
        lost = 0
        per_worker = max(1, self.in_flight // self.n_workers)
        for i, w in enumerate(self._workers):
            if w.is_alive():
                continue
            w.join(timeout=1)
            with self._lock:
                self._revived += 1
            lost += per_worker
            self._workers[i] = _spawn(self._ctx, self._job_q, self._out_q, self.cfg, i)
        return lost
