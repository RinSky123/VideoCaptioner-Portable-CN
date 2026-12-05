"""任务取消支持（协作式）。

为什么不用 QThread.terminate()
------------------------------
Qt 的 terminate() 是 Windows 的 TerminateThread：线程在哪一行被杀死，
它手里的锁就永远解不开。Python 的工作线程绝大多数时间都持有 GIL，
所以在线程里调用 terminate() 很容易把整个进程的 GIL 卡住——表现就是
用户点了"取消 / 清空"之后软件直接卡死，而且再也恢复不了。

这里改成协作式取消：UI 线程只负责把 CancelToken 置位（毫秒级返回），
真正干活的线程在自己的循环里检查标记，主动清理子进程并退出。
"""


class CancelledError(Exception):
    """任务被用户取消（不是失败，界面上不应报错）。"""


class CancelToken:
    """跨线程的取消标记。"""

    def __init__(self) -> None:
        import threading

        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        """已取消就抛出 CancelledError，让调用栈尽快退出来。"""
        if self._event.is_set():
            raise CancelledError("任务已取消")


def run_process(cmd, cancel_token: "CancelToken | None" = None, **kwargs):
    """运行子进程；取消时立刻结束它并抛 CancelledError。

    返回值与 subprocess.run 一致：(returncode, stdout, stderr)。
    用 communicate(timeout=...) 轮询而不是 run()，这样既不会丢输出，
    也能在 0.2 秒内响应取消。
    """
    import subprocess

    if cancel_token is not None and cancel_token.cancelled:
        # 已经取消就不要再启动子进程了
        raise CancelledError("任务已取消")

    process = subprocess.Popen(cmd, **kwargs)
    while True:
        try:
            stdout, stderr = process.communicate(timeout=0.2)
            return process.returncode, stdout, stderr
        except subprocess.TimeoutExpired:
            if cancel_token is not None and cancel_token.cancelled:
                process.kill()
                try:
                    process.communicate(timeout=5)
                except Exception:
                    pass
                raise CancelledError("任务已取消")
