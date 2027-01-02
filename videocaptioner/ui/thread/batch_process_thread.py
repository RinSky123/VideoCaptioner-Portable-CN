from collections import deque
from functools import partial
from typing import Optional

from PyQt5.QtCore import QObject, QThread, Qt, QTimer, pyqtSignal

from videocaptioner.core.entities import BatchTaskStatus, BatchTaskType
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.ui.task_factory import TaskFactory
from videocaptioner.ui.thread.subtitle_thread import SubtitleThread
from videocaptioner.ui.thread.transcript_thread import TranscriptThread
from videocaptioner.ui.thread.video_synthesis_thread import VideoSynthesisThread

logger = setup_logger("batch_process_thread")


class BatchTask:
    def __init__(self, file_path: str, task_type: BatchTaskType):
        self.file_path = file_path
        self.task_type = task_type
        self.status = BatchTaskStatus.WAITING
        self.progress = 0
        self.error_message = ""
        self.current_thread: Optional[QThread] = None


class BatchProcessThread(QObject):
    """在主线程串行调度，耗时处理仍由独立的 QThread 执行。"""

    task_progress = pyqtSignal(str, int, str)
    task_error = pyqtSignal(str, str)
    task_completed = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.factory = TaskFactory()
        self.task_queue = deque()
        self.current_tasks: dict[str, BatchTask] = {}
        self._worker: Optional[QThread] = None
        self._shutdown = False
        self._dispatch = QTimer(self)
        self._dispatch.setSingleShot(True)
        self._dispatch.timeout.connect(self._run_next)

    def is_idle(self) -> bool:
        """当前没有排队或运行中的任务。"""
        return not self.task_queue and not self.current_tasks and self._worker is None

    def add_task(self, task: BatchTask) -> bool:
        if self._shutdown or task.file_path in self.current_tasks:
            return False
        self.current_tasks[task.file_path] = task
        self.task_queue.append(task)
        if self._worker is None:
            self._dispatch.start(0)
        return True

    def _is_current(self, task):
        # 同一路径取消再添加时，旧任务的回调不能影响新任务。
        return not self._shutdown and self.current_tasks.get(task.file_path) is task

    def _run_next(self):
        if self._shutdown or self._worker is not None or not self.task_queue:
            return
        task = self.task_queue.popleft()
        task.status = BatchTaskStatus.RUNNING
        self.task_progress.emit(task.file_path, 0, str(task.status))
        self._start_stage(task, 0, ())

    def _new_worker(self, task, stage, result):
        if task.task_type == BatchTaskType.SUBTITLE:
            return SubtitleThread(self.factory.create_subtitle_task(task.file_path))
        if stage == 0:
            return TranscriptThread(self.factory.create_transcribe_task(
                task.file_path, need_next_task=task.task_type != BatchTaskType.TRANSCRIBE
            ))
        if stage == 1:
            transcribed, = result
            if not transcribed.output_path:
                raise ValueError("未生成转录字幕文件")
            return SubtitleThread(self.factory.create_subtitle_task(
                transcribed.output_path,
                task.file_path,
                need_next_task=True,
                selected_audio_track_index=transcribed.selected_audio_track_index,
                source_word_timestamps=bool(
                    getattr(transcribed.transcribe_config, "need_word_time_stamp", False)
                ),
            ))
        video_path, subtitle_path = result
        return VideoSynthesisThread(self.factory.create_synthesis_task(video_path, subtitle_path))

    def _start_stage(self, task, stage, result):
        if not self._is_current(task):
            return
        try:
            worker = self._new_worker(task, stage, result)
            self._worker = task.current_thread = worker
            self._result = None
            worker.progress.connect(partial(self._progress, task, stage), Qt.QueuedConnection)
            worker.error.connect(partial(self._error, task), Qt.QueuedConnection)
            worker.finished.connect(partial(self._success, task), Qt.QueuedConnection)
            # 子类的 finished 携带结果，可能早于 run() 真正返回；等基类信号
            # 才释放线程并进入下一阶段，确保取消/重试不同时写同一个文件。
            QThread.finished.__get__(worker).connect(
                partial(self._worker_stopped, task, stage), Qt.QueuedConnection
            )
            worker.start()
        except Exception as exc:
            logger.exception("创建批处理任务失败")
            self._worker = task.current_thread = None
            self._fail(task, str(exc))

    @staticmethod
    def _stage_count(task):
        return {BatchTaskType.TRANS_SUB: 2, BatchTaskType.FULL_PROCESS: 3}.get(task.task_type, 1)

    def _progress(self, task, stage, percent, message):
        if self._is_current(task):
            task.progress = (stage * 100 + percent) // self._stage_count(task)
            self.task_progress.emit(task.file_path, task.progress, message)

    def _error(self, task, error):
        if self._is_current(task):
            task.error_message = error or "任务失败"

    def _success(self, task, *result):
        if self._is_current(task):
            self._result = result

    def _fail(self, task, error):
        if self._is_current(task):
            del self.current_tasks[task.file_path]
            task.status = BatchTaskStatus.FAILED
            task.error_message = error or "任务失败"
            self.task_error.emit(task.file_path, task.error_message)
        self._dispatch.start(0)

    def _worker_stopped(self, task, stage):
        self._worker = task.current_thread = None
        result, self._result = self._result, None
        if self._shutdown:
            return
        if self._is_current(task):
            if task.error_message or result is None:
                self._fail(task, task.error_message or "处理提前结束，未生成结果")
                return
            if stage + 1 < self._stage_count(task):
                self._start_stage(task, stage + 1, result)
                return
            del self.current_tasks[task.file_path]
            task.status = BatchTaskStatus.COMPLETED
            task.progress = 100
            self.task_completed.emit(task.file_path)
        self._dispatch.start(0)

    @staticmethod
    def _stop_thread(thread):
        stop = getattr(thread, "stop", None)
        if callable(stop):
            try:
                stop()
            except Exception:
                logger.exception("停止任务线程失败")

    def stop_task(self, file_path: str):
        task = self.current_tasks.pop(file_path, None)
        if task is not None:
            if task in self.task_queue:
                self.task_queue.remove(task)
            self._stop_thread(task.current_thread)

    def stop_all(self):
        self._dispatch.stop()
        self.current_tasks.clear()
        self.task_queue.clear()
        self._stop_thread(self._worker)

    def shutdown(self, timeout_ms: int = 300):
        self._shutdown = True
        self.stop_all()
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(timeout_ms)
