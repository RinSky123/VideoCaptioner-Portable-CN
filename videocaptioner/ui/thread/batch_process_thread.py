import queue
import time
from functools import partial
from typing import Dict, Optional

from PyQt5.QtCore import QThread, pyqtSignal

from videocaptioner.core.entities import (
    BatchTaskStatus,
    BatchTaskType,
    TranscribeTask,
)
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


class BatchProcessThread(QThread):
    # 信号定义
    task_progress = pyqtSignal(str, int, str)  # file_path, progress, status
    task_error = pyqtSignal(str, str)  # file_path, error_message
    task_completed = pyqtSignal(str)  # file_path

    def __init__(self):
        super().__init__()
        self.task_queue = queue.Queue()
        self.current_tasks: Dict[str, BatchTask] = {}
        self.max_concurrent_tasks = 1
        self.is_running = False
        self.factory = TaskFactory()
        self.threads = []  # 保存所有创建的线程
        # 被用户取消的任务。取消后不再启动下一阶段，也不回报"完成/失败"。
        self._cancelled: set[str] = set()
        # 只有真正退出程序时才置位；"清空列表"不清空它，
        # 这样之后重新添加任务还能继续处理。
        self._shutdown = False

    def add_task(self, task: BatchTask):
        if self._shutdown:
            return
        self._cancelled.discard(task.file_path)
        self.task_queue.put(task)
        self.current_tasks[task.file_path] = task
        self.is_running = True
        if not self.isRunning():
            self.start()

    def run(self):
        while not self._shutdown:
            # 检查是否有正在运行的任务数量是否达到上限
            running_tasks = sum(
                1
                for task in self.current_tasks.values()
                if task.status == BatchTaskStatus.RUNNING
            )

            if running_tasks < self.max_concurrent_tasks:
                try:
                    # 非阻塞方式获取任务
                    task = self.task_queue.get_nowait()
                    self._process_task(task)
                except queue.Empty:
                    time.sleep(0.1)  # 避免CPU过度使用
            else:
                time.sleep(0.1)

    def _process_task(self, batch_task: BatchTask):
        try:
            if batch_task.file_path in self._cancelled:
                return
            batch_task.status = BatchTaskStatus.RUNNING
            self.task_progress.emit(
                batch_task.file_path, 0, str(BatchTaskStatus.RUNNING)
            )

            if batch_task.task_type == BatchTaskType.TRANSCRIBE:
                self._handle_transcribe_task(batch_task)
            elif batch_task.task_type == BatchTaskType.SUBTITLE:
                self._handle_subtitle_task(batch_task)
            elif batch_task.task_type == BatchTaskType.TRANS_SUB:
                self._handle_trans_sub_task(batch_task)
            elif batch_task.task_type == BatchTaskType.FULL_PROCESS:
                self._handle_full_process_task(batch_task)

        except Exception as e:
            logger.exception(f"处理任务失败: {str(e)}")
            batch_task.status = BatchTaskStatus.FAILED
            batch_task.error_message = str(e)
            self.task_error.emit(batch_task.file_path, str(e))

    def _forget_thread(self, batch_task: BatchTask):
        """把已经结束的线程从列表里摘掉，避免 stop_all 时误等它们。"""
        thread = batch_task.current_thread
        if thread is not None and thread in self.threads:
            self.threads.remove(thread)

    def _on_progress_wrapper(self, batch_task: BatchTask, progress: int, message: str):
        """进度信号包装器"""
        if batch_task.file_path in self._cancelled:
            return
        self.task_progress.emit(batch_task.file_path, progress, message)

    def _on_error_wrapper(self, batch_task: BatchTask, error: str):
        """错误信号包装器"""
        self._forget_thread(batch_task)
        if batch_task.file_path in self._cancelled:
            return
        batch_task.status = BatchTaskStatus.FAILED
        batch_task.error_message = error
        self.task_error.emit(batch_task.file_path, error)

    def _on_finished_wrapper(self, batch_task: BatchTask, task=None):
        """完成信号包装器"""
        self._forget_thread(batch_task)
        if batch_task.file_path in self._cancelled:
            return
        batch_task.status = BatchTaskStatus.COMPLETED
        batch_task.progress = 100
        self.task_completed.emit(batch_task.file_path)

    def _handle_transcribe_task(self, batch_task: BatchTask):
        # self.max_concurrent_tasks = 3
        task = self.factory.create_transcribe_task(batch_task.file_path)
        thread = TranscriptThread(task)
        batch_task.current_thread = thread

        # 保存线程引用
        self.threads.append(thread)

        thread.progress.connect(  # type: ignore
            partial(self._on_progress_wrapper, batch_task)  # type: ignore
        )
        thread.error.connect(  # type: ignore
            partial(self._on_error_wrapper, batch_task)  # type: ignore
        )
        thread.finished.connect(  # type: ignore
            partial(self._on_finished_wrapper, batch_task)  # type: ignore
        )

        if batch_task.file_path in self._cancelled:
            return
        thread.start()

    def _handle_subtitle_task(self, batch_task: BatchTask):
        logger.info(f"开始处理字幕任务: {batch_task.file_path}")

        task = self.factory.create_subtitle_task(batch_task.file_path)
        thread = SubtitleThread(task)
        batch_task.current_thread = thread

        # 保存线程引用
        self.threads.append(thread)

        thread.progress.connect(  # type: ignore
            partial(self._on_progress_wrapper, batch_task)  # type: ignore
        )
        thread.error.connect(  # type: ignore
            partial(self._on_error_wrapper, batch_task)  # type: ignore
        )
        thread.finished.connect(  # type: ignore
            partial(self._on_finished_wrapper, batch_task)  # type: ignore
        )

        if batch_task.file_path in self._cancelled:
            return
        thread.start()

    def _handle_trans_sub_task(self, batch_task: BatchTask):
        trans_task = self.factory.create_transcribe_task(
            batch_task.file_path, need_next_task=True
        )
        thread = TranscriptThread(trans_task)
        batch_task.current_thread = thread
        self.current_tasks[batch_task.file_path] = batch_task

        # 保存线程引用
        self.threads.append(thread)

        thread.progress.connect(
            partial(self._on_trans_sub_progress_wrapper, batch_task)
        )
        thread.error.connect(partial(self._on_error_wrapper, batch_task))
        thread.finished.connect(
            partial(self._on_trans_sub_finished_wrapper, batch_task)
        )

        if batch_task.file_path in self._cancelled:
            return
        thread.start()

    def _on_trans_sub_progress_wrapper(
        self, batch_task: BatchTask, progress: int, message: str
    ):
        """转录+字幕任务进度包装器"""
        progress = progress // 2  # 转录占50%进度
        self.task_progress.emit(batch_task.file_path, progress, message)

    def _on_trans_sub_finished_wrapper(
        self, batch_task: BatchTask, task: TranscribeTask
    ):
        """转录+字幕任务转录完成包装器"""
        self._forget_thread(batch_task)
        # 用户在转录期间取消了：不要继续创建字幕任务
        if batch_task.file_path in self._cancelled:
            return

        # 创建字幕任务
        if not task.output_path:
            raise ValueError("Task output_path is None")
        subtitle_task = self.factory.create_subtitle_task(
            task.output_path,
            batch_task.file_path,
            need_next_task=True,
            selected_audio_track_index=task.selected_audio_track_index,
            source_word_timestamps=bool(
                getattr(task.transcribe_config, "need_word_time_stamp", False)
            ),
        )
        thread = SubtitleThread(subtitle_task)
        batch_task.current_thread = thread
        self.current_tasks[batch_task.file_path] = batch_task

        # 保存线程引用
        self.threads.append(thread)

        thread.progress.connect(
            partial(self._on_trans_sub_subtitle_progress_wrapper, batch_task)
        )
        thread.error.connect(partial(self._on_error_wrapper, batch_task))
        thread.finished.connect(partial(self._on_finished_wrapper, batch_task))

        thread.start()

    def _on_trans_sub_subtitle_progress_wrapper(
        self, batch_task: BatchTask, progress: int, message: str
    ):
        """转录+字幕任务字幕进度包装器"""
        progress = 50 + progress // 2  # 字幕处理占后50%进度
        self.task_progress.emit(batch_task.file_path, progress, message)

    def _handle_full_process_task(self, batch_task: BatchTask):
        # 首先创建转录任务
        trans_task = self.factory.create_transcribe_task(
            batch_task.file_path, need_next_task=True
        )
        thread = TranscriptThread(trans_task)
        batch_task.current_thread = thread

        # 保存线程引用
        self.threads.append(thread)

        thread.progress.connect(partial(self.on_full_process_progress, batch_task))
        thread.error.connect(partial(self._on_error_wrapper, batch_task))
        thread.finished.connect(partial(self.on_full_process_finished, batch_task))

        if batch_task.file_path in self._cancelled:
            return
        thread.start()

    def on_full_process_progress(
        self, batch_task: BatchTask, progress: int, message: str
    ):
        """处理全流程任务的转录进度"""
        if batch_task.status == BatchTaskStatus.RUNNING:
            progress_value = progress // 3  # 转录占33%进度
            self.task_progress.emit(batch_task.file_path, progress_value, message)

    def on_full_process_finished(self, batch_task: BatchTask, task: TranscribeTask):
        """处理转录完成后开始字幕任务"""
        self._forget_thread(batch_task)
        if batch_task.file_path in self._cancelled:
            return

        # 转录完成后创建字幕任务
        if not task.output_path:
            raise ValueError("Task output_path is None")
        subtitle_task = self.factory.create_subtitle_task(
            task.output_path,
            batch_task.file_path,
            need_next_task=True,
            selected_audio_track_index=task.selected_audio_track_index,
            source_word_timestamps=bool(
                getattr(task.transcribe_config, "need_word_time_stamp", False)
            ),
        )
        thread = SubtitleThread(subtitle_task)
        batch_task.current_thread = thread

        # 保存线程引用
        self.threads.append(thread)

        thread.progress.connect(
            partial(self.on_full_process_subtitle_progress, batch_task)
        )
        thread.error.connect(partial(self._on_error_wrapper, batch_task))
        thread.finished.connect(
            partial(self.on_full_process_subtitle_finished, batch_task)
        )

        thread.start()

    def on_full_process_subtitle_progress(
        self, batch_task: BatchTask, progress: int, message: str
    ):
        """处理全流程任务中字幕部分的进度"""
        if batch_task.status == BatchTaskStatus.RUNNING:
            progress_value = 33 + progress // 3  # 字幕处理占中间33%进度
            self.task_progress.emit(batch_task.file_path, progress_value, message)

    def on_full_process_subtitle_finished(
        self, batch_task: BatchTask, video_path: str, subtitle_path: str
    ):
        """处理字幕完成后开始视频合成任务"""
        self._forget_thread(batch_task)
        if batch_task.file_path in self._cancelled:
            return

        # 字幕完成后创建视频合成任务
        synthesis_task = self.factory.create_synthesis_task(video_path, subtitle_path)
        thread = VideoSynthesisThread(synthesis_task)
        batch_task.current_thread = thread

        # 保存线程引用
        self.threads.append(thread)

        thread.progress.connect(
            partial(self.on_full_process_synthesis_progress, batch_task)
        )
        thread.error.connect(partial(self._on_error_wrapper, batch_task))
        thread.finished.connect(partial(self._on_finished_wrapper, batch_task))

        thread.start()

    def on_full_process_synthesis_progress(
        self, batch_task: BatchTask, progress: int, message: str
    ):
        """处理全流程任务中视频合成部分的进度"""
        if batch_task.status == BatchTaskStatus.RUNNING:
            progress_value = 66 + progress // 3  # 视频合成占最后34%进度
            self.task_progress.emit(batch_task.file_path, progress_value, message)

    @staticmethod
    def _stop_thread(thread):
        """请求线程停止，绝不阻塞调用方。

        以前这里用 QThread.terminate() / wait()：terminate() 会在工作线程
        持有 GIL 时把它强杀，导致整个进程卡死；wait() 又会让 UI 线程一直
        等转录或 ffmpeg 跑完。现在所有线程都支持协作式 stop()。
        """
        if thread is None:
            return
        stop = getattr(thread, "stop", None)
        if callable(stop):
            try:
                stop()
            except Exception:
                logger.exception("停止任务线程失败")

    def _remove_from_queue(self, file_path: str):
        """只移除指定的排队任务，其他等待中的任务不受影响。"""
        with self.task_queue.mutex:
            kept = [t for t in self.task_queue.queue if t.file_path != file_path]
            self.task_queue.queue.clear()
            self.task_queue.queue.extend(kept)

    def stop_task(self, file_path: str):
        """取消单个任务：置位标记后立即返回。"""
        self._cancelled.add(file_path)
        task = self.current_tasks.pop(file_path, None)
        if task is not None:
            self._stop_thread(task.current_thread)
        # 从队列中移除这个任务（不要清空整个队列）
        self._remove_from_queue(file_path)

    def stop_all(self):
        """取消所有任务并清空列表，立即返回，不阻塞 UI。"""
        for path in list(self.current_tasks):
            self._cancelled.add(path)
        for task in list(self.current_tasks.values()):
            self._stop_thread(task.current_thread)
        self.current_tasks.clear()
        self.threads.clear()
        with self.task_queue.mutex:
            self.task_queue.queue.clear()
        self.is_running = False

    def shutdown(self, timeout_ms: int = 300):
        """退出程序时调用：取消全部任务，并给线程一点时间收尾。"""
        live_threads = list(self.threads)
        self.stop_all()
        self._shutdown = True
        for thread in live_threads:
            if thread.isRunning():
                thread.wait(timeout_ms)
        if self.isRunning():
            self.wait(timeout_ms)
