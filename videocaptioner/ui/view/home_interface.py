from typing import Optional

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import BodyLabel, ProgressBar, PushButton, SegmentedWidget

from videocaptioner.core.llm.context import generate_task_id
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.ui.common.task_notification import notify_task, task_file_name
from videocaptioner.ui.task_factory import TaskFactory
from videocaptioner.ui.view.subtitle_interface import SubtitleInterface
from videocaptioner.ui.view.task_creation_interface import TaskCreationInterface
from videocaptioner.ui.view.transcription_interface import TranscriptionInterface
from videocaptioner.ui.view.video_synthesis_interface import VideoSynthesisInterface


logger = setup_logger("home_interface")


class HomeInterface(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._current_task_id: Optional[str] = None  # 当前流程的任务 ID
        # 只有从「任务创建」页点开始，才允许自动往后跑
        # 转录 → 字幕优化/翻译 → 视频合成。
        # 用户单独打开任何一个页签操作时，只做当前这一步。
        self._flow_active = False
        self._flow_cancelled = False
        self._flow_stage = ""
        self._flow_source_name = ""

        # 设置对象名称和样式
        self.setObjectName("HomeInterface")
        self.setStyleSheet(
            """
            HomeInterface{background: white}
        """
        )

        # 创建分段控件和堆叠控件
        self.pivot = SegmentedWidget(self)
        self.pivot.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)

        self.stackedWidget = QStackedWidget(self)
        self.vBoxLayout = QVBoxLayout(self)

        # 添加子界面
        self.task_creation_interface = TaskCreationInterface(self)
        self.transcription_interface = TranscriptionInterface(self)
        self.subtitle_optimization_interface = SubtitleInterface(self)
        self.video_synthesis_interface = VideoSynthesisInterface(self)

        self.addSubInterface(
            self.task_creation_interface, "TaskCreationInterface", self.tr("任务创建")
        )
        self.addSubInterface(
            self.transcription_interface, "TranscriptionInterface", self.tr("语音转录")
        )
        self.addSubInterface(
            self.subtitle_optimization_interface,
            "SubtitleInterface",
            self.tr("字幕优化与翻译"),
        )
        self.addSubInterface(
            self.video_synthesis_interface,
            "VideoSynthesisInterface",
            self.tr("字幕视频合成"),
        )

        self.vBoxLayout.addWidget(self.pivot)
        self.vBoxLayout.addWidget(self.stackedWidget)
        self._build_flow_bar()
        self.vBoxLayout.setContentsMargins(30, 10, 30, 30)

        self.stackedWidget.currentChanged.connect(self.onCurrentIndexChanged)
        self.stackedWidget.setCurrentWidget(self.task_creation_interface)
        self.pivot.setCurrentItem("TaskCreationInterface")

        self.task_creation_interface.finished.connect(self.switch_to_transcription)
        self.transcription_interface.finished.connect(
            self._on_transcription_finished
        )
        self.subtitle_optimization_interface.finished.connect(
            self._on_subtitle_finished
        )
        self.transcription_interface.flow_progress.connect(
            lambda v, m: self._on_flow_progress("transcription", v, m)
        )
        self.transcription_interface.flow_error.connect(self._on_flow_error)
        self.subtitle_optimization_interface.flow_progress.connect(
            lambda v, m: self._on_flow_progress("subtitle", v, m)
        )
        self.subtitle_optimization_interface.flow_error.connect(self._on_flow_error)
        self.video_synthesis_interface.flow_progress.connect(
            lambda v, m: self._on_flow_progress("synthesis", v, m)
        )
        self.video_synthesis_interface.flow_done.connect(self._on_flow_done)

    def _on_transcription_finished(self, file_path: str, video_path: str):
        """只有一键流程才继续去字幕优化；单独转录就停在这里。"""
        if not self._flow_active or self._flow_cancelled:
            return
        task = getattr(self.transcription_interface, "task", None)
        if task is not None and not getattr(task, "need_next_task", False):
            return
        self.switch_to_subtitle_optimization(file_path, video_path)

    def _on_subtitle_finished(self, video_path: str, subtitle_path: str):
        """只有一键流程才继续去视频合成；单独优化/翻译就停在这里。"""
        if not self._flow_active or self._flow_cancelled:
            return
        task = getattr(self.subtitle_optimization_interface, "task", None)
        if task is not None and not getattr(task, "need_next_task", False):
            return
        self.switch_to_video_synthesis(video_path, subtitle_path)

    def _on_pivot_clicked(self, widget):
        """手动切换页签只切换视图，不取消正在跑的一键流程。"""
        self.stackedWidget.setCurrentWidget(widget)

    def switch_to_transcription(self, file_path):
        # 流程开始，生成新的 task_id
        self._flow_active = True
        self._flow_stage = "transcription"
        self._flow_source_name = task_file_name(file_path, "任务")
        self._show_flow_bar("准备转录…")
        self._current_task_id = generate_task_id()

        transcribe_task = TaskFactory.create_transcribe_task(
            file_path, need_next_task=True, task_id=self._current_task_id
        )
        # 任务创建页可能已让用户选好音轨，带过来避免重复询问
        transcribe_task.selected_audio_track_index = (
            self.task_creation_interface.selected_audio_track_index
        )
        self.transcription_interface.set_task(transcribe_task)
        # 进入页面直接开跑；任务创建时已经读取了当前保存的模型 / VAD / 语言，
        # 用户之前设置过什么就用什么。
        self.transcription_interface.process()
        self.stackedWidget.setCurrentWidget(self.transcription_interface)
        self.pivot.setCurrentItem("TranscriptionInterface")

    def switch_to_subtitle_optimization(self, file_path, video_path):
        # 继续使用同一个 task_id
        transcribe_task = getattr(self.transcription_interface, "task", None)
        audio_index = getattr(transcribe_task, "selected_audio_track_index", 0) or 0
        transcribe_config = getattr(transcribe_task, "transcribe_config", None)
        source_word_timestamps = bool(
            getattr(transcribe_config, "need_word_time_stamp", False)
        )
        subtitle_task = TaskFactory.create_subtitle_task(
            file_path,
            video_path,
            need_next_task=True,
            task_id=self._current_task_id,
            selected_audio_track_index=audio_index,
            source_word_timestamps=source_word_timestamps,
        )
        self._flow_stage = "subtitle"
        self.flow_progress.setValue(40)
        self.flow_status.setText(self.tr("字幕优化/翻译：准备中…"))
        self.subtitle_optimization_interface.set_task(subtitle_task)
        self.subtitle_optimization_interface.process()
        self.stackedWidget.setCurrentWidget(self.subtitle_optimization_interface)
        self.pivot.setCurrentItem("SubtitleInterface")

    def switch_to_video_synthesis(self, video_path, subtitle_path):
        # 继续使用同一个 task_id，流程结束后清空
        synthesis_task = TaskFactory.create_synthesis_task(
            video_path, subtitle_path, need_next_task=True, task_id=self._current_task_id
        )
        # 以页面上当前可见的开关为准，避免任务创建时读到旧的配置。
        want_video = bool(self.video_synthesis_interface.need_video_action.isChecked())
        if synthesis_task.synthesis_config is not None:
            synthesis_task.synthesis_config.need_video = want_video
        logger.info(
            "进入视频合成页：need_video=%s, video=%r, subtitle=%r, output=%r",
            want_video,
            synthesis_task.video_path,
            synthesis_task.subtitle_path,
            synthesis_task.output_path,
        )
        self._current_task_id = None  # 流程结束
        self._flow_stage = "synthesis"
        self.flow_progress.setValue(80)
        self.flow_status.setText(self.tr("视频合成：准备中…"))
        self.video_synthesis_interface.set_task(synthesis_task)
        self.video_synthesis_interface.process()
        self.stackedWidget.setCurrentWidget(self.video_synthesis_interface)
        self.pivot.setCurrentItem("VideoSynthesisInterface")

    def _build_flow_bar(self):
        """底部总进度条：跨 转录 → 字幕 → 合成 三个阶段，可取消。"""
        self.flow_bar = QWidget(self)
        row = QHBoxLayout(self.flow_bar)
        row.setContentsMargins(0, 6, 0, 0)
        row.setSpacing(10)

        self.flow_label = BodyLabel(self.tr("总进度"), self.flow_bar)
        self.flow_progress = ProgressBar(self.flow_bar)
        self.flow_progress.setValue(0)
        self.flow_status = BodyLabel(self.tr("准备中…"), self.flow_bar)
        self.flow_status.setMinimumWidth(220)
        self.flow_cancel = PushButton(self.tr("取消流程"), self.flow_bar)
        self.flow_cancel.clicked.connect(self._cancel_flow)

        row.addWidget(self.flow_label)
        row.addWidget(self.flow_progress, 1)
        row.addWidget(self.flow_status)
        row.addWidget(self.flow_cancel)
        self.flow_bar.hide()
        self.vBoxLayout.addWidget(self.flow_bar)

    def _show_flow_bar(self, status: str = "准备中…"):
        self._flow_cancelled = False
        self.flow_progress.setValue(0)
        self.flow_status.setText(self.tr(status))
        self.flow_cancel.setEnabled(True)
        self.flow_cancel.setText(self.tr("取消流程"))
        self.flow_bar.show()

    def _on_flow_progress(self, stage: str, value: int, message: str):
        if not self._flow_active:
            return
        ranges = {
            "transcription": (0, 40, self.tr("转录")),
            "subtitle": (40, 80, self.tr("字幕优化/翻译")),
            "synthesis": (80, 100, self.tr("视频合成")),
        }
        start, end, label = ranges.get(stage, (0, 100, stage))
        overall = start + int((end - start) * max(0, min(100, value)) / 100)
        self.flow_progress.setValue(overall)
        if message:
            self.flow_status.setText(f"{label}：{message}")

    def _on_flow_error(self, message: str):
        if not self._flow_active:
            return
        self._flow_active = False
        self._flow_stage = ""
        name = self._flow_source_name or "任务"
        notify_task("一键任务失败", f"{name}：{message}", success=False)
        self.flow_status.setText(self.tr("流程出错：{0}").format(message))
        self.flow_cancel.setEnabled(False)
        QTimer.singleShot(3000, self._hide_flow_bar_if_idle)

    def _on_flow_done(self, ok: bool = True):
        if not self._flow_active:
            return
        synth_task = getattr(self.video_synthesis_interface, "task", None)
        if synth_task is not None and not getattr(
            synth_task, "need_next_task", False
        ):
            return
        self._flow_active = False
        self._flow_stage = ""
        name = self._flow_source_name or "任务"
        if ok:
            task = getattr(self.video_synthesis_interface, "task", None)
            config = getattr(task, "synthesis_config", None)
            skipped_video = config is not None and not bool(
                getattr(config, "need_video", True)
            )
            message = (
                f"{name} 已处理完成（仅生成字幕）"
                if skipped_video
                else f"{name} 已处理完成"
            )
            notify_task("一键任务完成", message)
            self.flow_progress.setValue(100)
            self.flow_status.setText(self.tr("全部完成"))
        else:
            notify_task(
                "一键任务失败",
                f"{name}：视频合成失败，请查看软件内提示",
                success=False,
            )
            self.flow_status.setText(self.tr("已完成，但有步骤失败"))
        self.flow_cancel.setEnabled(False)
        QTimer.singleShot(3000, self._hide_flow_bar_if_idle)

    def _hide_flow_bar_if_idle(self):
        if not self._flow_active:
            self.flow_bar.hide()

    def _cancel_flow(self):
        if not self._flow_active:
            return
        self._flow_active = False
        self._flow_cancelled = True
        # 只停当前正在跑的那一步；即使用户已经切到别的页签也能停对。
        # 后续步骤因为 _flow_active=False 不会再启动。
        try:
            if self._flow_stage == "transcription":
                self.transcription_interface.video_info_card.stop()
            elif self._flow_stage == "subtitle":
                self.subtitle_optimization_interface.cancel_optimization()
            elif self._flow_stage == "synthesis":
                self.video_synthesis_interface.stop()
        except Exception:
            pass
        self._flow_stage = ""
        self.flow_status.setText(self.tr("已取消"))
        self.flow_cancel.setEnabled(False)
        QTimer.singleShot(2000, self._hide_flow_bar_if_idle)

    def addSubInterface(self, widget, objectName, text):
        # 添加子界面到堆叠控件和分段控件
        widget.setObjectName(objectName)
        self.stackedWidget.addWidget(widget)
        self.pivot.addItem(
            routeKey=objectName,
            text=text,
            onClick=lambda _checked=False, w=widget: self._on_pivot_clicked(w),
        )

    def onCurrentIndexChanged(self, index):
        # 当堆叠控件的当前索引改变时，更新分段控件的当前项
        widget = self.stackedWidget.widget(index)
        if widget:
            self.pivot.setCurrentItem(widget.objectName())

    def closeEvent(self, event):
        # 关闭事件，关闭所有子界面
        self.task_creation_interface.close()
        self.transcription_interface.close()
        self.subtitle_optimization_interface.close()
        self.video_synthesis_interface.close()
        super().closeEvent(event)
