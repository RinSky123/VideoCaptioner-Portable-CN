import json
import os

from PyQt5.QtCore import QIODevice, QSaveFile, Qt, QTimer
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from videocaptioner.ui.components.tool_layout import configure_tool_layout, fit_tool_header, ToolFileTable
from qfluentwidgets import (
    PrimaryPushButton,
    Action,
    ComboBox,
    InfoBar,
    InfoBarPosition,
    ProgressBar,
    PushButton,
    RoundMenu,
    BodyLabel,
    SubtitleLabel,
)
from qfluentwidgets import (
    FluentIcon as FIF,
)

from videocaptioner.config import APPDATA_PATH
from videocaptioner.core.constant import (
    INFOBAR_DURATION_INFO,
    INFOBAR_DURATION_SUCCESS,
    INFOBAR_DURATION_WARNING,
)
from videocaptioner.core.entities import (
    BatchTaskStatus,
    BatchTaskType,
    SupportedAudioFormats,
    SupportedSubtitleFormats,
    SupportedVideoFormats,
)
from videocaptioner.core.utils.platform_utils import open_folder
from videocaptioner.ui.common.config import cfg
from videocaptioner.ui.common.task_notification import notify_task
from videocaptioner.ui.thread.batch_process_thread import (
    BatchProcessThread,
    BatchTask,
)


class BatchProcessInterface(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("batchProcessInterface")
        self.setWindowTitle(self.tr("批量处理"))
        self.setAcceptDrops(True)
        self.batch_thread = BatchProcessThread()
        self._queue_path = APPDATA_PATH / "batch_queue.json"
        self._queue_warning = False
        self._load_failed = False
        self._pending = self._load_queue()
        self._batch_notice_active = False
        self._batch_notice_done = 0
        self._batch_notice_failed = 0
        self._batch_notice_type = ""
        self._batch_notice_error = ""

        self.init_ui()
        self.setup_connections()

    def init_ui(self):
        # 创建主布局
        main_layout = QVBoxLayout(self)
        configure_tool_layout(main_layout)
        main_layout.addWidget(SubtitleLabel(self.tr("批量处理"), self))

        # 顶部控制区域
        top_layout = QHBoxLayout()
        top_layout.setSpacing(8)

        # 任务类型选择
        self.task_type_combo = ComboBox()
        self.task_type_combo.addItems([str(task_type) for task_type in BatchTaskType])
        initial_mode = self._pending[0] if self._pending else BatchTaskType.FULL_PROCESS
        self.task_type_combo.setCurrentText(str(initial_mode))

        # 任务类型说明
        self.task_type_descriptions = {
            str(BatchTaskType.TRANSCRIBE): self.tr("仅进行语音识别，生成字幕文件"),
            str(BatchTaskType.SUBTITLE): self.tr("对已有字幕进行分割、优化或翻译"),
            str(BatchTaskType.TRANS_SUB): self.tr("先转录再处理字幕，不合成视频"),
            str(BatchTaskType.FULL_PROCESS): self.tr("转录 → 字幕处理 → 合成视频"),
        }

        # 控制按钮
        self.add_file_btn = PushButton(self.tr("添加文件"), icon=FIF.ADD)
        self.start_all_btn = PrimaryPushButton(self.tr("开始处理"), icon=FIF.PLAY)
        self.clear_btn = PushButton(self.tr("清空"), icon=FIF.BROOM)
        self.remove_btn = PushButton(self.tr("移除选中"), icon=FIF.DELETE)
        self.remove_btn.setToolTip(self.tr("移除选中任务，正在处理的任务会被取消"))
        self.remove_btn.clicked.connect(self._remove_selected)
        self.task_description = BodyLabel("", self)
        self._update_task_description()
        cfg.need_video.valueChanged.connect(self._update_task_description)
        main_layout.addWidget(self.task_description)
        if self._pending:
            self._show_restore_bar(main_layout)
        top_layout.addWidget(self.add_file_btn)
        top_layout.addWidget(self.remove_btn)
        top_layout.addWidget(self.clear_btn)
        top_layout.addStretch(1)
        top_layout.addWidget(BodyLabel(self.tr("任务类型"), self))
        top_layout.addWidget(self.task_type_combo)
        self.task_table = ToolFileTable(self, self.tr("拖入文件，或点击上方「添加文件」"))
        if self._pending:
            self.task_table.set_empty_hint(self.tr("恢复后需手动开始，按当前设置从头处理"))
        self.task_table.setColumnCount(3)
        self.task_table.setHorizontalHeaderLabels(["文件", "进度", "状态"])

        # 设置表格样式
        self.task_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.task_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.task_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
        self.task_table.setColumnWidth(1, 250)  # 进度条列宽
        self.task_table.setColumnWidth(2, 160)  # 状态列宽

        self.task_table.setEditTriggers(QTableWidget.NoEditTriggers)

        # 设置表格大小策略
        self.task_table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.task_table.setMinimumHeight(300)  # 设置最小高度

        # 连接双击信号
        self.task_table.doubleClicked.connect(self.on_table_double_clicked)

        # 添加到主布局
        main_layout.addLayout(top_layout)
        main_layout.addWidget(self.task_table, 1)
        footer = QHBoxLayout()
        self.task_summary = BodyLabel("", self)
        footer.addWidget(self.task_summary, 1)
        self.retry_btn = PushButton(self.tr("重试失败项"), icon=FIF.SYNC)
        self.retry_btn.setToolTip(self.tr("仅重新运行失败的任务，使用当前设置从头处理"))
        self.retry_btn.clicked.connect(self.retry_failed)
        footer.addWidget(self.retry_btn)
        footer.addWidget(self.start_all_btn)
        main_layout.addLayout(footer)
        self.task_table.itemSelectionChanged.connect(self._update_actions)
        self.task_table.model().rowsRemoved.connect(self._update_actions)
        self.task_table.model().modelReset.connect(self._update_actions)
        self._update_actions()

        # 连接信号
        self.add_file_btn.clicked.connect(self.on_add_file_clicked)
        self.start_all_btn.clicked.connect(self.start_all_tasks)
        self.clear_btn.clicked.connect(self.clear_tasks)
        self.task_type_combo.currentTextChanged.connect(self.on_task_type_changed)

    def showEvent(self, event):
        super().showEvent(event)
        if self._load_failed:
            self._load_failed = False
            InfoBar.warning(self.tr("无法读取上次队列"), self.tr("请重新添加文件"),
                            parent=self, position=InfoBarPosition.TOP, duration=INFOBAR_DURATION_WARNING)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        fit_tool_header(self.layout(), event.size())
        self.task_description.show()
        narrow = event.size().width() < 820
        self.task_table.setColumnWidth(1, 154 if narrow else 250)
        self.task_table.setColumnWidth(2, 104 if narrow else 160)

    def setup_connections(self):
        # 批处理线程信号连接
        self.batch_thread.task_progress.connect(self.update_task_progress)
        self.batch_thread.task_error.connect(self.on_task_error)
        self.batch_thread.task_completed.connect(self.on_task_completed)

        # 表格右键菜单
        self.task_table.setContextMenuPolicy(Qt.CustomContextMenu)  # type: ignore
        self.task_table.customContextMenuRequested.connect(self.show_context_menu)

    def on_add_file_clicked(self):
        task_type = BatchTaskType(self.task_type_combo.currentText())
        file_filter = ""
        if task_type in [
            BatchTaskType.TRANSCRIBE,
            BatchTaskType.TRANS_SUB,
            BatchTaskType.FULL_PROCESS,
        ]:
            # 获取所有支持的音视频格式
            audio_formats = [f"*.{fmt.value}" for fmt in SupportedAudioFormats]
            video_formats = [f"*.{fmt.value}" for fmt in SupportedVideoFormats]
            formats = audio_formats + video_formats
            file_filter = f"音视频文件 ({' '.join(formats)})"
        elif task_type == BatchTaskType.SUBTITLE:
            # 获取所有支持的字幕格式
            subtitle_formats = [f"*.{fmt.value}" for fmt in SupportedSubtitleFormats]
            file_filter = f"字幕文件 ({' '.join(subtitle_formats)})"

        files, _ = QFileDialog.getOpenFileNames(self, "选择文件", "", file_filter)
        if files:
            self.add_files(files)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        files = [url.toLocalFile() for url in event.mimeData().urls()]
        self.add_files(files)

    def add_files(self, file_paths):
        if self._pending:
            return
        task_type = BatchTaskType(self.task_type_combo.currentText())

        # 展开文件夹为其中的文件（最多 3 层深度）
        max_depth = 3
        expanded = []
        for path in file_paths:
            if os.path.isdir(path):
                for root, dirs, files in os.walk(path):
                    depth = root.replace(path, "").count(os.sep)
                    if depth >= max_depth:
                        dirs.clear()
                        continue
                    expanded.extend(os.path.join(root, f) for f in files)
            else:
                expanded.append(path)
        file_paths = expanded

        # 检查文件是否存在并收集不存在的文件
        non_existent_files = []
        valid_files = []
        for file_path in file_paths:
            if not os.path.exists(file_path):
                non_existent_files.append(os.path.basename(file_path))
            else:
                valid_files.append(file_path)

        # 如果有不存在的文件，显示警告
        if non_existent_files:
            InfoBar.warning(
                title="文件不存在",
                content=f"以下文件不存在：\n{', '.join(non_existent_files)}",
                duration=INFOBAR_DURATION_WARNING,
                position=InfoBarPosition.TOP,
                parent=self,
            )

        # 如果没有有效文件，直接返回
        if not valid_files:
            return

        # 对有效文件按文件名排序
        valid_files = [os.path.abspath(path) for path in valid_files]
        valid_files.sort(key=lambda x: os.path.basename(x).lower())

        # 如果表格为空，自动检测文件类型并设置任务类型
        if self.task_table.rowCount() == 0 and self.task_type_combo.currentIndex() == 0:
            first_file = valid_files[0].lower()
            is_subtitle = any(
                first_file.endswith(f".{fmt.value}") for fmt in SupportedSubtitleFormats
            )
            if is_subtitle:
                self.task_type_combo.setCurrentText(str(BatchTaskType.SUBTITLE))
                task_type = BatchTaskType.SUBTITLE
            # elif is_media:
            #     self.task_type_combo.setCurrentText(str(BatchTaskType.FULL_PROCESS))
            #     task_type = BatchTaskType.FULL_PROCESS

        # 过滤文件类型
        valid_files = self.filter_files(valid_files, task_type)

        if not valid_files:
            InfoBar.warning(
                title="无效文件",
                content="请选择正确的文件类型",
                duration=INFOBAR_DURATION_WARNING,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return

        for file_path in valid_files:
            # 检查是否已存在相同任务
            exists = False
            for row in range(self.task_table.rowCount()):
                if os.path.normcase(self.task_table.item(row, 0).toolTip()) == os.path.normcase(file_path):
                    exists = True
                    InfoBar.warning(
                        title="任务已存在",
                        content="任务已存在",
                        duration=INFOBAR_DURATION_WARNING,
                        position=InfoBarPosition.TOP,
                        parent=self,
                    )
                    break

            if not exists:
                self.add_task_to_table(file_path)
        self._save_queue()

    def filter_files(self, file_paths, task_type: BatchTaskType):
        valid_extensions = {}

        # 根据任务类型设置有效的扩展名
        if task_type in [
            BatchTaskType.TRANSCRIBE,
            BatchTaskType.TRANS_SUB,
            BatchTaskType.FULL_PROCESS,
        ]:
            valid_extensions = {f".{fmt.value}" for fmt in SupportedAudioFormats} | {
                f".{fmt.value}" for fmt in SupportedVideoFormats
            }
        elif task_type == BatchTaskType.SUBTITLE:
            valid_extensions = {f".{fmt.value}" for fmt in SupportedSubtitleFormats}

        return [
            f
            for f in file_paths
            if any(f.lower().endswith(ext) for ext in valid_extensions)
        ]

    def add_task_to_table(self, file_path):
        row = self.task_table.rowCount()
        self.task_table.insertRow(row)

        # 文件名
        file_name = QTableWidgetItem(os.path.basename(file_path))
        file_name.setToolTip(file_path)
        self.task_table.setItem(row, 0, file_name)

        # 进度条
        progress_bar = ProgressBar()
        progress_bar.setRange(0, 100)
        progress_bar.setValue(0)
        progress_bar.setFixedHeight(18)
        self.task_table.setCellWidget(row, 1, progress_bar)

        # 状态
        status = QTableWidgetItem(str(BatchTaskStatus.WAITING))
        status.setData(Qt.UserRole, BatchTaskStatus.WAITING.name)
        status.setTextAlignment(Qt.AlignCenter)  # type: ignore
        status.setForeground(Qt.gray)  # type: ignore  # 设置字体颜色为灰色
        font = QFont()
        font.setBold(True)
        status.setFont(font)
        self.task_table.setItem(row, 2, status)

    def _remove_selected(self):
        rows = sorted({i.row() for i in self.task_table.selectedIndexes()}, reverse=True)
        for row in rows:
            self.cancel_task(self.task_table.item(row, 0).toolTip())

    def _rows(self):
        for row in range(self.task_table.rowCount()):
            name = self.task_table.item(row, 0)
            status = self.task_table.item(row, 2)
            if name is not None and status is not None:
                yield row, name.toolTip(), status

    def _update_actions(self, *_):
        count = self.task_table.rowCount()
        states = [item.data(Qt.UserRole) for _, _, item in self._rows()]
        failed = states.count(BatchTaskStatus.FAILED.name)
        summary = self.tr("共 {0} 个任务").format(count)
        if failed:
            summary += self.tr(" · {0} 个失败").format(failed)
        self.task_summary.setText(summary)
        self.start_all_btn.setEnabled(BatchTaskStatus.WAITING.name in states)
        self.retry_btn.setEnabled(failed > 0)
        self.clear_btn.setEnabled(count > 0)
        self.remove_btn.setEnabled(bool(self.task_table.selectedIndexes()))

    def _load_queue(self):
        if not self._queue_path.exists():
            return None
        try:
            data = json.loads(self._queue_path.read_text(encoding="utf-8"))
            mode = BatchTaskType[data["mode"]]
            entries = {}
            for item in data["items"]:
                path = item["path"]
                if isinstance(path, str) and os.path.isabs(path) and self.filter_files([path], mode):
                    state = BatchTaskStatus[item["status"]]
                    if state != BatchTaskStatus.COMPLETED:
                        entries[path] = state
            if entries:
                return mode, entries
        except (OSError, ValueError, KeyError, TypeError):
            self._load_failed = True
        return None

    def _save_queue(self):
        if self._pending:
            return
        self._update_actions()
        # 仅保存文件、类型和状态，不写配置、密钥或可能包含请求详情的错误原文。
        data = {
            "mode": BatchTaskType(self.task_type_combo.currentText()).name,
            "items": [
                {"path": path, "status": item.data(Qt.UserRole)}
                for _, path, item in self._rows()
                if item.data(Qt.UserRole) != BatchTaskStatus.COMPLETED.name
            ],
        }
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        try:
            self._queue_path.parent.mkdir(parents=True, exist_ok=True)
            target = QSaveFile(str(self._queue_path))
            if not target.open(QIODevice.WriteOnly):
                raise OSError(target.errorString())
            if target.write(payload) != len(payload) or not target.commit():
                raise OSError(target.errorString())
            self._queue_warning = False
        except OSError as exc:
            if not self._queue_warning:
                InfoBar.warning(self.tr("无法保存批量队列"), str(exc), parent=self,
                                position=InfoBarPosition.TOP, duration=INFOBAR_DURATION_WARNING)
            self._queue_warning = True

    def _show_restore_bar(self, layout):
        mode, entries = self._pending
        self.recovery_bar = QWidget(self)
        row = QHBoxLayout(self.recovery_bar)
        row.setContentsMargins(0, 0, 0, 0)
        label = BodyLabel(self.tr("上次有 {0} 个未完成任务（{1}）").format(len(entries), mode), self)
        row.addWidget(label, 1)
        restore = PushButton(self.tr("恢复队列"), self)
        restore.setToolTip(self.tr("仅恢复列表；手动开始后按当前设置从头处理"))
        restore.clicked.connect(lambda: self._resolve_queue(True))
        discard = PushButton(self.tr("放弃"), self)
        discard.clicked.connect(lambda: self._resolve_queue(False))
        row.addWidget(restore)
        row.addWidget(discard)
        layout.addWidget(self.recovery_bar)
        self.add_file_btn.setEnabled(False)
        self.task_type_combo.setEnabled(False)
        self.setAcceptDrops(False)

    def _resolve_queue(self, restore):
        if not self._pending:
            return
        _, entries = self._pending
        if restore:
            for path, state in entries.items():
                self.add_task_to_table(path)
                item = self.task_table.item(self.task_table.rowCount() - 1, 2)
                if not os.path.isfile(path):
                    self._set_failed(item, self.tr("文件缺失"), self.tr("请在原位置恢复文件后重试"))
                elif state == BatchTaskStatus.FAILED:
                    self._set_failed(item, self.tr("失败"), self.tr("上次处理失败，可重试"))
        self._pending = None
        self.recovery_bar.hide()
        self.task_table.set_empty_hint(self.tr("拖入文件，或点击上方「添加文件」"))
        self.add_file_btn.setEnabled(True)
        self.task_type_combo.setEnabled(True)
        self.setAcceptDrops(True)
        self._save_queue()

    def show_context_menu(self, pos):
        row = self.task_table.rowAt(pos.y())
        if row < 0:
            return

        menu = RoundMenu(parent=self)
        file_path = self.task_table.item(row, 0).toolTip()
        status = self.task_table.item(row, 2).data(Qt.UserRole)
        retry = status == BatchTaskStatus.FAILED.name
        start_action = Action(FIF.SYNC if retry else FIF.PLAY, self.tr("重试") if retry else self.tr("开始"))
        start_action.triggered.connect(lambda: self.start_task(file_path))
        menu.addAction(start_action)

        cancel_action = Action(FIF.CLOSE, "取消")
        cancel_action.triggered.connect(lambda: self.cancel_task(file_path))
        menu.addAction(cancel_action)

        menu.addSeparator()
        open_folder_action = Action(FIF.FOLDER, "打开输出文件夹")
        open_folder_action.triggered.connect(lambda: self.open_output_folder(file_path))
        menu.addAction(open_folder_action)

        if not retry and status != BatchTaskStatus.WAITING.name:
            start_action.setEnabled(False)

        menu.aboutToHide.connect(menu.deleteLater)
        menu.exec(self.task_table.viewport().mapToGlobal(pos))

    def open_output_folder(self, file_path: str):
        # 根据任务类型和文件路径确定输出文件夹
        task_type = BatchTaskType(self.task_type_combo.currentText())
        file_dir = os.path.dirname(file_path)

        if task_type == BatchTaskType.FULL_PROCESS:
            # 对于全流程任务，输出在视频同目录下
            output_dir = file_dir
        else:
            # 其他任务输出在文件同目录下
            output_dir = file_dir

        open_folder(output_dir)

    def update_task_progress(self, file_path: str, progress: int, status: str):
        for row in range(self.task_table.rowCount()):
            if self.task_table.item(row, 0).toolTip() == file_path:
                # 更新进度条
                progress_bar = self.task_table.cellWidget(row, 1)
                progress_bar.setValue(progress)
                # 更新状态
                self.task_table.item(row, 2).setText(status)
                break

    @staticmethod
    def _set_failed(item, text, detail):
        item.setData(Qt.UserRole, BatchTaskStatus.FAILED.name)
        item.setText(text)
        item.setToolTip(detail)
        item.setForeground(QColor("#dc5959"))

    def on_task_error(self, file_path: str, error: str):
        matched = False
        for _, path, item in self._rows():
            if path == file_path:
                self._set_failed(item, str(BatchTaskStatus.FAILED), error)
                self._save_queue()
                matched = True
                break
        if matched and self._batch_notice_active:
            self._batch_notice_failed += 1
            self._batch_notice_error = str(error or "")
            QTimer.singleShot(0, self._maybe_notify_batch_done)

    def on_task_completed(self, file_path: str):
        matched = False
        for row, path, item in self._rows():
            if path == file_path:
                item.setData(Qt.UserRole, BatchTaskStatus.COMPLETED.name)
                item.setText(str(BatchTaskStatus.COMPLETED))
                item.setToolTip("")
                item.setForeground(QColor("#13A10E"))
                self.task_table.cellWidget(row, 1).setValue(100)
                self._save_queue()
                matched = True
                break
        if matched and self._batch_notice_active:
            self._batch_notice_done += 1
            QTimer.singleShot(0, self._maybe_notify_batch_done)

    def _maybe_notify_batch_done(self):
        if not self._batch_notice_active:
            return
        if not self.batch_thread.is_idle():
            return
        done = self._batch_notice_done
        failed = self._batch_notice_failed
        mode = self._batch_notice_type or "批量任务"
        error = self._batch_notice_error
        self._batch_notice_active = False
        self._batch_notice_done = 0
        self._batch_notice_failed = 0
        self._batch_notice_type = ""
        self._batch_notice_error = ""
        if done == 0 and failed == 0:
            return
        if failed == 0:
            notify_task("批量处理完成", f"{mode}：完成 {done} 个任务")
        elif done == 0:
            detail = f"{mode}：{failed} 个任务失败"
            if error:
                detail += f"。{error}"
            notify_task("批量处理失败", detail, success=False)
        else:
            detail = f"{mode}：完成 {done} 个，失败 {failed} 个"
            if error:
                detail += f"。{error}"
            notify_task("批量处理部分失败", detail, success=False)

    def _enqueue(self, states, only_path=None):
        mode = BatchTaskType(self.task_type_combo.currentText())
        was_idle = self.batch_thread.is_idle()
        started = 0
        for row, path, item in self._rows():
            if only_path is not None and path != only_path:
                continue
            if item.data(Qt.UserRole) not in states:
                continue
            if not os.path.isfile(path):
                self._set_failed(item, self.tr("文件缺失"), self.tr("请在原位置恢复文件后重试"))
                continue
            if self.batch_thread.add_task(BatchTask(path, mode)):
                item.setData(Qt.UserRole, BatchTaskStatus.RUNNING.name)
                item.setText(self.tr("排队中"))
                item.setForeground(Qt.gray)
                self.task_table.cellWidget(row, 1).setValue(0)
                started += 1
        self._save_queue()
        if started:
            if was_idle:
                self._batch_notice_done = 0
                self._batch_notice_failed = 0
                self._batch_notice_error = ""
                self._batch_notice_type = str(mode)
                self._batch_notice_active = True
            elif not self._batch_notice_active:
                self._batch_notice_done = 0
                self._batch_notice_failed = 0
                self._batch_notice_error = ""
                self._batch_notice_type = str(mode)
                self._batch_notice_active = True
            InfoBar.success(self.tr("开始处理"), self.tr("已加入队列：{0} 个任务").format(started),
                            duration=INFOBAR_DURATION_SUCCESS, position=InfoBarPosition.TOP, parent=self)

    def start_all_tasks(self):
        self._enqueue({BatchTaskStatus.WAITING.name})

    def retry_failed(self):
        self._enqueue({BatchTaskStatus.FAILED.name})

    def start_task(self, file_path: str):
        self._enqueue({BatchTaskStatus.WAITING.name, BatchTaskStatus.FAILED.name}, file_path)

    def cancel_task(self, file_path: str):
        self.batch_thread.stop_task(file_path)
        # 从表格中移除任务
        for row in range(self.task_table.rowCount()):
            if self.task_table.item(row, 0).toolTip() == file_path:
                self.task_table.removeRow(row)
                self._save_queue()
                break

    def clear_tasks(self):
        self.batch_thread.stop_all()
        self.task_table.setRowCount(0)
        self._save_queue()

    def _update_task_description(self):
        task_type = self.task_type_combo.currentText()
        description = self.task_type_descriptions.get(task_type, "")
        if task_type == str(BatchTaskType.FULL_PROCESS) and not cfg.need_video.value:
            description = self.tr("转录 → 字幕处理 → 不合成视频")
        self.task_description.setText(description)

    def on_task_type_changed(self, task_type: str):
        self._update_task_description()
        # 清空当前任务列表
        self.clear_tasks()

    def closeEvent(self, event):
        self.batch_thread.stop_all()
        super().closeEvent(event)

    def on_table_double_clicked(self, index):
        """处理表格双击事件"""
        row = index.row()
        file_path = self.task_table.item(row, 0).toolTip()
        self.open_output_folder(file_path)
