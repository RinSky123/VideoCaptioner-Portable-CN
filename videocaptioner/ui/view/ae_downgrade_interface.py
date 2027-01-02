"""After Effects 工程降级界面。"""

import os
from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)
from videocaptioner.ui.components.tool_layout import configure_tool_layout
from qfluentwidgets import (
    PrimaryPushButton,
    BodyLabel,
    ComboBox,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    ProgressBar,
    PushButton,
    SubtitleLabel,
)
from qfluentwidgets import FluentIcon as FIF

from videocaptioner.core.constant import (
    INFOBAR_DURATION_ERROR,
    INFOBAR_DURATION_SUCCESS,
    INFOBAR_DURATION_WARNING,
)
from videocaptioner.core.utils.ae_project import (
    AE_TARGETS,
    downgrade_aep,
    inspect_aep,
    suggested_output,
)
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.ui.common.task_notification import notify_task
from videocaptioner.core.utils.platform_utils import open_folder
from videocaptioner.ui.view.transcode_interface import FileListWidget

logger = setup_logger("ae_downgrade_interface")

AE_EXTS = {".aep", ".aepx", ".aet"}


class _AeProbeThread(QThread):
    done = pyqtSignal(object, str)

    def __init__(self, path: str):
        super().__init__()
        self.path = path

    def run(self):
        try:
            self.done.emit(inspect_aep(self.path), "")
        except Exception as e:
            logger.exception("读取 AE 工程失败")
            self.done.emit(None, str(e))


class _AeDowngradeThread(QThread):
    progress = pyqtSignal(int, str)
    file_done = pyqtSignal(str, bool, str)
    done = pyqtSignal(list, list)

    def __init__(self, jobs: list, out_dir: str):
        super().__init__()
        self.jobs = jobs
        self.out_dir = out_dir

    def run(self):
        saved = []
        errors = []
        for job in self.jobs:
            src = job["src"]
            target = job["target"]
            self.progress.emit(5, f"正在降级：{Path(src).name}")
            try:
                before = inspect_aep(src)
                dst = suggested_output(src, target, self.out_dir)
                after = downgrade_aep(src, str(dst), target)
                saved.append(str(dst))
                note = ""
                if before.year is not None and target >= before.year:
                    note = "目标版本不低于原工程，可能没有实际变化"
                elif before.year is not None:
                    note = f"AE {before.year} → AE {after.year}"
                self.progress.emit(100, "完成")
                self.file_done.emit(src, True, note)
            except Exception as e:
                logger.warning("AE 工程降级失败 %s: %s", src, e)
                errors.append(f"{Path(src).name}：{e}")
                self.file_done.emit(src, False, str(e))
        self.done.emit(saved, errors)


class AEDowngradeInterface(QWidget):
    """After Effects 工程降级。"""

    def __init__(self, parent=None, embedded: bool = False):
        super().__init__(parent=parent)
        self.embedded = embedded
        self.setObjectName("aeDowngradeInterface")
        self.setWindowTitle(self.tr("AE 工程降级"))
        self.setAcceptDrops(True)

        self.probe_thread = None
        self.worker = None
        self._probe_path = ""
        self._notes = []

        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        configure_tool_layout(layout, embedded=self.embedded)

        if not self.embedded:
            title = SubtitleLabel(self.tr("After Effects 工程降级"), self)
            desc = BodyLabel(
                self.tr(
                    "把高版本 After Effects 保存的 .aep / .aepx 工程改成低版本可打开的格式。"
                    "整个过程在本机完成，文件不会上传；转换会生成新文件，原工程保持不变。"
                ),
                self,
            )
            desc.setWordWrap(True)
            layout.addWidget(title)
            layout.addWidget(desc)

        opts = QHBoxLayout()
        opts.setSpacing(8)
        opts.addWidget(BodyLabel(self.tr("目标版本"), self))
        self.target = ComboBox(self)
        for label, year in AE_TARGETS:
            self.target.addItem(label, userData=year)
        default_index = next(
            (i for i, (_, year) in enumerate(AE_TARGETS) if year == 2023), 0
        )
        self.target.setCurrentIndex(default_index)
        opts.addWidget(self.target)
        opts.addSpacing(16)
        self.file_info = BodyLabel(self.tr("加入工程后会显示原版本。"), self)
        self.file_info.setStyleSheet("color: #888888; font-size: 12px;")
        opts.addWidget(self.file_info, 1)
        layout.addLayout(opts)

        self.files = FileListWidget(
            self.tr("添加 .aep / .aepx 工程"), AE_EXTS, True, self
        )
        self.files.changed.connect(self._probe)
        layout.addWidget(self.files, 1)

        warning = BodyLabel(
            self.tr(
                "只改工程版本头和 XMP 年份，不翻译高版本专属效果或第三方插件。"
                "复杂工程、新特效或新序列化格式在低版本中仍可能打不开或丢效果，"
                "请先用副本测试。"
            ),
            self,
        )
        warning.setStyleSheet("color: #d48a00; font-size: 12px;")
        warning.setWordWrap(True)
        layout.addWidget(warning)

        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        out_row.addWidget(BodyLabel(self.tr("输出目录"), self))
        self.out_edit = LineEdit(self)
        self.out_edit.setPlaceholderText(self.tr("留空表示输出到每个源文件所在目录"))
        self.out_edit.setClearButtonEnabled(True)
        out_row.addWidget(self.out_edit, 1)
        out_btn = PushButton(self.tr("选择…"), self, FIF.FOLDER)
        out_btn.clicked.connect(self._choose_out_dir)
        out_row.addWidget(out_btn)
        layout.addLayout(out_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.progress = ProgressBar(self)
        self.progress.setValue(0)
        self.status_label = BodyLabel(self.tr("就绪"), self)
        self.status_label.setFixedWidth(212)
        self.open_btn = PushButton(self.tr("打开输出目录"), self, FIF.FOLDER)
        self.open_btn.clicked.connect(self._open_output)
        self.convert_btn = PrimaryPushButton(self.tr("开始降级"), self, FIF.PLAY)
        self.convert_btn.clicked.connect(self._start)
        self.convert_btn.setEnabled(False)
        self.files.changed.connect(lambda: self.convert_btn.setEnabled(bool(self.files.files) and self.worker is None))

        action_row.addWidget(self.progress, 1)
        action_row.addWidget(self.status_label)
        action_row.addWidget(self.open_btn)
        action_row.addWidget(self.convert_btn)
        layout.addLayout(action_row)

    def _probe(self):
        if not self.files.files:
            self.file_info.setText(self.tr("加入工程后会显示原版本。"))
            return
        path = self.files.files[0]
        self._probe_path = path
        self.probe_thread = _AeProbeThread(path)
        self.probe_thread.done.connect(
            lambda info, err, p=path: self._on_probed(info, err, p)
        )
        self.probe_thread.start()
        self.status_label.setText(self.tr("正在读取工程版本…"))

    def _on_probed(self, info, error: str, path: str):
        if self._probe_path != path:
            return
        self.status_label.setText(self.tr("就绪"))
        if error or info is None:
            self.file_info.setText(self.tr("读取失败：") + (error or ""))
            return
        self.file_info.setText(self.tr("检测到：") + info.display_name())
        if info.year and 2019 <= info.year <= 2026:
            target_year = info.year - 1
            for index in range(self.target.count()):
                if int(self.target.itemData(index) or 0) == target_year:
                    self.target.setCurrentIndex(index)
                    break

    def _start(self):
        if self.worker is not None and self.worker.isRunning():
            return
        if not self.files.files:
            self._warn(self.tr("请先添加 .aep / .aepx 工程"))
            return

        target = int(self.target.currentData() or 2023)
        jobs = [{"src": f, "target": target} for f in self.files.files]

        self.convert_btn.setEnabled(False)
        self.progress.setValue(0)
        self.status_label.setText(self.tr("开始降级…"))
        self._notes = []
        self.files.reset_status()
        self.files.setEnabled(False)

        self.worker = _AeDowngradeThread(jobs, self.out_edit.text().strip())
        self.worker.progress.connect(self._on_progress)
        self.worker.file_done.connect(self._on_file_done)
        self.worker.done.connect(self._on_done)
        self.worker.start()

    def _on_progress(self, pct: int, message: str):
        self.progress.setValue(max(0, min(100, pct)))
        if message:
            self.status_label.setText(message)

    def _on_file_done(self, src: str, ok: bool, message: str):
        self.files.set_status(src, self.tr("完成") if ok else self.tr("失败"))
        if ok and message:
            self._notes.append(message)
            self.status_label.setText(message)

    def _on_done(self, saved: list, errors: list):
        self.convert_btn.setEnabled(True)
        self.files.setEnabled(True)
        if saved:
            self.progress.setValue(100)
            self.status_label.setText(self.tr(f"完成，共 {len(saved)} 个工程"))
            InfoBar.success(
                self.tr("降级完成"),
                self.tr(f"已生成 {len(saved)} 个新工程"),
                duration=INFOBAR_DURATION_SUCCESS,
                position=InfoBarPosition.TOP,
                parent=self,
            )
        else:
            self.status_label.setText(self.tr("没有生成文件"))

        if self._notes:
            InfoBar.info(
                self.tr("结果"),
                "\n".join(dict.fromkeys(self._notes))[:500],
                duration=6000,
                position=InfoBarPosition.TOP,
                parent=self,
            )
        if errors:
            InfoBar.warning(
                self.tr("部分工程失败"),
                "\n".join(errors[:5]),
                duration=INFOBAR_DURATION_ERROR,
                position=InfoBarPosition.TOP,
                parent=self,
            )
        if saved and not errors:
            notify_task("AE 工程降级完成", f"已生成 {len(saved)} 个新工程")
        elif errors:
            title = "AE 工程降级部分失败" if saved else "AE 工程降级失败"
            detail = errors[0]
            if len(errors) > 1:
                detail = f"成功 {len(saved)} 个，失败 {len(errors)} 个：{detail}"
            elif saved:
                detail = f"成功 {len(saved)} 个，失败 1 个：{detail}"
            notify_task(title, detail, success=False)
        elif not saved:
            notify_task("AE 工程降级失败", "没有生成文件", success=False)
        self.worker = None

    def _choose_out_dir(self):
        directory = QFileDialog.getExistingDirectory(
            self, self.tr("选择输出目录"), self.out_edit.text().strip()
        )
        if directory:
            self.out_edit.setText(directory)

    def _open_output(self):
        directory = self.out_edit.text().strip()
        if directory and os.path.isdir(directory):
            open_folder(directory)
            return
        if self.files.files:
            open_folder(str(Path(self.files.files[0]).parent))

    def _warn(self, message: str):
        InfoBar.warning(
            self.tr("提示"), message,
            duration=INFOBAR_DURATION_WARNING,
            position=InfoBarPosition.TOP, parent=self,
        )

    def dragEnterEvent(self, event):
        if not event.mimeData().hasUrls():
            event.ignore()
            return
        for url in event.mimeData().urls():
            if Path(url.toLocalFile()).suffix.lower() in AE_EXTS:
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event):
        self.files.add_files([u.toLocalFile() for u in event.mimeData().urls()])

    def shutdown(self):
        if self.worker is not None:
            try:
                self.worker.wait(500)
            except Exception:
                pass
            self.worker = None
        if self.probe_thread is not None:
            try:
                self.probe_thread.wait(500)
            except Exception:
                pass
            self.probe_thread = None
