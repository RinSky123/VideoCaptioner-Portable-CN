"""转码界面：视频 / 音频 / 图片互转，以及多音轨提取。"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QSizePolicy,
    QStackedWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CheckBox,
    ComboBox,
    CompactDoubleSpinBox,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    MessageBoxBase,
    ProgressBar,
    PushButton,
    SegmentedWidget,
    Slider,
    SubtitleLabel,
    TableWidget,
    ToolButton,
)
from qfluentwidgets import FluentIcon as FIF

from videocaptioner.core.constant import (
    INFOBAR_DURATION_ERROR,
    INFOBAR_DURATION_SUCCESS,
    INFOBAR_DURATION_WARNING,
)
from videocaptioner.core.utils.cancellation import CancelToken, CancelledError
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.platform_utils import open_folder
from videocaptioner.core.subtitle.subtitle_convert import (
    SUBTITLE_ENCODINGS,
    SUBTITLE_EXTS,
    SUBTITLE_TARGETS,
    convert_subtitle,
)
from videocaptioner.core.utils.transcoder import (
    AUDIO_TARGETS,
    IMAGE_TARGETS,
    VIDEO_TARGETS,
    MediaInfo,
    _safe_unlink,
    burn_subtitles_to_video,
    convert_image,
    estimate_video_size,
    extract_audio_tracks,
    extract_subtitle_track,
    probe_media,
    sanitize_output_name,
    transcode_audio,
    transcode_video,
    unique_path,
)
from videocaptioner.ui.common.config import cfg
from videocaptioner.ui.common.display_names import short_audio_channel_name
from videocaptioner.ui.components.AudioChannelDialog import AudioChannelDialog
from videocaptioner.ui.task_factory import TaskFactory

logger = setup_logger("transcode_interface")

VIDEO_EXTS = set(VIDEO_TARGETS) | {".m2ts", ".mts", ".mpg", ".mpeg", ".vob", ".asf", ".rmvb"}
AUDIO_EXTS = {
    ".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg", ".opus", ".wma",
    ".ac3", ".aiff", ".ape", ".amr", ".mka",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".ico"}
SUBTITLE_EXTS = {".srt", ".ass", ".ssa", ".vtt"}
AV_EXTS = VIDEO_EXTS | AUDIO_EXTS

BITRATES = ["128k", "192k", "256k", "320k"]


def _format_size(num: int) -> str:
    value = float(num)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} GB"


def _checkable_item(checked: bool = True) -> QTableWidgetItem:
    item = QTableWidgetItem("")
    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)  # type: ignore
    item.setCheckState(Qt.Checked if checked else Qt.Unchecked)  # type: ignore
    return item


def _checked_rows(table: TableWidget) -> list:
    rows = []
    for row in range(table.rowCount()):
        item = table.item(row, 0)
        if item is not None and item.checkState() == Qt.Checked:  # type: ignore
            rows.append(row)
    return rows


def _set_all(table: TableWidget, checked: bool) -> None:
    for row in range(table.rowCount()):
        item = table.item(row, 0)
        if item is not None:
            item.setCheckState(Qt.Checked if checked else Qt.Unchecked)  # type: ignore


class _ProbeThread(QThread):
    done = pyqtSignal(object, str)

    def __init__(self, path: str):
        super().__init__()
        self.path = path

    def run(self):
        try:
            self.done.emit(probe_media(self.path), "")
        except Exception as e:
            logger.exception("读取媒体信息失败")
            self.done.emit(None, str(e))


@dataclass
class _VideoFileState:
    """一个视频文件自己的轨道选择 / 声道 / 硬字幕设置。"""

    info: object = None
    audio_checked: object = None  # None 表示全部
    sub_checked: object = None
    audio_channels: dict = field(default_factory=dict)
    # 轨道序号 -> 自定义名称；只写进输出文件的 title，不改源文件
    audio_names: dict = field(default_factory=dict)
    sub_names: dict = field(default_factory=dict)
    hard_sub: bool = False


class _TrackNameDialog(MessageBoxBase):
    """修改音轨/字幕在输出文件里的名称。"""

    def __init__(self, title: str, current: str = "", parent=None):
        super().__init__(parent)
        self.titleLabel = BodyLabel(title, self)
        self.nameEdit = LineEdit(self)
        self.nameEdit.setText(current)
        self.nameEdit.setPlaceholderText(self.tr("留空恢复原名称"))
        self.nameEdit.setClearButtonEnabled(True)
        hint = BodyLabel(
            self.tr("只改输出文件里的轨道名称，不会修改源文件。"), self
        )
        hint.setStyleSheet("color: #888888; font-size: 12px;")
        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self.nameEdit)
        self.viewLayout.addWidget(hint)
        self.yesButton.setText(self.tr("确定"))
        self.cancelButton.setText(self.tr("取消"))
        self.widget.setMinimumWidth(380)
        self.nameEdit.selectAll()

    def name(self) -> str:
        return self.nameEdit.text().strip()


class _RunThread(QThread):
    progress = pyqtSignal(int, str)
    file_done = pyqtSignal(str, bool, str)
    done = pyqtSignal(list, list)

    def __init__(self, jobs: list, out_dir: str):
        super().__init__()
        self.jobs = jobs
        self.out_dir = out_dir
        self.token = CancelToken()

    def cancel(self):
        self.token.cancel()

    def _run_job(self, job: dict):
        kind = job["kind"]
        src = job["src"]

        if kind == "video":
            stem = job.get("out_stem") or Path(src).stem
            dst = unique_path(
                Path(self.out_dir or Path(src).parent) / f"{stem}{job['ext']}"
            )
            if job.get("hard_sub"):
                sub_file = job.get("hard_sub_file")
                temp_srt = None
                if not sub_file:
                    temp_srt = dst.with_name(
                        f".vc_hardsub_{abs(hash(str(dst))) % 100000000}.srt"
                    )
                    extract_subtitle_track(
                        src, str(temp_srt),
                        job.get("hard_sub_ordinal") or 0,
                        self.token,
                    )
                    sub_file = str(temp_srt)
                try:
                    return [
                        burn_subtitles_to_video(
                            src, sub_file, str(dst),
                            ass_style=job.get("ass_style", ""),
                            rounded_style=job.get("rounded_style"),
                            render_mode=job.get("render_mode", "ASS_STYLE"),
                            layout=job.get("layout", "ONLY_ORIGINAL"),
                            audio_ordinals=job["audio"],
                            extra_audio=job.get("extra_audio"),
                            audio_channels=job.get("audio_channels"),
                            audio_names=job.get("audio_names"),
                            progress=self.progress.emit,
                            cancel_token=self.token,
                        )
                    ]
                finally:
                    if temp_srt is not None:
                        _safe_unlink(temp_srt)

            return [
                transcode_video(
                    src, str(dst), job["ext"],
                    audio_ordinals=job["audio"],
                    subtitle_ordinals=job["subs"],
                    mode=job["mode"],
                    info=job.get("info"),
                    progress=self.progress.emit,
                    cancel_token=self.token,
                    extra_audio=job.get("extra_audio"),
                    extra_subtitles=job.get("extra_subtitles"),
                    audio_channels=job.get("audio_channels"),
                    audio_names=job.get("audio_names"),
                    subtitle_names=job.get("sub_names"),
                )
            ]

        if kind == "audio":
            stem = job.get("out_stem") or Path(src).stem
            dst = unique_path(
                Path(self.out_dir or Path(src).parent) / f"{stem}{job['ext']}"
            )
            path = transcode_audio(
                src, str(dst), job["ext"],
                audio_ordinal=job.get("ordinal", 0),
                bitrate=job.get("bitrate", "192k"),
                mode="auto",
                info=job.get("info"),
                progress=self.progress.emit,
                cancel_token=self.token,
            )
            return [(path, [])]

        if kind == "image":
            stem = job.get("out_stem") or Path(src).stem
            dst = unique_path(
                Path(self.out_dir or Path(src).parent) / f"{stem}{job['ext']}"
            )
            self.progress.emit(50, "正在转换图片…")
            path = convert_image(
                src, str(dst), job["ext"], quality=job.get("quality", 90),
                cancel_token=self.token,
            )
            self.progress.emit(100, "完成")
            return [(path, [])]

        if kind == "subtitle":
            stem = job.get("out_stem") or Path(src).stem
            dst = unique_path(
                Path(self.out_dir or Path(src).parent) / f"{stem}{job['ext']}"
            )
            self.progress.emit(30, f"正在转换字幕：{Path(src).name}")
            result = convert_subtitle(
                src, str(dst), job["ext"],
                offset_ms=job.get("offset_ms", 0),
                clean_styles=bool(job.get("clean_styles", True)),
                encoding=job.get("encoding", "auto"),
            )
            self.progress.emit(100, "完成")
            note = (
                f"编码 {result.source_encoding}，{result.cues} 条字幕"
            )
            return [(result.path, [note])]

        if kind == "extract":
            paths, errors = extract_audio_tracks(
                src, self.out_dir or str(Path(src).parent),
                job["ordinals"],
                target_ext=job["ext"],
                bitrate=job.get("bitrate", "192k"),
                info=job.get("info"),
                progress=self.progress.emit,
                cancel_token=self.token,
                audio_channels=job.get("audio_channels"),
            )
            if not paths and errors:
                raise RuntimeError("；".join(errors))
            # 部分音轨失败时仍然保留成功的文件，并把原因作为提示带回
            return [
                (p, errors if i == 0 else []) for i, p in enumerate(paths)
            ]

        return []

    def run(self):
        saved = []
        errors = []
        try:
            for job in self.jobs:
                if self.token.cancelled:
                    break
                self.progress.emit(0, f"正在处理：{Path(job['src']).name}")
                try:
                    results = self._run_job(job)
                    for path, notes in results:
                        # 有些 ffmpeg 失败时仍返回 0/空文件，这里做最后确认，
                        # 避免界面显示“完成”但实际没有文件。
                        output = Path(path)
                        if not output.is_file() or output.stat().st_size <= 0:
                            raise RuntimeError(
                                f"没有生成有效的输出文件：{path}"
                            )
                        saved.append(str(path))
                    note_text = ""
                    if results:
                        note_text = "；".join(results[0][1]) if results[0][1] else ""
                    self.file_done.emit(job["src"], True, note_text)
                except CancelledError:
                    break
                except Exception as e:
                    logger.warning("转码失败 %s: %s", job["src"], e)
                    errors.append(f"{Path(job['src']).name}：{e}")
                    self.file_done.emit(job["src"], False, str(e))
        finally:
            self.done.emit(saved, errors)


class FileListWidget(QWidget):
    """文件列表 + 添加/移除/清空。"""

    changed = pyqtSignal()
    selection_changed = pyqtSignal(str)

    def __init__(
        self,
        label: str,
        exts: set,
        multi: bool = True,
        parent=None,
        editable_names: bool = False,
    ):
        super().__init__(parent)
        self.exts = exts
        self.multi = multi
        self.editable_names = editable_names
        self.status_col = 2
        self.setAcceptDrops(True)

        self.files = []
        # 每个源文件的输出名（不含扩展名）。不再占用表格列，
        # 由表格下方的「输出文件名」输入框编辑。
        self.out_names = {}
        self._refreshing = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        row = QHBoxLayout()
        self.add_btn = PushButton(label, self, FIF.ADD)
        self.add_btn.clicked.connect(self._choose)
        self.remove_btn = PushButton(self.tr("移除选中"), self, FIF.DELETE)
        self.remove_btn.clicked.connect(self._remove_selected)
        self.clear_btn = PushButton(self.tr("清空"), self, FIF.BROOM)
        self.clear_btn.clicked.connect(self.clear)
        self.count_label = BodyLabel(self.tr("还没有选择文件"), self)
        row.addWidget(self.add_btn)
        row.addWidget(self.remove_btn)
        row.addWidget(self.clear_btn)
        row.addWidget(self.count_label, 1)
        layout.addLayout(row)

        self.table = TableWidget(self)
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(
            [self.tr("文件"), self.tr("大小"), self.tr("状态")]
        )
        self.table.setEditTriggers(TableWidget.NoEditTriggers)
        self.table.setBorderVisible(True)
        self.table.setBorderRadius(8)
        self.table.verticalHeader().setDefaultSectionSize(34)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.Fixed)
        header.setSectionResizeMode(2, QHeaderView.Fixed)
        self.table.setColumnWidth(1, 100)
        self.table.setColumnWidth(2, 150)
        # 默认按比例能放下 3 个文件；窗口缩小时表格可以继续变矮，
        # 保证下方按钮不会被挤出窗口，放大时再多显示几行。
        self.table.setMinimumHeight(96)
        self.table.setMaximumHeight(16777215)
        self.table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # 让拖放事件落到 FileListWidget 自己身上
        self.table.setAcceptDrops(False)
        self.table.viewport().setAcceptDrops(False)
        self.table.itemSelectionChanged.connect(self._emit_selection)
        layout.addWidget(self.table, 1)

    # ------------------------------------------------------------ 数据
    def add_files(self, paths):
        added = False
        for path in paths:
            if not os.path.isfile(path):
                continue
            if Path(path).suffix.lower() not in self.exts:
                continue
            if path in self.files:
                continue
            if not self.multi:
                self.files = [path]
                self.out_names = {path: Path(path).stem}
                added = True
                break
            self.files.append(path)
            self.out_names.setdefault(path, Path(path).stem)
            added = True
        if added:
            self._refresh()
            self.changed.emit()

    def clear(self):
        if not self.files:
            return
        self.files = []
        self.out_names.clear()
        self._refresh()
        self.changed.emit()

    def _remove_selected(self):
        rows = {i.row() for i in self.table.selectedIndexes()}
        if not rows:
            return
        removed = [f for idx, f in enumerate(self.files) if idx in rows]
        self.files = [f for idx, f in enumerate(self.files) if idx not in rows]
        for path in removed:
            self.out_names.pop(path, None)
        self._refresh()
        self.changed.emit()

    def _refresh(self):
        self._refreshing = True
        self.table.blockSignals(True)
        try:
            self._rebuild_rows()
        finally:
            self.table.blockSignals(False)
            self._refreshing = False

    def _rebuild_rows(self):
        self.table.setRowCount(len(self.files))
        for row, path in enumerate(self.files):
            p = Path(path)
            name = QTableWidgetItem(p.name)
            name.setToolTip(path)
            # 原文件名只读：这里显示的是源文件，改了也不会重命名它
            name.setFlags(name.flags() & ~Qt.ItemIsEditable)  # type: ignore
            self.table.setItem(row, 0, name)
            try:
                size = _format_size(p.stat().st_size)
            except OSError:
                size = "-"
            size_item = QTableWidgetItem(size)
            size_item.setTextAlignment(Qt.AlignCenter)  # type: ignore
            size_item.setFlags(size_item.flags() & ~Qt.ItemIsEditable)  # type: ignore
            self.table.setItem(row, 1, size_item)
            status_item = QTableWidgetItem(self.tr("等待"))
            status_item.setFlags(status_item.flags() & ~Qt.ItemIsEditable)  # type: ignore
            self.table.setItem(row, self.status_col, status_item)

        self.count_label.setText(
            self.tr(f"已选择 {len(self.files)} 个文件")
            if self.files
            else self.tr("还没有选择文件")
        )
        self.clear_btn.setEnabled(bool(self.files))
        self.remove_btn.setEnabled(bool(self.files))

    def output_stem(self, src: str) -> str:
        """取用户编辑后的输出文件名（不含扩展名）。"""
        if not self.editable_names:
            return Path(src).stem
        return self.out_names.get(src) or Path(src).stem

    def set_output_stem(self, src: str, name: str) -> None:
        """把某个源文件的输出名存下来；空名在生成任务时回退到原文件名。"""
        if not self.editable_names or src not in self.files:
            return
        self.out_names[src] = sanitize_output_name(name)

    def current_source(self) -> str:
        """当前选中的文件；没选中时返回第一个。"""
        if not self.files:
            return ""
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        row = rows[0] if rows else 0
        return self.files[row] if 0 <= row < len(self.files) else ""

    def _emit_selection(self) -> None:
        if self._refreshing:
            return
        src = self.current_source()
        if src:
            self.selection_changed.emit(src)

    def reset_status(self):
        for row in range(self.table.rowCount()):
            item = self.table.item(row, self.status_col)
            if item:
                item.setText(self.tr("等待"))

    def set_status(self, src: str, text: str):
        for row, path in enumerate(self.files):
            if path == src:
                item = self.table.item(row, self.status_col)
                if item:
                    item.setText(text)
                break

    # ------------------------------------------------------------ 交互
    def _choose(self):
        patterns = " ".join(f"*{ext}" for ext in sorted(self.exts))
        paths, _ = QFileDialog.getOpenFileNames(
            self, self.tr("选择文件"), "", f"{self.tr('文件')} ({patterns})"
        )
        if paths:
            self.add_files(paths)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                path = url.toLocalFile()
                if Path(path).suffix.lower() in self.exts:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event):
        paths = [u.toLocalFile() for u in event.mimeData().urls()]
        self.add_files(paths)


def _make_track_table(headers: list, widths: list) -> TableWidget:
    table = TableWidget()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setBorderVisible(True)
    table.setBorderRadius(8)
    table.setEditTriggers(TableWidget.NoEditTriggers)
    table.verticalHeader().setDefaultSectionSize(32)
    header = table.horizontalHeader()
    for i in range(len(headers)):
        # 第 2 列是「语言」，让它吃掉窗口变宽后的剩余空间；
        # 轨道序号只占固定的小宽度，避免像以前那样把语言列挤到看不全。
        header.setSectionResizeMode(
            i, QHeaderView.Stretch if i == 2 else QHeaderView.Fixed
        )
    header.setMinimumSectionSize(50)
    for i, width in enumerate(widths):
        table.setColumnWidth(i, width)
    # 默认按比例能放下 4 条轨道；窗口缩小时可以让出高度给按钮
    table.setMinimumHeight(112)
    table.setMaximumHeight(16777215)
    table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    return table


class TranscodeInterface(QWidget):
    """转码 / 提取音轨。"""

    def __init__(self, parent=None, video_only: bool = False):
        super().__init__(parent=parent)
        self.video_only = video_only
        self.setObjectName("muxInterface" if video_only else "transcodeInterface")
        self.setWindowTitle(self.tr("视频压制" if video_only else "转码"))
        self.setAcceptDrops(True)

        self.media_info = {}  # mode -> MediaInfo
        self.probe_thread = None
        self.worker = None
        self._notes = []
        self._probe_paths = {}
        self.extra_audio_files = []
        self.extra_subtitle_files = []
        # 音频轨序号 -> 要保留的声道下标；没有记录表示原样保留全部声道
        self.audio_channel_selection: dict = {}
        self.audio_channel_buttons: dict = {}
        self.extract_channel_selection: dict = {}
        self.extract_channel_buttons: dict = {}
        # 每个视频文件独立保存轨道勾选、声道和硬字幕设置
        self.video_states: dict = {}
        self._video_probe_queue = []
        self._video_probing = ""
        self._video_probe_thread = None
        self._current_video_src = ""
        self._loading_video_state = False

        self._init_ui()

    # ---------------------------------------------------------------- UI
    def _init_ui(self):
        # 不再整页套滚动区：默认窗口下所有按钮、选项、文件列表和音轨表
        # 全部直接可见；窗口放大只让文件/轨道表格变高，多显示几行。
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 16, 30, 16)
        layout.setSpacing(8)

        if self.video_only:
            title = SubtitleLabel(self.tr("视频压制"), self)
            desc = BodyLabel(
                self.tr(
                    "改格式、增删音轨和字幕、烧录硬字幕，不改文件名只改输出名。"
                    "双击轨道行可改音轨/字幕名称。"
                ),
                self,
            )
        else:
            title = SubtitleLabel(self.tr("转码与音轨提取"), self)
            desc = BodyLabel(
                self.tr(
                    "视频 / 音频 / 图片格式互转，选择保留的音轨和字幕，"
                    "或单独提取音轨。双击轨道行可改输出名称。"
                ),
                self,
            )
        desc.setWordWrap(False)
        self.title_label = title
        self.desc_label = desc
        layout.addWidget(title)
        layout.addWidget(desc)

        self.segmented = SegmentedWidget(self)
        self.segmented.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.stack = QStackedWidget(self)
        self.pages = {}

        self._build_video_page()
        self._build_audio_page()
        self._build_image_page()
        self._build_extract_page()
        self._build_subtitle_page()

        for key, text, page in (
            ("video", self.tr("视频转码"), self.video_page),
            ("audio", self.tr("音频转码"), self.audio_page),
            ("image", self.tr("图片转码"), self.image_page),
            ("subtitle", self.tr("字幕转换"), self.subtitle_page),
            ("extract", self.tr("提取音频"), self.extract_page),
        ):
            page.setObjectName(f"transcode_{key}")
            self.stack.addWidget(page)
            self.pages[key] = page
            self.segmented.addItem(
                routeKey=key,
                text=text,
                # SegmentedWidget 点击时会额外传一个 checked 参数，
                # 必须用 *args 吃掉它，否则默认参数会被覆盖成 False，
                # 页面就切不过去。
                onClick=lambda *args, p=page: self.stack.setCurrentWidget(p),
            )

        self.stack.currentChanged.connect(self._on_page_changed)
        self.stack.setCurrentWidget(self.video_page)
        self.segmented.setCurrentItem("video")

        layout.addWidget(self.segmented)
        layout.addWidget(self.stack, 1)

        # 输出目录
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

        # 进度与操作
        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.progress = ProgressBar(self)
        self.progress.setValue(0)
        self.status_label = BodyLabel(self.tr("就绪"), self)
        self.status_label.setMinimumWidth(260)
        self.open_btn = PushButton(self.tr("打开输出目录"), self, FIF.FOLDER)
        self.open_btn.clicked.connect(self._open_output)
        self.cancel_btn = PushButton(self.tr("取消"), self, FIF.CANCEL)
        self.cancel_btn.clicked.connect(self._cancel)
        self.cancel_btn.setVisible(False)
        self.start_btn = PushButton(self.tr("开始转码"), self, FIF.PLAY)
        self.start_btn.clicked.connect(self._start)

        action_row.addWidget(self.progress, 1)
        action_row.addWidget(self.status_label)
        action_row.addWidget(self.open_btn)
        action_row.addWidget(self.cancel_btn)
        action_row.addWidget(self.start_btn)
        layout.addLayout(action_row)

        if self.video_only:
            self.segmented.hide()
            self.stack.setCurrentWidget(self.video_page)
            self.start_btn.setText(self.tr("开始压制"))
            self.start_btn.clicked.disconnect()
            self.start_btn.clicked.connect(self._start)

    def _build_video_page(self):
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(6)

        opts = QHBoxLayout()
        opts.setSpacing(8)
        opts.addWidget(BodyLabel(self.tr("目标格式"), page))
        self.video_format = ComboBox(page)
        for ext, label in VIDEO_TARGETS.items():
            self.video_format.addItem(f"{label}（{ext}）", userData=ext)
        opts.addWidget(self.video_format)
        opts.addSpacing(12)
        opts.addWidget(BodyLabel(self.tr("编码方式"), page))
        self.video_mode = ComboBox(page)
        self.video_mode.addItem(self.tr("自动（推荐，PR 兼容）"), userData="auto")
        self.video_mode.addItem(self.tr("快速复制（音视频都尽量复制）"), userData="copy")
        self.video_mode.addItem(self.tr("重新编码（兼容性最好）"), userData="encode")
        opts.addWidget(self.video_mode)
        opts.addStretch(1)
        layout.addLayout(opts)

        self.video_files = FileListWidget(
            self.tr("添加视频"), VIDEO_EXTS, True, page, editable_names=True
        )
        self.video_files.changed.connect(self._on_video_files_changed)
        self.video_files.selection_changed.connect(
            self._on_video_selection_changed
        )
        self.video_files.setToolTip(
            self.tr(
                "轨道选择按顺序应用到每个文件；没有对应轨道时自动跳过。\n"
                "只换容器或增删音轨时视频流直接复制；自动模式会把音频转成 AAC，"
                "Premiere 导入也能显示音频。\n"
                "只有编码不兼容、烧录硬字幕或使用「压制」时才重新编码视频。"
            )
        )
        # 文件列表占 3 份高度、音轨表占 4 份，窗口变高时一起变高
        layout.addWidget(self.video_files, 3)

        # 输出文件名 + 预估大小单独一行，放在音轨面板上方，
        # 避免挤在文件表格里被截断。
        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        out_row.addWidget(BodyLabel(self.tr("输出文件名"), page))
        self.video_out_name = LineEdit(page)
        self.video_out_name.setPlaceholderText(
            self.tr("只修改新文件名；选中哪个文件就改哪个（不含扩展名）")
        )
        self.video_out_name.setClearButtonEnabled(True)
        self.video_out_name.textEdited.connect(self._apply_video_out_name)
        out_row.addWidget(self.video_out_name, 1)
        self.video_estimate_label = BodyLabel(
            self.tr("预计输出大小：加入视频后显示"), page
        )
        self.video_estimate_label.setStyleSheet(
            "color: #888888; font-size: 12px;"
        )
        self.video_estimate_label.setMinimumWidth(260)
        out_row.addWidget(self.video_estimate_label)
        layout.addLayout(out_row)

        tracks = QHBoxLayout()
        tracks.setSpacing(8)

        audio_box = QVBoxLayout()
        audio_head = QHBoxLayout()
        audio_head.addWidget(BodyLabel(self.tr("保留的音轨"), page))
        # 针对当前视频的全部音轨：一键全 C（单声道 ← 中置）/ 恢复默认
        self.all_center_btn = PushButton(self.tr("全 C"), page)
        self.all_center_btn.setMinimumWidth(
            self.all_center_btn.sizeHint().width() + 8
        )
        self.all_center_btn.setToolTip(
            self.tr("把所有音轨改为单声道，只取中置（C）声道")
        )
        self.all_center_btn.clicked.connect(self._apply_all_tracks_center)
        self.all_default_btn = PushButton(self.tr("默认"), page)
        self.all_default_btn.setMinimumWidth(
            self.all_default_btn.sizeHint().width() + 8
        )
        self.all_default_btn.setToolTip(self.tr("所有音轨恢复为全部声道原样保留"))
        self.all_default_btn.clicked.connect(self._reset_all_tracks_channels)
        a_all = ToolButton(FIF.ACCEPT, page)
        a_all.setToolTip(self.tr("全选"))
        a_all.clicked.connect(lambda: _set_all(self.video_audio_table, True))
        a_none = ToolButton(FIF.CLEAR_SELECTION, page)
        a_none.setToolTip(self.tr("全不选"))
        a_none.clicked.connect(lambda: _set_all(self.video_audio_table, False))
        audio_head.addStretch(1)
        audio_head.addWidget(self.all_center_btn)
        audio_head.addWidget(self.all_default_btn)
        audio_head.addWidget(a_all)
        audio_head.addWidget(a_none)
        audio_box.addLayout(audio_head)
        self.video_audio_table = _make_track_table(
            [
                self.tr("保留"), self.tr("音轨"), self.tr("语言 / 名称"),
                self.tr("编码"), self.tr("声道"),
            ],
            [50, 70, 160, 80, 120],
        )
        self.video_audio_table.setToolTip(
            self.tr("双击任意音轨行可修改输出文件里的音轨名称")
        )
        audio_box.addWidget(self.video_audio_table, 1)

        sub_box = QVBoxLayout()
        sub_head = QHBoxLayout()
        sub_head.addWidget(BodyLabel(self.tr("保留的字幕"), page))
        s_all = ToolButton(FIF.ACCEPT, page)
        s_all.setToolTip(self.tr("全选"))
        s_all.clicked.connect(lambda: _set_all(self.video_sub_table, True))
        s_none = ToolButton(FIF.CLEAR_SELECTION, page)
        s_none.setToolTip(self.tr("全不选"))
        s_none.clicked.connect(lambda: _set_all(self.video_sub_table, False))
        sub_head.addStretch(1)
        sub_head.addWidget(s_all)
        sub_head.addWidget(s_none)
        sub_box.addLayout(sub_head)
        self.video_sub_table = _make_track_table(
            [
                self.tr("保留"), self.tr("字幕"),
                self.tr("语言 / 名称"), self.tr("格式"),
            ],
            [50, 70, 160, 110],
        )
        self.video_sub_table.setToolTip(
            self.tr("双击任意字幕行可修改输出文件里的字幕名称")
        )
        sub_box.addWidget(self.video_sub_table, 1)

        tracks.addLayout(audio_box, 1)
        tracks.addLayout(sub_box, 1)
        layout.addLayout(tracks, 4)

        # 附加音轨 + 附加软字幕放在同一行，省出一整行给文件列表
        extra_row = QHBoxLayout()
        extra_row.setSpacing(6)
        extra_row.addWidget(BodyLabel(self.tr("附加音轨"), page))
        self.extra_audio_label = BodyLabel(self.tr("未添加"), page)
        self.extra_audio_label.setStyleSheet("color: #888888; font-size: 12px;")
        self.extra_audio_label.setMinimumWidth(70)
        extra_row.addWidget(self.extra_audio_label, 1)
        self.extra_audio_btn = PushButton(self.tr("选择…"), page, FIF.ADD)
        self.extra_audio_btn.setToolTip(self.tr("选择外部音频或视频作为附加音轨"))
        self.extra_audio_btn.clicked.connect(self._choose_extra_audio)
        extra_row.addWidget(self.extra_audio_btn)
        self.extra_audio_clear = ToolButton(FIF.CLEAR_SELECTION, page)
        self.extra_audio_clear.setToolTip(self.tr("清空附加音轨"))
        self.extra_audio_clear.clicked.connect(self._clear_extra_audio)
        self.extra_audio_clear.setEnabled(False)
        extra_row.addWidget(self.extra_audio_clear)

        extra_row.addSpacing(18)
        extra_row.addWidget(BodyLabel(self.tr("附加软字幕"), page))
        self.extra_subtitle_label = BodyLabel(self.tr("未添加"), page)
        self.extra_subtitle_label.setStyleSheet("color: #888888; font-size: 12px;")
        self.extra_subtitle_label.setMinimumWidth(70)
        extra_row.addWidget(self.extra_subtitle_label, 1)
        self.extra_subtitle_btn = PushButton(self.tr("选择…"), page, FIF.ADD)
        self.extra_subtitle_btn.setToolTip(self.tr("选择外部字幕文件"))
        self.extra_subtitle_btn.clicked.connect(self._choose_extra_subtitle)
        extra_row.addWidget(self.extra_subtitle_btn)
        self.extra_subtitle_clear = ToolButton(FIF.CLEAR_SELECTION, page)
        self.extra_subtitle_clear.setToolTip(self.tr("清空附加字幕"))
        self.extra_subtitle_clear.clicked.connect(self._clear_extra_subtitle)
        self.extra_subtitle_clear.setEnabled(False)
        extra_row.addWidget(self.extra_subtitle_clear)
        layout.addLayout(extra_row)

        self.hard_sub_check = CheckBox(
            self.tr("烧录硬字幕（视频重新编码，样式跟随字幕样式页）"), page
        )
        self.hard_sub_check.setEnabled(False)
        self.hard_sub_check.setToolTip(
            self.tr(
                "只有 1 条字幕时才能勾选：只保留 1 条内嵌字幕，"
                "或只添加 1 个外部字幕（两者二选一）。每个文件的设置互相独立。"
            )
        )
        self.hard_sub_check.toggled.connect(self._on_hard_sub_toggled)
        layout.addWidget(self.hard_sub_check)

        self.video_format.currentIndexChanged.connect(self._update_video_estimate)
        self.video_mode.currentIndexChanged.connect(self._update_video_estimate)
        self.video_audio_table.itemChanged.connect(self._on_audio_track_changed)
        self.video_sub_table.itemChanged.connect(self._on_sub_track_changed)
        self.video_audio_table.cellDoubleClicked.connect(
            self._on_audio_cell_double_clicked
        )
        self.video_sub_table.cellDoubleClicked.connect(
            self._on_sub_cell_double_clicked
        )

        self.video_page = page

    def _build_audio_page(self):
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(8)

        opts = QHBoxLayout()
        opts.setSpacing(8)
        opts.addWidget(BodyLabel(self.tr("目标格式"), page))
        self.audio_format = ComboBox(page)
        for ext, label in AUDIO_TARGETS.items():
            self.audio_format.addItem(f"{label}（{ext}）", userData=ext)
        opts.addWidget(self.audio_format)
        opts.addSpacing(12)
        opts.addWidget(BodyLabel(self.tr("码率"), page))
        self.audio_bitrate = ComboBox(page)
        self.audio_bitrate.addItems(BITRATES)
        self.audio_bitrate.setCurrentText("192k")
        opts.addWidget(self.audio_bitrate)
        opts.addSpacing(12)
        opts.addWidget(BodyLabel(self.tr("音轨"), page))
        self.audio_track = ComboBox(page)
        self.audio_track.addItem(self.tr("第 1 条音轨"), userData=0)
        opts.addWidget(self.audio_track)
        opts.addStretch(1)
        layout.addLayout(opts)

        self.audio_files = FileListWidget(
            self.tr("添加音频"), AUDIO_EXTS, True, page, editable_names=True
        )
        self.audio_files.changed.connect(self._on_audio_files_changed)
        self.audio_files.selection_changed.connect(
            lambda _src: self._sync_audio_out_name()
        )
        layout.addWidget(self.audio_files, 1)

        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        out_row.addWidget(BodyLabel(self.tr("输出文件名"), page))
        self.audio_out_name = LineEdit(page)
        self.audio_out_name.setPlaceholderText(
            self.tr("只修改新文件名；选中哪个文件就改哪个（不含扩展名）")
        )
        self.audio_out_name.setClearButtonEnabled(True)
        self.audio_out_name.textEdited.connect(self._apply_audio_out_name)
        out_row.addWidget(self.audio_out_name, 1)
        layout.addLayout(out_row)

        hint = BodyLabel(
            self.tr("多音轨文件会按所选音轨序号转换；没有该序号的文件自动使用第 1 条。"),
            page,
        )
        hint.setStyleSheet("color: #888888; font-size: 12px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.audio_page = page

    def _build_image_page(self):
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(8)

        opts = QHBoxLayout()
        opts.setSpacing(8)
        opts.addWidget(BodyLabel(self.tr("目标格式"), page))
        self.image_format = ComboBox(page)
        for ext, label in IMAGE_TARGETS.items():
            self.image_format.addItem(f"{label}（{ext}）", userData=ext)
        self.image_format.setCurrentIndex(list(IMAGE_TARGETS).index(".jpg"))
        opts.addWidget(self.image_format)
        opts.addSpacing(12)
        opts.addWidget(BodyLabel(self.tr("质量"), page))
        self.image_quality = Slider(Qt.Horizontal, page)
        self.image_quality.setRange(1, 100)
        self.image_quality.setValue(90)
        self.image_quality.setFixedWidth(220)
        self.image_quality_label = BodyLabel("90", page)
        self.image_quality.valueChanged.connect(
            lambda v: self.image_quality_label.setText(str(v))
        )
        opts.addWidget(self.image_quality)
        opts.addWidget(self.image_quality_label)
        opts.addStretch(1)
        layout.addLayout(opts)

        self.image_files = FileListWidget(
            self.tr("添加图片"), IMAGE_EXTS, True, page, editable_names=True
        )
        self.image_files.changed.connect(self._sync_image_out_name)
        self.image_files.selection_changed.connect(
            lambda _src: self._sync_image_out_name()
        )
        layout.addWidget(self.image_files, 1)

        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        out_row.addWidget(BodyLabel(self.tr("输出文件名"), page))
        self.image_out_name = LineEdit(page)
        self.image_out_name.setPlaceholderText(
            self.tr("只修改新文件名；选中哪个文件就改哪个（不含扩展名）")
        )
        self.image_out_name.setClearButtonEnabled(True)
        self.image_out_name.textEdited.connect(self._apply_image_out_name)
        out_row.addWidget(self.image_out_name, 1)
        layout.addLayout(out_row)

        hint = BodyLabel(
            self.tr("JPG / WebP 支持质量调节；PNG / WebP 保留透明通道。"),
            page,
        )
        hint.setStyleSheet("color: #888888; font-size: 12px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.image_page = page

    def _build_extract_page(self):
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(8)

        self.extract_files = FileListWidget(
            self.tr("选择视频/音频"), AV_EXTS, False, page
        )
        self.extract_files.changed.connect(lambda: self._probe("extract"))
        layout.addWidget(self.extract_files, 1)

        head = QHBoxLayout()
        head.addWidget(BodyLabel(self.tr("要提取的音轨"), page))
        all_btn = ToolButton(FIF.ACCEPT, page)
        all_btn.setToolTip(self.tr("全选（每轨一个文件）"))
        all_btn.clicked.connect(lambda: _set_all(self.extract_table, True))
        none_btn = ToolButton(FIF.CLEAR_SELECTION, page)
        none_btn.setToolTip(self.tr("全不选"))
        none_btn.clicked.connect(lambda: _set_all(self.extract_table, False))
        head.addStretch(1)
        head.addWidget(all_btn)
        head.addWidget(none_btn)
        layout.addLayout(head)

        self.extract_table = _make_track_table(
            [self.tr("提取"), self.tr("音轨"), self.tr("语言"), self.tr("编码"),
             self.tr("声道")],
            [50, 70, 180, 100, 130],
        )
        self.extract_table.setMaximumHeight(16777215)
        layout.addWidget(self.extract_table, 1)

        opts = QHBoxLayout()
        opts.setSpacing(8)
        opts.addWidget(BodyLabel(self.tr("输出格式"), page))
        self.extract_format = ComboBox(page)
        self.extract_format.addItem(self.tr("原始音轨（直接复制）"), userData="copy")
        for ext in (".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus"):
            self.extract_format.addItem(ext.upper().lstrip("."), userData=ext)
        opts.addWidget(self.extract_format)
        opts.addSpacing(12)
        opts.addWidget(BodyLabel(self.tr("码率"), page))
        self.extract_bitrate = ComboBox(page)
        self.extract_bitrate.addItems(BITRATES)
        self.extract_bitrate.setCurrentText("192k")
        opts.addWidget(self.extract_bitrate)
        opts.addStretch(1)
        layout.addLayout(opts)

        hint = BodyLabel(
            self.tr("全部勾选会把每条音轨导出成独立文件，文件名会标注音轨序号和语言。"),
            page,
        )
        hint.setStyleSheet("color: #888888; font-size: 12px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.extract_page = page

    def _build_subtitle_page(self):
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(8)

        opts = QHBoxLayout()
        opts.setSpacing(8)
        opts.addWidget(BodyLabel(self.tr("目标格式"), page))
        self.subtitle_format = ComboBox(page)
        self.subtitle_format.setMinimumWidth(190)
        for label, ext in SUBTITLE_TARGETS:
            self.subtitle_format.addItem(label, userData=ext)
        self.subtitle_format.currentIndexChanged.connect(
            self._on_subtitle_format_changed
        )
        opts.addWidget(self.subtitle_format)

        opts.addSpacing(12)
        opts.addWidget(BodyLabel(self.tr("源编码"), page))
        self.subtitle_encoding = ComboBox(page)
        self.subtitle_encoding.setMinimumWidth(150)
        for label, value in SUBTITLE_ENCODINGS:
            self.subtitle_encoding.addItem(label, userData=value)
        opts.addWidget(self.subtitle_encoding)

        opts.addSpacing(12)
        opts.addWidget(BodyLabel(self.tr("时间偏移"), page))
        self.subtitle_offset = CompactDoubleSpinBox(page)
        self.subtitle_offset.setMinimumWidth(120)
        self.subtitle_offset.setRange(-600.0, 600.0)
        self.subtitle_offset.setDecimals(1)
        self.subtitle_offset.setSingleStep(0.1)
        self.subtitle_offset.setSuffix(self.tr(" 秒"))
        self.subtitle_offset.setValue(0.0)
        opts.addWidget(self.subtitle_offset)
        opts.addStretch(1)
        layout.addLayout(opts)

        self.subtitle_clean = CheckBox(
            self.tr("清理样式标签（SRT / LRC 建议勾选）"), page
        )
        self.subtitle_clean.setChecked(True)
        self.subtitle_clean.setToolTip(
            self.tr("去掉 ASS 的 {\\...} 标签和 <i>/<b>/<font> 等 HTML 标签")
        )
        layout.addWidget(self.subtitle_clean)

        self.subtitle_files = FileListWidget(
            self.tr("添加字幕文件"), SUBTITLE_EXTS, True, page,
            editable_names=True,
        )
        layout.addWidget(self.subtitle_files, 1)

        hint = BodyLabel(
            self.tr(
                "支持 SRT / WebVTT / LRC / ASS 互转；自动识别 GBK、Big5、"
                "UTF-16 等编码。时间偏移可正可负，负偏移过大时开头会被截到 0 秒。"
            ),
            page,
        )
        hint.setStyleSheet("color: #888888; font-size: 12px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.subtitle_page = page

    def _on_subtitle_format_changed(self, *args):
        ext = self.subtitle_format.currentData()
        # 输出 VTT / ASS 时默认保留样式；SRT / LRC 默认清理
        self.subtitle_clean.setChecked(ext in (".srt", ".lrc"))

    # ------------------------------------------------------------ 页面切换
    def _on_page_changed(self, index):
        page = self.stack.widget(index)
        if page:
            self.segmented.setCurrentItem(page.objectName().replace("transcode_", ""))

    def _current_mode(self) -> str:
        if self.video_only:
            return "video"
        page = self.stack.currentWidget()
        return page.objectName().replace("transcode_", "") if page else "video"

    # ------------------------------------------------------------ 体积预估
    def _update_video_estimate(self, *args):
        info = self._current_video_info()
        if info is None:
            self.video_estimate_label.setText(
                self.tr("预计输出大小：加入视频后显示")
            )
            return
        rows = [r for r in _checked_rows(self.video_audio_table)
                if r < len(info.audio_streams)]
        audio_ordinals = (
            None if len(rows) == len(info.audio_streams) else rows
        )
        size = estimate_video_size(
            info,
            audio_ordinals=audio_ordinals,
            mode=self.video_mode.currentData(),
            audio_bitrate=192000,
            keep_all_audio=True,
            hard_subtitle=self.hard_sub_check.isChecked(),
        )
        self.video_estimate_label.setText(
            self.tr("预计输出大小：约 {0}（粗估，实际取决于编码和素材）").format(
                _format_size(size)
            )
        )

    # ------------------------------------------------------------ 输出名
    def _on_video_files_changed(self):
        files = list(self.video_files.files)
        if self._current_video_src and self._current_video_src in files:
            self._save_video_state(self._current_video_src)
        keep = set(files)
        for path in list(self.video_states):
            if path not in keep:
                self.video_states.pop(path, None)
        current = self.video_files.current_source()
        if not current and files:
            current = files[0]
        self._current_video_src = current
        self._sync_video_out_name()
        self._queue_video_probes(files)
        if current:
            self._load_video_state(current)
        else:
            self._load_video_state("")

    def _on_video_selection_changed(self, src):
        if self._current_video_src and self._current_video_src != src:
            self._save_video_state(self._current_video_src)
        self._current_video_src = src
        self._sync_video_out_name()
        self._load_video_state(src)

    # ------------------------------------------------------------ 每文件状态
    def _queue_video_probes(self, files):
        for path in files:
            self.video_states.setdefault(path, _VideoFileState())
            if (
                self.video_states[path].info is None
                and path not in self._video_probe_queue
                and path != self._video_probing
            ):
                self._video_probe_queue.append(path)
        self._start_next_video_probe()

    def _start_next_video_probe(self):
        if self._video_probing:
            return
        while self._video_probe_queue:
            path = self._video_probe_queue.pop(0)
            if path not in self.video_files.files:
                continue
            state = self.video_states.setdefault(path, _VideoFileState())
            if state.info is not None:
                continue
            self._video_probing = path
            thread = _ProbeThread(path)
            self._video_probe_thread = thread
            thread.done.connect(
                lambda info, err, p=path: self._on_video_probed(p, info, err)
            )
            thread.start()
            return

    def _on_video_probed(self, path, info, error):
        self._video_probing = ""
        if path in self.video_files.files:
            state = self.video_states.setdefault(path, _VideoFileState())
            if error or info is None:
                state.info = None
            else:
                state.info = info
                state.audio_checked = list(range(len(info.audio_streams)))
                state.sub_checked = list(range(len(info.subtitle_streams)))
                state.audio_channels = {}
                if path == self.video_files.current_source():
                    self._load_video_state(path)
        self._start_next_video_probe()

    def _save_video_state(self, src: str = ""):
        if self._loading_video_state:
            return
        src = src or self.video_files.current_source()
        state = self.video_states.get(src)
        if state is None or state.info is None:
            return
        info = state.info
        state.audio_checked = [
            row for row in _checked_rows(self.video_audio_table)
            if row < len(info.audio_streams)
        ]
        state.sub_checked = [
            row for row in _checked_rows(self.video_sub_table)
            if row < len(info.subtitle_streams)
        ]
        state.audio_channels = self.audio_channel_selection
        state.hard_sub = bool(
            self.hard_sub_check.isChecked() and self.hard_sub_check.isEnabled()
        )

    def _current_video_info(self):
        if not hasattr(self, "video_files"):
            return None
        src = self.video_files.current_source()
        state = self.video_states.get(src)
        return state.info if state is not None else None

    def _load_video_state(self, src: str):
        state = self.video_states.get(src)
        info = state.info if state is not None else None
        self._loading_video_state = True
        try:
            self.audio_channel_selection = (
                state.audio_channels if state is not None else {}
            )
            if info is None:
                self.video_audio_table.blockSignals(True)
                self.video_sub_table.blockSignals(True)
                try:
                    self.video_audio_table.setRowCount(0)
                    self.video_sub_table.setRowCount(0)
                finally:
                    self.video_audio_table.blockSignals(False)
                    self.video_sub_table.blockSignals(False)
                self.media_info.pop("video", None)
                self._refresh_track_wide_buttons()
                self.hard_sub_check.setEnabled(False)
                self.hard_sub_check.blockSignals(True)
                self.hard_sub_check.setChecked(False)
                self.hard_sub_check.blockSignals(False)
                if self._current_mode() == "video":
                    self.status_label.setText(
                        self.tr("正在读取轨道信息…")
                        if self.video_files.files
                        else self.tr("就绪")
                    )
                self._update_video_estimate()
                return
            self.media_info["video"] = info
            self._fill_audio_table(
                self.video_audio_table, info, state.audio_checked,
                state.audio_names,
            )
            self._fill_sub_table(
                self.video_sub_table, info, state.sub_checked,
                state.sub_names,
            )
            self._update_hard_sub_check(state)
            self._update_video_estimate()
            if self._current_mode() == "video":
                self.status_label.setText(self.tr("就绪"))
        finally:
            self._loading_video_state = False

    def _selected_sub_rows(self):
        info = self._current_video_info()
        if info is None:
            return []
        return [
            row for row in _checked_rows(self.video_sub_table)
            if row < len(info.subtitle_streams)
        ]

    def _hard_sub_total(self) -> int:
        return len(self.extra_subtitle_files) + len(self._selected_sub_rows())

    def _normalize_all_hard_sub_states(self):
        """外部字幕变化后，把所有文件里不再合法的硬字幕状态关掉。"""
        for state in self.video_states.values():
            if not state.hard_sub:
                continue
            if state.info is None:
                state.hard_sub = False
                continue
            checked = state.sub_checked
            if checked is None:
                checked = list(range(len(state.info.subtitle_streams)))
            checked = [
                r for r in checked
                if 0 <= r < len(state.info.subtitle_streams)
            ]
            if len(self.extra_subtitle_files) + len(checked) != 1:
                state.hard_sub = False

    def _update_hard_sub_check(self, state=None):
        src = self.video_files.current_source()
        if state is None:
            state = self.video_states.get(src)
        enabled = (
            self._current_video_info() is not None
            and self._hard_sub_total() == 1
        )
        self.hard_sub_check.setEnabled(enabled)
        desired = bool(enabled and state is not None and state.hard_sub)
        if self.hard_sub_check.isChecked() != desired:
            self.hard_sub_check.blockSignals(True)
            self.hard_sub_check.setChecked(desired)
            self.hard_sub_check.blockSignals(False)
        if not enabled and state is not None:
            state.hard_sub = False
        self.hard_sub_check.setToolTip(
            ""
            if enabled
            else self.tr("只有 1 条字幕时才能烧录硬字幕")
        )

    def _on_audio_track_changed(self, item):
        if self._loading_video_state:
            return
        self._save_video_state()
        self._update_video_estimate()

    def _on_sub_track_changed(self, item):
        if self._loading_video_state:
            return
        self._save_video_state()
        self._update_hard_sub_check()
        self._update_video_estimate()

    def _on_audio_cell_double_clicked(self, row: int, column: int):
        # 第 0 列是勾选、第 4 列是声道按钮，不抢它们的手势
        if column in (0, 4):
            return
        self._rename_audio_track(row)

    def _on_sub_cell_double_clicked(self, row: int, column: int):
        if column == 0:
            return
        self._rename_sub_track(row)

    @staticmethod
    def _set_track_name_item(item, custom: str, original: str):
        if item is None:
            return
        item.setText(custom or original)
        item.setToolTip(
            f"{custom}\n原名：{original}" if custom else original
        )

    def _rename_audio_track(self, row: int):
        info = self._current_video_info()
        src = self.video_files.current_source()
        state = self.video_states.get(src)
        if info is None or state is None:
            return
        if not (0 <= row < len(info.audio_streams)):
            return
        stream = info.audio_streams[row]
        dialog = _TrackNameDialog(
            self.tr("修改音轨名称") + f" · {self.tr('音轨')} {row + 1}",
            state.audio_names.get(stream.ordinal, ""),
            self,
        )
        if not dialog.exec():
            return
        custom = dialog.name()
        if custom:
            state.audio_names[stream.ordinal] = custom
        else:
            state.audio_names.pop(stream.ordinal, None)
        self._set_track_name_item(
            self.video_audio_table.item(row, 2),
            custom,
            stream.language_display,
        )
        self.video_audio_table.selectRow(row)
        self._save_video_state()

    def _rename_sub_track(self, row: int):
        info = self._current_video_info()
        src = self.video_files.current_source()
        state = self.video_states.get(src)
        if info is None or state is None:
            return
        if not (0 <= row < len(info.subtitle_streams)):
            return
        stream = info.subtitle_streams[row]
        dialog = _TrackNameDialog(
            self.tr("修改字幕名称") + f" · {self.tr('字幕')} {row + 1}",
            state.sub_names.get(stream.ordinal, ""),
            self,
        )
        if not dialog.exec():
            return
        custom = dialog.name()
        if custom:
            state.sub_names[stream.ordinal] = custom
        else:
            state.sub_names.pop(stream.ordinal, None)
        self._set_track_name_item(
            self.video_sub_table.item(row, 2),
            custom,
            stream.language_display,
        )
        self.video_sub_table.selectRow(row)
        self._save_video_state()

    def _on_hard_sub_toggled(self, checked):
        if not self._loading_video_state:
            src = self.video_files.current_source()
            state = self.video_states.get(src)
            if state is not None:
                state.hard_sub = bool(checked and self.hard_sub_check.isEnabled())
        self._update_video_estimate()

    def _sync_video_out_name(self):
        if not hasattr(self, "video_out_name"):
            return
        src = self.video_files.current_source()
        text = self.video_files.output_stem(src) if src else ""
        self._syncing_out_name = True
        try:
            self.video_out_name.setText(text)
        finally:
            self._syncing_out_name = False

    def _apply_video_out_name(self, text: str):
        """下方输入框改的是选中文件的新文件名，不碰源文件。"""
        if getattr(self, "_syncing_out_name", False):
            return
        src = self.video_files.current_source()
        if not src:
            return
        self.video_files.set_output_stem(src, text)
        clean = self.video_files.out_names.get(src, "")
        if clean != text:
            self._syncing_out_name = True
            try:
                self.video_out_name.setText(clean)
            finally:
                self._syncing_out_name = False
        self._update_video_estimate()

    def _on_audio_files_changed(self):
        self._sync_audio_out_name()
        self._probe("audio")

    def _sync_audio_out_name(self):
        if not hasattr(self, "audio_out_name"):
            return
        src = self.audio_files.current_source()
        text = self.audio_files.output_stem(src) if src else ""
        self._syncing_out_name = True
        try:
            self.audio_out_name.setText(text)
        finally:
            self._syncing_out_name = False

    def _apply_audio_out_name(self, text: str):
        if getattr(self, "_syncing_out_name", False):
            return
        src = self.audio_files.current_source()
        if not src:
            return
        self.audio_files.set_output_stem(src, text)
        clean = self.audio_files.out_names.get(src, "")
        if clean != text:
            self._syncing_out_name = True
            try:
                self.audio_out_name.setText(clean)
            finally:
                self._syncing_out_name = False

    def _sync_image_out_name(self):
        if not hasattr(self, "image_out_name"):
            return
        src = self.image_files.current_source()
        text = self.image_files.output_stem(src) if src else ""
        self._syncing_out_name = True
        try:
            self.image_out_name.setText(text)
        finally:
            self._syncing_out_name = False

    def _apply_image_out_name(self, text: str):
        if getattr(self, "_syncing_out_name", False):
            return
        src = self.image_files.current_source()
        if not src:
            return
        self.image_files.set_output_stem(src, text)
        clean = self.image_files.out_names.get(src, "")
        if clean != text:
            self._syncing_out_name = True
            try:
                self.image_out_name.setText(clean)
            finally:
                self._syncing_out_name = False

    # ------------------------------------------------------------ 探测轨道
    def _probe(self, mode: str):
        files = {
            "audio": self.audio_files.files,
            "extract": self.extract_files.files,
        }.get(mode, [])
        if not files:
            if mode == "extract":
                self.extract_table.setRowCount(0)
            return

        path = files[0]
        if mode == "extract" and self._probe_paths.get(mode) != path:
            # 换文件后旧的声道映射不再适用
            self.extract_channel_selection = {}
            self.extract_channel_buttons = {}
        self._probe_paths[mode] = path
        self.probe_thread = _ProbeThread(path)
        self.probe_thread.done.connect(
            lambda info, err, m=mode, p=path: self._on_probed(m, info, err, p)
        )
        self.probe_thread.start()
        if mode == self._current_mode():
            self.status_label.setText(self.tr("正在读取轨道信息…"))

    def _on_probed(self, mode: str, info, error: str, path: str):
        # 用户可能在探测期间换了文件，旧结果直接丢弃
        if self._probe_paths.get(mode) != path:
            return
        if mode == self._current_mode():
            self.status_label.setText(self.tr("就绪"))

        if error or info is None:
            if mode == self._current_mode():
                InfoBar.warning(
                    self.tr("读取失败"), error or self.tr("未知错误"),
                    duration=INFOBAR_DURATION_WARNING,
                    position=InfoBarPosition.BOTTOM, parent=self,
                )
            return

        self.media_info[mode] = info

        if mode == "extract":
            self._fill_extract_table(info)
        elif mode == "audio":
            self.audio_track.clear()
            if info.audio_streams:
                for stream in info.audio_streams:
                    self.audio_track.addItem(
                        stream.display_name(), userData=stream.ordinal
                    )
            else:
                self.audio_track.addItem(self.tr("第 1 条音轨"), userData=0)

    def _fill_audio_table(
        self, table: TableWidget, info: MediaInfo, checked=None, names=None
    ):
        streams = info.audio_streams
        selected = (
            set(range(len(streams))) if checked is None else set(checked)
        )
        names = names or {}
        self.audio_channel_buttons = {}
        table.blockSignals(True)
        try:
            table.setRowCount(len(streams))
            for row, stream in enumerate(streams):
                table.setItem(row, 0, _checkable_item(row in selected))
                table.setItem(row, 1, QTableWidgetItem(f"{row + 1}"))
                custom = (names.get(stream.ordinal) or "").strip()
                lang_item = QTableWidgetItem(
                    custom or stream.language_display
                )
                lang_item.setToolTip(
                    f"{custom}\n原名：{stream.language_display}"
                    if custom else stream.language_display
                )
                table.setItem(row, 2, lang_item)
                table.setItem(row, 3, QTableWidgetItem(stream.codec or "-"))
                button = PushButton(
                    self._channel_summary(stream.ordinal, stream.channels), table
                )
                button.setFixedWidth(122)
                button.setToolTip(
                    self.tr("选择这条音轨要保留哪些声道（可单选或多选）")
                )
                def _open_channels(
                    checked=False, o=stream.ordinal, n=stream.channels
                ):
                    self._choose_audio_channels(o, n)

                button.clicked.connect(_open_channels)
                table.setCellWidget(row, 4, button)
                self.audio_channel_buttons[stream.ordinal] = button

            if not streams:
                # 空表头就够了，不要塞一行假的「没有音频轨」，
                # 那一行会被当成一条音轨，容易被误选。
                table.setRowCount(0)
        finally:
            table.blockSignals(False)
        self._refresh_track_wide_buttons()

    @staticmethod
    def _plan_is_default(plan: dict, total: int) -> bool:
        if not plan:
            return True
        if plan.get("format") != "keep":
            return False
        rows = plan.get("rows") or []
        return rows == [[i] for i in range(total)]

    @staticmethod
    def _plan_is_all_center(plan: dict, total: int) -> bool:
        if not plan or total <= 2:
            return False
        if (plan.get("format") or "keep") != "keep":
            return False
        rows = plan.get("rows") or []
        return len(rows) == total and all(row == [2] for row in rows)

    def _channel_summary_for(
        self, selection: dict, ordinal: int, total: int
    ) -> str:
        plan = selection.get(ordinal)
        if not plan or self._plan_is_default(plan, total):
            return self.tr("全部（{0} 声道）").format(total) if total else self.tr("全部")
        if self._plan_is_all_center(plan, total):
            return self.tr("全 C 声道")
        fmt = plan.get("format") or "keep"
        rows = plan.get("rows") or []
        if fmt == "mono":
            sources = rows[0] if rows else []
            if len(sources) == 1:
                return self.tr("单声道 ← {0}").format(
                    short_audio_channel_name(sources[0], total)
                )
            return self.tr("单声道（混合）")
        label = {"keep": self.tr("原样"), "stereo": self.tr("立体声"),
                 "5.1": "5.1"}.get(fmt, fmt)
        return self.tr("{0}（自定义）").format(label)

    def _channel_summary(self, ordinal: int, total: int) -> str:
        return self._channel_summary_for(
            self.audio_channel_selection, ordinal, total
        )

    def _plan_tooltip(self, plan: dict, total: int) -> str:
        if self._plan_is_all_center(plan, total):
            return self.tr("当前映射：全部输出声道 ← 中置（C）")
        fmt = plan.get("format") or "keep"
        rows = plan.get("rows") or []
        labels = {
            "mono": ["M"], "stereo": ["L", "R"],
            "5.1": ["L", "R", "C", "LFE", "Ls", "Rs"],
        }.get(fmt)
        if labels is None:
            labels = [
                short_audio_channel_name(i, total) for i in range(len(rows))
            ]
        parts = []
        for label, sources in zip(labels, rows):
            if not sources:
                parts.append(f"{label}←静音")
            else:
                names = "+".join(
                    short_audio_channel_name(index, total) for index in sources
                )
                parts.append(f"{label}←{names}")
        return self.tr("当前映射：{0}").format("，".join(parts))

    def _refresh_channel_button(self, ordinal: int, total: int):
        button = self.audio_channel_buttons.get(ordinal)
        plan = self.audio_channel_selection.get(ordinal)
        is_default = self._plan_is_default(plan, total)
        if button is not None:
            button.setText(self._channel_summary(ordinal, total))
            if plan and not is_default:
                button.setToolTip(self._plan_tooltip(plan, total))
            else:
                button.setToolTip(
                    self.tr("选择这条音轨要保留哪些声道（可单选或多选）")
                )
        self._refresh_track_wide_buttons()

    def _refresh_track_wide_buttons(self):
        """更新标题栏「全 C / 默认」按钮的可用状态。"""
        center_btn = getattr(self, "all_center_btn", None)
        default_btn = getattr(self, "all_default_btn", None)
        if center_btn is None or default_btn is None:
            return
        info = self._current_video_info()
        streams = info.audio_streams if info is not None else []
        center_btn.setEnabled(any(s.channels > 2 for s in streams))
        default_btn.setEnabled(
            any(
                not self._plan_is_default(
                    self.audio_channel_selection.get(s.ordinal), s.channels
                )
                for s in streams
            )
        )

    def _apply_all_tracks_center(self):
        """把当前视频的所有音轨改为单声道，只取中置（C）声道。"""
        info = self._current_video_info()
        if info is None:
            return
        changed = False
        for stream in info.audio_streams:
            if stream.channels <= 2:
                # 立体声/单声道没有中置声道，保持不变
                continue
            self.audio_channel_selection[stream.ordinal] = {
                "format": "mono",
                "rows": [[2]],
            }
            changed = True
        if changed:
            for stream in info.audio_streams:
                self._refresh_channel_button(stream.ordinal, stream.channels)
            self._update_video_estimate()

    def _reset_all_tracks_channels(self):
        """一键把所有音轨恢复为全部声道原样保留。"""
        info = self._current_video_info()
        if info is None:
            return
        for stream in info.audio_streams:
            self.audio_channel_selection.pop(stream.ordinal, None)
        for stream in info.audio_streams:
            self._refresh_channel_button(stream.ordinal, stream.channels)
        self._update_video_estimate()

    def _choose_audio_channels(self, ordinal: int, total: int):
        plan = self.audio_channel_selection.get(ordinal)
        dialog = AudioChannelDialog(total, plan, ordinal, self)
        if not dialog.exec():
            return
        plan = dialog.channel_plan()
        if self._plan_is_default(plan, total):
            self.audio_channel_selection.pop(ordinal, None)
        else:
            self.audio_channel_selection[ordinal] = plan
        self._refresh_channel_button(ordinal, total)
        self._update_video_estimate()

    def _fill_sub_table(
        self, table: TableWidget, info: MediaInfo, checked=None, names=None
    ):
        streams = info.subtitle_streams
        selected = (
            set(range(len(streams))) if checked is None else set(checked)
        )
        names = names or {}
        table.blockSignals(True)
        try:
            table.setRowCount(len(streams))
            for row, stream in enumerate(streams):
                table.setItem(row, 0, _checkable_item(row in selected))
                table.setItem(row, 1, QTableWidgetItem(f"{row + 1}"))
                custom = (names.get(stream.ordinal) or "").strip()
                lang_item = QTableWidgetItem(
                    custom or stream.language_display
                )
                lang_item.setToolTip(
                    f"{custom}\n原名：{stream.language_display}"
                    if custom else stream.language_display
                )
                table.setItem(row, 2, lang_item)
                label = stream.codec or "-"
                if stream.is_image_based:
                    label += self.tr("（图形）")
                table.setItem(row, 3, QTableWidgetItem(label))
            if not streams:
                # 不要生成占位行，否则界面上会多出一条无意义的「字幕」。
                table.setRowCount(0)
        finally:
            table.blockSignals(False)

    def _fill_extract_table(self, info: MediaInfo):
        streams = info.audio_streams
        self.extract_channel_buttons = {}
        self.extract_table.blockSignals(True)
        try:
            self.extract_table.setRowCount(len(streams))
            for row, stream in enumerate(streams):
                self.extract_table.setItem(row, 0, _checkable_item(True))
                self.extract_table.setItem(row, 1, QTableWidgetItem(f"{row + 1}"))
                lang_item = QTableWidgetItem(stream.language_display)
                lang_item.setToolTip(stream.language_display)
                self.extract_table.setItem(row, 2, lang_item)
                self.extract_table.setItem(row, 3, QTableWidgetItem(stream.codec or "-"))
                button = PushButton(
                    self._channel_summary_for(
                        self.extract_channel_selection,
                        stream.ordinal,
                        stream.channels,
                    ),
                    self.extract_table,
                )
                button.setFixedWidth(120)
                button.setToolTip(
                    self.tr("选择这条音轨要保留哪些声道（可单选或多选）")
                )

                def _open_extract_channels(
                    checked=False, o=stream.ordinal, n=stream.channels
                ):
                    self._choose_extract_channels(o, n)

                button.clicked.connect(_open_extract_channels)
                self.extract_table.setCellWidget(row, 4, button)
                self.extract_channel_buttons[stream.ordinal] = button
            if not streams:
                self.extract_table.setRowCount(0)
        finally:
            self.extract_table.blockSignals(False)

    def _refresh_extract_channel_button(self, ordinal: int, total: int):
        button = self.extract_channel_buttons.get(ordinal)
        plan = self.extract_channel_selection.get(ordinal)
        if button is None:
            return
        button.setText(
            self._channel_summary_for(
                self.extract_channel_selection, ordinal, total
            )
        )
        if plan and not self._plan_is_default(plan, total):
            button.setToolTip(self._plan_tooltip(plan, total))
        else:
            button.setToolTip(
                self.tr("选择这条音轨要保留哪些声道（可单选或多选）")
            )

    def _choose_extract_channels(self, ordinal: int, total: int):
        plan = self.extract_channel_selection.get(ordinal)
        dialog = AudioChannelDialog(total, plan, ordinal, self)
        if not dialog.exec():
            return
        plan = dialog.channel_plan()
        if self._plan_is_default(plan, total):
            self.extract_channel_selection.pop(ordinal, None)
        else:
            self.extract_channel_selection[ordinal] = plan
        self._refresh_extract_channel_button(ordinal, total)

    # ------------------------------------------------------------ 任务
    def _build_jobs(self) -> list:
        mode = self._current_mode()
        out_dir = self.out_edit.text().strip()

        if mode == "video":
            files = list(self.video_files.files)
            if not files:
                self._warn(self.tr("请先添加视频文件"))
                return []
            # 先保存当前正在编辑的文件，再按每个文件自己的设置生成任务
            self._save_video_state()
            self._normalize_all_hard_sub_states()
            ext = self.video_format.currentData()
            encode_mode = self.video_mode.currentData()
            use_style = cfg.use_subtitle_style.value
            style_fields = {
                "ass_style": (
                    TaskFactory.get_ass_style(cfg.subtitle_style_name.value)
                    if use_style else ""
                ),
                "rounded_style": (
                    TaskFactory.get_rounded_style() if use_style else None
                ),
                # 没启用预设样式时不要沿用上次的圆角模式，否则会退回默认灰底
                "render_mode": (
                    cfg.subtitle_render_mode.value.name if use_style else "ASS_STYLE"
                ),
                "layout": cfg.subtitle_layout.value.value,
            }

            jobs = []
            for f in files:
                state = self.video_states.get(f)
                if state is None or state.info is None:
                    self._warn(self.tr("正在读取轨道信息，请稍候再试"))
                    return []
                info = state.info
                audio = [
                    r for r in (
                        state.audio_checked
                        if state.audio_checked is not None
                        else range(len(info.audio_streams))
                    )
                    if 0 <= r < len(info.audio_streams)
                ]
                subs = [
                    r for r in (
                        state.sub_checked
                        if state.sub_checked is not None
                        else range(len(info.subtitle_streams))
                    )
                    if 0 <= r < len(info.subtitle_streams)
                ]
                audio_arg = (
                    None if len(audio) == len(info.audio_streams) else audio
                )
                subs_arg = (
                    None
                    if info.subtitle_streams
                    and len(subs) == len(info.subtitle_streams)
                    else subs
                )

                hard_sub = bool(state.hard_sub)
                hard_file = None
                hard_ordinal = None
                if hard_sub:
                    extra_count = len(self.extra_subtitle_files)
                    total_count = extra_count + len(subs)
                    if total_count != 1:
                        self._warn(
                            self.tr(
                                "烧录硬字幕只能有 1 条字幕："
                                "请只保留 1 条内嵌字幕，或只添加 1 个外部字幕，"
                                "两者不要同时选择"
                            )
                        )
                        return []
                    if extra_count == 1:
                        hard_file = self.extra_subtitle_files[0]
                    else:
                        hard_ordinal = subs[0]

                channels = {
                    ordinal: (
                        dict(plan) if isinstance(plan, dict) else list(plan)
                    )
                    for ordinal, plan in state.audio_channels.items()
                    if plan
                }
                jobs.append({
                    "kind": "video", "src": f, "ext": ext,
                    "audio": audio_arg, "subs": subs_arg, "mode": encode_mode,
                    "info": info,
                    "extra_audio": list(self.extra_audio_files),
                    "extra_subtitles": list(self.extra_subtitle_files),
                    "audio_channels": channels,
                    "audio_names": dict(state.audio_names),
                    "sub_names": dict(state.sub_names),
                    "out_stem": self.video_files.output_stem(f),
                    "hard_sub": hard_sub,
                    "hard_sub_file": hard_file,
                    "hard_sub_ordinal": hard_ordinal,
                    **style_fields,
                })
            return jobs

        if mode == "audio":
            files = list(self.audio_files.files)
            if not files:
                self._warn(self.tr("请先添加音频文件"))
                return []
            info = self.media_info.get("audio")
            if info is None:
                self._warn(self.tr("正在读取轨道信息，请稍候再试"))
                return []
            return [{
                "kind": "audio", "src": f, "ext": self.audio_format.currentData(),
                "ordinal": int(self.audio_track.currentData() or 0),
                "bitrate": self.audio_bitrate.currentText(),
                "info": info if idx == 0 else None,
                "out_stem": self.audio_files.output_stem(f),
            } for idx, f in enumerate(files)]

        if mode == "image":
            files = list(self.image_files.files)
            if not files:
                self._warn(self.tr("请先添加图片"))
                return []
            return [{
                "kind": "image", "src": f, "ext": self.image_format.currentData(),
                "quality": self.image_quality.value(),
                "out_stem": self.image_files.output_stem(f),
            } for f in files]

        if mode == "subtitle":
            files = list(self.subtitle_files.files)
            if not files:
                self._warn(self.tr("请先添加字幕文件"))
                return []
            return [{
                "kind": "subtitle", "src": f,
                "ext": self.subtitle_format.currentData(),
                "encoding": self.subtitle_encoding.currentData(),
                "offset_ms": int(round(self.subtitle_offset.value() * 1000)),
                "clean_styles": self.subtitle_clean.isChecked(),
                "out_stem": self.subtitle_files.output_stem(f),
            } for f in files]

        # extract
        files = list(self.extract_files.files)
        if not files:
            self._warn(self.tr("请先选择视频或音频文件"))
            return []
        info = self.media_info.get("extract")
        if info is None:
            self._warn(self.tr("正在读取轨道信息，请稍候再试"))
            return []
        rows = [r for r in _checked_rows(self.extract_table)
                if r < len(info.audio_streams)]
        if not rows:
            self._warn(self.tr("请至少勾选一条音轨"))
            return []
        extract_channels = {
            ordinal: (dict(plan) if isinstance(plan, dict) else list(plan))
            for ordinal, plan in self.extract_channel_selection.items()
            if plan
        }
        return [{
            "kind": "extract", "src": files[0], "ordinals": rows,
            "ext": self.extract_format.currentData(),
            "bitrate": self.extract_bitrate.currentText(), "info": info,
            "audio_channels": extract_channels,
        }]

    def _start(self):
        if self.worker is not None and self.worker.isRunning():
            return
        jobs = self._build_jobs()
        if not jobs:
            return

        self.start_btn.setEnabled(False)
        self.cancel_btn.setVisible(True)
        self.progress.setValue(0)
        self.status_label.setText(self.tr("开始处理…"))
        self._notes = []
        for widget in (self.video_files, self.audio_files,
                       self.image_files, self.subtitle_files,
                       self.extract_files):
            widget.reset_status()
            widget.setEnabled(False)

        self.worker = _RunThread(jobs, self.out_edit.text().strip())
        self.worker.progress.connect(self._on_progress)
        self.worker.file_done.connect(self._on_file_done)
        self.worker.done.connect(self._on_done)
        self.worker.start()

    def _cancel(self):
        if self.worker is not None:
            self.worker.cancel()
            self.status_label.setText(self.tr("正在取消…"))

    def _on_progress(self, pct: int, message: str):
        if pct >= 0:
            self.progress.setValue(max(0, min(100, pct)))
        if message:
            self.status_label.setText(message)

    def _on_file_done(self, src: str, ok: bool, message: str):
        for widget in (self.video_files, self.audio_files,
                       self.image_files, self.subtitle_files,
                       self.extract_files):
            widget.set_status(src, self.tr("完成") if ok else self.tr("失败"))
        if ok and message:
            self._notes.append(message)
            self.status_label.setText(message)

    def _on_done(self, saved: list, errors: list):
        cancelled = self.worker is not None and self.worker.token.cancelled
        self.start_btn.setEnabled(True)
        self.cancel_btn.setVisible(False)
        for widget in (self.video_files, self.audio_files,
                       self.image_files, self.subtitle_files,
                       self.extract_files):
            widget.setEnabled(True)

        if saved:
            self.progress.setValue(100)
            first_name = Path(saved[0]).name
            self.status_label.setText(
                self.tr("完成，共 {0} 个文件：{1}").format(
                    len(saved), first_name
                )
            )
            display_paths = "\n".join(str(p) for p in saved[:3])
            if len(saved) > 3:
                display_paths += self.tr("\n…共 {0} 个文件").format(len(saved))
            InfoBar.success(
                self.tr("处理完成"),
                self.tr("已生成：") + "\n" + display_paths,
                duration=8000,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )
        elif cancelled:
            self.status_label.setText(self.tr("已取消"))
        else:
            self.status_label.setText(self.tr("没有生成文件"))

        if self._notes:
            InfoBar.info(
                self.tr("提示"),
                "\n".join(dict.fromkeys(self._notes))[:500],
                duration=6000,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )

        if errors:
            InfoBar.warning(
                self.tr("部分文件失败"),
                "\n".join(errors[:5]),
                duration=8000,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )
        self.worker = None

    # ------------------------------------------------------------ 其他
    def _choose_extra_audio(self):
        patterns = " ".join(f"*{ext}" for ext in sorted(AV_EXTS))
        paths, _ = QFileDialog.getOpenFileNames(
            self, self.tr("选择附加音轨（音频或视频文件）"), "",
            f"{self.tr('音频/视频')} ({patterns})",
        )
        for path in paths:
            if (
                os.path.isfile(path)
                and Path(path).suffix.lower() in AV_EXTS
                and path not in self.extra_audio_files
            ):
                self.extra_audio_files.append(path)
        self._refresh_extra_audio()

    def _clear_extra_audio(self):
        self.extra_audio_files = []
        self._refresh_extra_audio()

    def _refresh_extra_audio(self):
        if not self.extra_audio_files:
            self.extra_audio_label.setText(self.tr("未添加"))
            self.extra_audio_clear.setEnabled(False)
            return
        names = [Path(p).name for p in self.extra_audio_files]
        display = "、".join(names[:3])
        if len(names) > 3:
            display += f" 等 {len(names)} 个"
        self.extra_audio_label.setText(display)
        self.extra_audio_label.setToolTip(
            "会应用到列表里的每个视频：\n" + "\n".join(self.extra_audio_files)
        )
        self.extra_audio_clear.setEnabled(True)
        if hasattr(self, "video_estimate_label"):
            self._update_video_estimate()

    def _choose_extra_subtitle(self):
        patterns = " ".join(f"*{ext}" for ext in sorted(SUBTITLE_EXTS))
        paths, _ = QFileDialog.getOpenFileNames(
            self, self.tr("选择字幕文件"), "",
            f"{self.tr('字幕')} ({patterns})",
        )
        for path in paths:
            if (
                os.path.isfile(path)
                and Path(path).suffix.lower() in SUBTITLE_EXTS
                and path not in self.extra_subtitle_files
            ):
                self.extra_subtitle_files.append(path)
        self._refresh_extra_subtitle()

    def _clear_extra_subtitle(self):
        self.extra_subtitle_files = []
        self._refresh_extra_subtitle()

    def _refresh_extra_subtitle(self):
        if not self.extra_subtitle_files:
            self.extra_subtitle_label.setText(self.tr("未添加"))
            self.extra_subtitle_clear.setEnabled(False)
        else:
            names = [Path(p).name for p in self.extra_subtitle_files]
            display = "、".join(names[:3])
            if len(names) > 3:
                display += f" 等 {len(names)} 个"
            self.extra_subtitle_label.setText(display)
            self.extra_subtitle_label.setToolTip(
                "会作为软字幕添加到输出视频；\n"
                "勾选「烧录硬字幕」时则烧进画面：\n"
                + "\n".join(self.extra_subtitle_files)
            )
            self.extra_subtitle_clear.setEnabled(True)
        if hasattr(self, "hard_sub_check"):
            self._normalize_all_hard_sub_states()
            self._update_hard_sub_check()
        if hasattr(self, "video_estimate_label"):
            self._update_video_estimate()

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
        files = (
            self.video_files.files or self.audio_files.files
            or self.image_files.files or self.extract_files.files
        )
        if files:
            open_folder(str(Path(files[0]).parent))

    def _warn(self, message: str):
        InfoBar.warning(
            self.tr("提示"), message,
            duration=INFOBAR_DURATION_WARNING,
            position=InfoBarPosition.BOTTOM, parent=self,
        )

    def _current_file_list(self) -> FileListWidget:
        return {
            "video": self.video_files,
            "audio": self.audio_files,
            "image": self.image_files,
            "extract": self.extract_files,
        }[self._current_mode()]

    # 页面空白处也支持拖放
    def dragEnterEvent(self, event):
        if not event.mimeData().hasUrls():
            event.ignore()
            return
        widget = self._current_file_list()
        for url in event.mimeData().urls():
            if Path(url.toLocalFile()).suffix.lower() in widget.exts:
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event):
        widget = self._current_file_list()
        widget.add_files([u.toLocalFile() for u in event.mimeData().urls()])

    def shutdown(self):
        """关闭程序时取消正在进行的转码，避免线程还在跑。"""
        if self.worker is not None:
            try:
                self.worker.cancel()
                self.worker.wait(1500)
            except Exception:
                logger.exception("停止转码线程失败")
            self.worker = None
        if self.probe_thread is not None:
            try:
                self.probe_thread.wait(500)
            except Exception:
                pass
        if self._video_probe_thread is not None:
            try:
                self._video_probe_thread.wait(500)
            except Exception:
                pass
