"""视频压制：在尽量少损失画质的前提下把视频压小。

思路和小丸工具箱类似：H.264/H.265 + CRF，可选降分辨率、
音轨码率和是否保留字幕。和「转码」页的区别是这里一定会重新编码，
所以更适合"文件太大，压小一点"的场景。
"""

import os
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal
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
    CheckBox,
    ComboBox,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    ProgressBar,
    PushButton,
    Slider,
    SubtitleLabel,
)
from qfluentwidgets import FluentIcon as FIF

from videocaptioner.core.constant import (
    INFOBAR_DURATION_ERROR,
    INFOBAR_DURATION_SUCCESS,
    INFOBAR_DURATION_WARNING,
)
from videocaptioner.core.utils.cancellation import CancelToken, CancelledError
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.ui.common.task_notification import notify_task
from videocaptioner.core.utils.platform_utils import open_folder
from videocaptioner.core.utils.transcoder import (
    compress_video,
    estimate_compressed_size,
    probe_media,
    unique_path,
)
from videocaptioner.ui.view.transcode_interface import (
    VIDEO_EXTS,
    FileListWidget,
    _ProbeThread,
    _format_size,
)

logger = setup_logger("compress_interface")

ENCODERS = [
    ("H.264（兼容性最好）", "h264"),
    ("H.265（体积更小，兼容性稍差）", "h265"),
]

PRESETS = [
    ("快速（veryfast）", "veryfast"),
    ("均衡（medium）", "medium"),
    ("慢速高质量（slow）", "slow"),
]

RESOLUTIONS = [
    ("保持原分辨率", 0),
    ("1080p", 1080),
    ("720p", 720),
    ("480p", 480),
]

AUDIO_MODES = [
    ("AAC 96k（体积最小）", "96k"),
    ("AAC 128k（推荐）", "128k"),
    ("AAC 192k（音质更好）", "192k"),
    ("直接复制原音轨", "copy"),
]

CONTAINERS = [
    ("MP4", ".mp4"),
    ("MKV", ".mkv"),
]


class _CompressThread(QThread):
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

    def run(self):
        saved = []
        errors = []
        try:
            for job in self.jobs:
                if self.token.cancelled:
                    break
                src = job["src"]
                self.progress.emit(0, f"正在压制：{Path(src).name}")
                try:
                    ext = job["ext"]
                    stem = job.get("out_stem") or Path(src).stem
                    dst = unique_path(
                        Path(self.out_dir or Path(src).parent) / f"{stem}{ext}"
                    )
                    path, notes = compress_video(
                        src, str(dst),
                        encoder=job["encoder"],
                        crf=job["crf"],
                        preset=job["preset"],
                        max_height=job["max_height"],
                        audio_mode=job["audio_mode"],
                        keep_all_audio=job["keep_all_audio"],
                        keep_subtitles=job["keep_subtitles"],
                        target_ext=ext,
                        info=job.get("info"),
                        progress=self.progress.emit,
                        cancel_token=self.token,
                    )
                    saved.append(str(path))
                    try:
                        before = Path(src).stat().st_size
                        after = path.stat().st_size
                        ratio = int(after / before * 100) if before else 0
                        size_text = (
                            f"{_format_size(before)} → {_format_size(after)}"
                            f"（{ratio}%）"
                        )
                    except OSError:
                        size_text = ""
                    message = size_text
                    if notes:
                        message = (message + "；" if message else "") + "；".join(notes)
                    self.file_done.emit(src, True, message)
                except CancelledError:
                    break
                except Exception as e:
                    logger.warning("压制失败 %s: %s", src, e)
                    errors.append(f"{Path(src).name}：{e}")
                    self.file_done.emit(src, False, str(e))
        finally:
            self.done.emit(saved, errors)


class CompressInterface(QWidget):
    """视频压制。"""

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("compressPage")
        self.setWindowTitle(self.tr("视频压缩"))
        self.setAcceptDrops(True)

        self.media_info = None
        self.probe_thread = None
        self.worker = None
        self._notes = []
        self._probe_path = ""

        self._init_ui()

    # ---------------------------------------------------------------- UI
    def _init_ui(self):
        # 和转码页一致：不套整页滚动区，默认窗口下所有选项和按钮直接可见。
        layout = QVBoxLayout(self)
        configure_tool_layout(layout)

        title = SubtitleLabel(self.tr("视频压缩"), self)
        desc = BodyLabel(
            self.tr("H.264 / H.265 重新编码，在尽量少损失画质的前提下把视频压小。"),
            self,
        )
        desc.setWordWrap(False)
        self.title_label = title
        self.desc_label = desc
        layout.addWidget(title)
        layout.addWidget(desc)

        # 第一行：编码器 / CRF / 速度
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        row1.addWidget(BodyLabel(self.tr("编码器"), self))
        self.encoder = ComboBox(self)
        for label, value in ENCODERS:
            self.encoder.addItem(label, userData=value)
        self.encoder.currentIndexChanged.connect(self._on_encoder_changed)
        row1.addWidget(self.encoder)
        row1.addSpacing(14)

        row1.addWidget(BodyLabel(self.tr("质量 CRF"), self))
        self.crf = Slider(Qt.Horizontal, self)
        self.crf.setRange(16, 32)
        self.crf.setValue(23)
        self.crf.setFixedWidth(220)
        self.crf_label = BodyLabel("23（推荐）", self)
        self.crf.valueChanged.connect(self._update_crf_label)
        row1.addWidget(self.crf)
        row1.addWidget(self.crf_label)
        row1.addStretch(1)
        layout.addLayout(row1)

        # 第二行：速度 / 分辨率 / 容器 / 字幕
        row2 = QHBoxLayout()
        row2.setSpacing(8)
        row2.addWidget(BodyLabel(self.tr("速度"), self))
        self.preset = ComboBox(self)
        for label, value in PRESETS:
            self.preset.addItem(label, userData=value)
        self.preset.setCurrentIndex(1)
        row2.addWidget(self.preset)
        row2.addSpacing(14)

        row2.addWidget(BodyLabel(self.tr("分辨率"), self))
        self.resolution = ComboBox(self)
        for label, value in RESOLUTIONS:
            self.resolution.addItem(label, userData=value)
        row2.addWidget(self.resolution)
        row2.addSpacing(14)

        row2.addWidget(BodyLabel(self.tr("容器"), self))
        self.container = ComboBox(self)
        for label, value in CONTAINERS:
            self.container.addItem(label, userData=value)
        row2.addWidget(self.container)
        row2.addSpacing(14)

        self.keep_subs = CheckBox(self.tr("保留字幕"), self)
        self.keep_subs.setChecked(True)
        row2.addWidget(self.keep_subs)
        row2.addStretch(1)
        layout.addLayout(row2)

        # 第三行：音轨 / 音频
        row3 = QHBoxLayout()
        row3.setSpacing(8)
        row3.addWidget(BodyLabel(self.tr("音轨"), self))
        self.audio_tracks = ComboBox(self)
        self.audio_tracks.addItem(self.tr("只保留第 1 条"), userData=False)
        self.audio_tracks.addItem(self.tr("保留全部音轨"), userData=True)
        row3.addWidget(self.audio_tracks)
        row3.addSpacing(14)

        row3.addWidget(BodyLabel(self.tr("音频"), self))
        self.audio_mode = ComboBox(self)
        for label, value in AUDIO_MODES:
            self.audio_mode.addItem(label, userData=value)
        self.audio_mode.setCurrentIndex(1)
        row3.addWidget(self.audio_mode)
        row3.addStretch(1)
        layout.addLayout(row3)

        self.files = FileListWidget(
            self.tr("添加视频"), VIDEO_EXTS, True, self, editable_names=True
        )
        self.files.changed.connect(self._on_files_changed)
        self.files.selection_changed.connect(lambda _src: self._sync_out_name())
        layout.addWidget(self.files, 1)

        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        out_row.addWidget(BodyLabel(self.tr("输出文件名"), self))
        self.out_name = LineEdit(self)
        self.out_name.setPlaceholderText(
            self.tr("只修改新文件名；选中哪个文件就改哪个（不含扩展名）")
        )
        self.out_name.setClearButtonEnabled(True)
        self.out_name.textEdited.connect(self._apply_out_name)
        out_row.addWidget(self.out_name, 1)
        layout.addLayout(out_row)

        meta_row = QHBoxLayout()
        meta_row.setSpacing(12)
        self.info_label = BodyLabel(self.tr("加入视频后会显示分辨率、时长和音轨数。"), self)
        self.info_label.setStyleSheet("color: #888888; font-size: 12px;")
        meta_row.addWidget(self.info_label, 1)
        self.estimate_label = BodyLabel(
            self.tr("预计压缩后大小：加入视频后显示"), self
        )
        self.estimate_label.setStyleSheet("color: #888888; font-size: 12px;")
        meta_row.addWidget(self.estimate_label)
        layout.addLayout(meta_row)

        self.crf.valueChanged.connect(self._update_estimate)
        self.encoder.currentIndexChanged.connect(self._update_estimate)
        self.resolution.currentIndexChanged.connect(self._update_estimate)
        self.audio_mode.currentIndexChanged.connect(self._update_estimate)
        self.audio_tracks.currentIndexChanged.connect(self._update_estimate)

        help_text = self.tr(
            "CRF 越小画质越好、体积越大：H.264 建议 20～24，H.265 建议 24～28。"
            "压制会重新编码，速度取决于 CPU；中途可取消。"
        )
        self.crf.setToolTip(help_text)
        self.crf_label.setToolTip(help_text)
        self.files.setToolTip(
            self.tr("只换容器、增删音轨或字幕请用「视频压制」页。")
        )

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
        self.status_label.setFixedWidth(212)
        self.open_btn = PushButton(self.tr("打开输出目录"), self, FIF.FOLDER)
        self.open_btn.clicked.connect(self._open_output)
        self.cancel_btn = PushButton(self.tr("取消"), self, FIF.CANCEL)
        self.cancel_btn.clicked.connect(self._cancel)
        self.cancel_btn.setVisible(False)
        self.start_btn = PrimaryPushButton(self.tr("开始压缩"), self, FIF.PLAY)
        self.start_btn.clicked.connect(self._start)
        self.start_btn.setEnabled(False)
        self.files.changed.connect(lambda: self.start_btn.setEnabled(bool(self.files.files) and self.worker is None))

        action_row.addWidget(self.progress, 1)
        action_row.addWidget(self.status_label)
        action_row.addWidget(self.open_btn)
        action_row.addWidget(self.cancel_btn)
        action_row.addWidget(self.start_btn)
        layout.addLayout(action_row)

    # ------------------------------------------------------------ 控件联动
    def _on_encoder_changed(self):
        value = self.encoder.currentData()
        self.crf.setValue(26 if value == "h265" else 23)

    def _update_crf_label(self, value: int):
        if value <= 19:
            desc = self.tr("高画质")
        elif value <= 24:
            desc = self.tr("推荐")
        elif value <= 28:
            desc = self.tr("小体积")
        else:
            desc = self.tr("低画质")
        self.crf_label.setText(f"{value}（{desc}）")

    def _on_files_changed(self):
        self._sync_out_name()
        self._probe()

    def _sync_out_name(self):
        if not hasattr(self, "out_name"):
            return
        src = self.files.current_source()
        text = self.files.output_stem(src) if src else ""
        self._syncing_out_name = True
        try:
            self.out_name.setText(text)
        finally:
            self._syncing_out_name = False

    def _apply_out_name(self, text: str):
        if getattr(self, "_syncing_out_name", False):
            return
        src = self.files.current_source()
        if not src:
            return
        self.files.set_output_stem(src, text)
        clean = self.files.out_names.get(src, "")
        if clean != text:
            self._syncing_out_name = True
            try:
                self.out_name.setText(clean)
            finally:
                self._syncing_out_name = False

    def _probe(self):
        if not self.files.files:
            self.media_info = None
            self.info_label.setText(
                self.tr("加入视频后会显示分辨率、时长和音轨数。")
            )
            return
        path = self.files.files[0]
        self._probe_path = path
        self.probe_thread = _ProbeThread(path)
        self.probe_thread.done.connect(
            lambda info, err, p=path: self._on_probed(info, err, p)
        )
        self.probe_thread.start()
        self.status_label.setText(self.tr("正在读取视频信息…"))

    def _on_probed(self, info, error: str, path: str):
        if self._probe_path != path:
            return
        self.status_label.setText(self.tr("就绪"))
        if error or info is None:
            self.info_label.setText(self.tr("读取失败：") + (error or ""))
            return
        self.media_info = info
        video = info.video_streams[0] if info.video_streams else None
        parts = []
        if video:
            parts.append(f"{video.width}x{video.height}")
        if info.duration_ms:
            seconds = info.duration_ms // 1000
            parts.append(f"{seconds // 60}:{seconds % 60:02d}")
        parts.append(self.tr(f"音频 {len(info.audio_streams)} 条"))
        if info.subtitle_streams:
            parts.append(self.tr(f"字幕 {len(info.subtitle_streams)} 条"))
        self.info_label.setText(" · ".join(parts))
        self._update_estimate()

    def _update_estimate(self, *args):
        info = self.media_info
        if info is None:
            self.estimate_label.setText(
                self.tr("预计压缩后大小：加入视频后显示")
            )
            return
        mode = self.audio_mode.currentData()
        audio_copy = mode == "copy"
        audio_bitrate = (
            128000 if audio_copy else int(str(mode).rstrip("k")) * 1000
        )
        size = estimate_compressed_size(
            info,
            encoder=self.encoder.currentData(),
            crf=self.crf.value(),
            max_height=int(self.resolution.currentData() or 0),
            keep_all_audio=bool(self.audio_tracks.currentData()),
            audio_bitrate=audio_bitrate,
            audio_copy=audio_copy,
        )
        self.estimate_label.setText(
            self.tr("预计压缩后大小：约 {0}（粗估）").format(_format_size(size))
        )

    # ------------------------------------------------------------ 任务
    def _build_jobs(self) -> list:
        files = list(self.files.files)
        if not files:
            self._warn(self.tr("请先添加视频文件"))
            return []
        return [{
            "src": f,
            "encoder": self.encoder.currentData(),
            "crf": self.crf.value(),
            "preset": self.preset.currentData(),
            "max_height": int(self.resolution.currentData() or 0),
            "audio_mode": self.audio_mode.currentData(),
            "keep_all_audio": bool(self.audio_tracks.currentData()),
            "keep_subtitles": self.keep_subs.isChecked(),
            "ext": self.container.currentData(),
            "info": self.media_info if idx == 0 else None,
            "out_stem": self.files.output_stem(f),
        } for idx, f in enumerate(files)]

    def _start(self):
        if self.worker is not None and self.worker.isRunning():
            return
        jobs = self._build_jobs()
        if not jobs:
            return

        self.start_btn.setEnabled(False)
        self.cancel_btn.setVisible(True)
        self.progress.setValue(0)
        self.status_label.setText(self.tr("开始压缩…"))
        self._notes = []
        self.files.reset_status()
        self.files.setEnabled(False)

        self.worker = _CompressThread(jobs, self.out_edit.text().strip())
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
        self.files.set_status(src, self.tr("完成") if ok else self.tr("失败"))
        if ok and message:
            self._notes.append(message)
            self.status_label.setText(message)

    def _on_done(self, saved: list, errors: list):
        cancelled = self.worker is not None and self.worker.token.cancelled
        self.start_btn.setEnabled(True)
        self.cancel_btn.setVisible(False)
        self.files.setEnabled(True)

        if saved:
            self.progress.setValue(100)
            self.status_label.setText(self.tr(f"完成，共 {len(saved)} 个文件"))
            InfoBar.success(
                self.tr("压制完成"),
                self.tr(f"已生成 {len(saved)} 个文件"),
                duration=INFOBAR_DURATION_SUCCESS,
                position=InfoBarPosition.TOP,
                parent=self,
            )
        elif cancelled:
            self.status_label.setText(self.tr("已取消"))
        else:
            self.status_label.setText(self.tr("没有生成文件"))

        if self._notes:
            InfoBar.info(
                self.tr("结果"),
                "\n".join(dict.fromkeys(self._notes))[:600],
                duration=8000,
                position=InfoBarPosition.TOP,
                parent=self,
            )
        if errors:
            InfoBar.warning(
                self.tr("部分文件失败"),
                "\n".join(errors[:5]),
                duration=INFOBAR_DURATION_ERROR,
                position=InfoBarPosition.TOP,
                parent=self,
            )
        if not cancelled:
            if saved and not errors:
                if len(saved) == 1:
                    message = f"已生成 {Path(saved[0]).name}"
                else:
                    message = f"已生成 {len(saved)} 个文件"
                notify_task("视频压缩完成", message)
            elif errors:
                title = "视频压缩部分失败" if saved else "视频压缩失败"
                detail = errors[0]
                if len(errors) > 1:
                    detail = f"成功 {len(saved)} 个，失败 {len(errors)} 个：{detail}"
                elif saved:
                    detail = f"成功 {len(saved)} 个，失败 1 个：{detail}"
                notify_task(title, detail, success=False)
            elif not saved:
                notify_task("视频压缩失败", "没有生成文件", success=False)
        self.worker = None

    # ------------------------------------------------------------ 其他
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

    # 页面空白处也支持拖放
    def dragEnterEvent(self, event):
        if not event.mimeData().hasUrls():
            event.ignore()
            return
        for url in event.mimeData().urls():
            if Path(url.toLocalFile()).suffix.lower() in self.files.exts:
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event):
        self.files.add_files([u.toLocalFile() for u in event.mimeData().urls()])

    def shutdown(self):
        if self.worker is not None:
            try:
                self.worker.cancel()
                self.worker.wait(1500)
            except Exception:
                logger.exception("停止压制线程失败")
            self.worker = None
        if self.probe_thread is not None:
            try:
                self.probe_thread.wait(500)
            except Exception:
                pass
