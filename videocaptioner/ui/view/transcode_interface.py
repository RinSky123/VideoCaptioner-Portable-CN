"""转码界面：视频 / 音频 / 图片互转，以及多音轨提取。"""

import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from PyQt5.QtCore import QEvent, QPointF, QRectF, Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QColor, QKeySequence, QPainter, QPen, QPolygonF
from PyQt5.QtMultimedia import QMediaContent, QMediaPlayer
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QScrollBar,
    QSizePolicy,
    QStackedWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from videocaptioner.ui.components.tool_layout import configure_tool_layout, fit_tool_header, ToolFileTable
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CheckBox,
    ComboBox,
    CompactDoubleSpinBox,
    CompactSpinBox,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    MessageBox,
    MessageBoxBase,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    SegmentedWidget,
    Slider,
    SubtitleLabel,
    TableWidget,
    ToolButton,
    isDarkTheme,
    themeColor,
)
from qfluentwidgets import FluentIcon as FIF

from videocaptioner.config import APPDATA_PATH
from videocaptioner.core.constant import (
    INFOBAR_DURATION_ERROR,
    INFOBAR_DURATION_SUCCESS,
    INFOBAR_DURATION_WARNING,
)
from videocaptioner.core.utils.cancellation import CancelToken, CancelledError
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.silence_cutter import (
    _clock as _fmt_clock,
    analyze_audio_rms,
    build_cut_analysis,
    cut_audio_by_segments,
    cut_audio_output_ext,
    cut_video_by_segments,
    effective_silence_gaps,
    review_points,
    export_cut_points,
    keep_segments,
    remap_subtitles_file,
)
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
from videocaptioner.ui.common.task_notification import notify_task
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


def _fmt_short(ms: int) -> str:
    """播放时间显示：保留到小数点后一位，如 00:12.6。"""
    tenths = max(0, int(round(max(0, int(ms)) / 100.0)))
    hours, rem = divmod(tenths, 36000)
    minutes, rem = divmod(rem, 600)
    seconds, dec = divmod(rem, 10)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{dec}"
    return f"{minutes:02d}:{seconds:02d}.{dec}"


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


SILENCE_PRESETS_PATH = APPDATA_PATH / "silence_presets.json"


def _load_silence_presets() -> dict:
    """读取去气口参数预设；文件损坏时忽略，不影响面板使用。"""
    try:
        if not SILENCE_PRESETS_PATH.is_file():
            return {}
        data = json.loads(SILENCE_PRESETS_PATH.read_text(encoding="utf-8-sig"))
        raw = data.get("presets", data) if isinstance(data, dict) else {}
        if not isinstance(raw, dict):
            return {}
        return {
            str(name): dict(values)
            for name, values in raw.items()
            if str(name).strip() and isinstance(values, dict)
        }
    except Exception as e:  # noqa: BLE001
        logger.warning("读取去气口预设失败：%s", e)
        return {}


def _save_silence_presets(presets: dict) -> None:
    """原子写回去气口参数预设。"""
    APPDATA_PATH.mkdir(parents=True, exist_ok=True)
    tmp = SILENCE_PRESETS_PATH.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(
            {"presets": presets}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    os.replace(tmp, SILENCE_PRESETS_PATH)


class _PresetNameDialog(MessageBoxBase):
    """输入去气口参数预设名称。"""

    def __init__(self, title: str, current: str = "", parent=None):
        super().__init__(parent)
        self.titleLabel = BodyLabel(title, self)
        self.nameEdit = LineEdit(self)
        self.nameEdit.setText(current)
        self.nameEdit.setPlaceholderText(self.tr("输入预设名称"))
        self.nameEdit.setClearButtonEnabled(True)
        hint = BodyLabel(
            self.tr("同名预设会被覆盖；预设只保存气口参数，不包含文件和输出目录。"),
            self,
        )
        hint.setStyleSheet("color: #888888; font-size: 12px;")
        hint.setWordWrap(True)
        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self.nameEdit)
        self.viewLayout.addWidget(hint)
        self.yesButton.setText(self.tr("保存"))
        self.cancelButton.setText(self.tr("取消"))
        self.widget.setMinimumWidth(380)
        self.nameEdit.selectAll()

    def name(self) -> str:
        return self.nameEdit.text().strip()

    def validate(self) -> bool:
        if not self.name():
            self.nameEdit.setPlaceholderText(self.tr("请输入预设名称"))
            self.nameEdit.setFocus()
            return False
        return True


class _SilenceAnalyzeThread(QThread):
    """后台分析音频能量，供去气口预览用。"""

    done = pyqtSignal(object, str, object, object)

    def __init__(
        self,
        path: str,
        sampling_ms: int,
        track_index: int,
        channel_index: int,
        token: CancelToken,
    ):
        super().__init__()
        self.path = path
        self.sampling_ms = sampling_ms
        self.track_index = track_index
        self.channel_index = channel_index
        self.token = token

    def run(self):
        try:
            info = probe_media(self.path)
            streams = info.audio_streams
            if not streams:
                raise RuntimeError("这个文件里没有音频轨")
            idx = (
                self.track_index
                if 0 <= self.track_index < len(streams)
                else 0
            )
            stream = streams[idx]
            channels = max(1, int(stream.channels or 1))
            channel_index = max(0, min(self.channel_index, channels - 1))
            analysis = analyze_audio_rms(
                self.path,
                sampling_ms=self.sampling_ms,
                audio_track_index=stream.ordinal,
                channel_index=channel_index,
                duration_ms=info.duration_ms,
                channel_count=channels,
                cancel_token=self.token,
            )
            self.done.emit(analysis, "", streams, info)
        except CancelledError:
            self.done.emit(None, "", [], None)
        except Exception as e:  # noqa: BLE001
            logger.warning("分析音频失败：%s", e)
            self.done.emit(None, str(e), [], None)


class SilencePreviewWidget(QWidget):
    """音频 RMS 柱状图 + 阈值线 + 静音区间标记，支持滚轮缩放与拖动平移。"""

    viewChanged = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._analysis = None
        self._gaps = []
        self._noise_percent = 1.0
        self._message = "添加音频后自动显示音频波形与静音切点"
        self._zoom = 1.0
        self._view_start_ms = 0.0
        self._dragging = False
        self._drag_x = 0.0
        self._drag_start_ms = 0.0
        self._result_mode = False
        self._splice_points = []
        self._play_position_ms = None
        self.setMinimumHeight(160)
        self.setMaximumHeight(200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)

    def sizeHint(self):
        from PyQt5.QtCore import QSize

        return QSize(640, 180)

    # ---- 视图状态 ----
    def _duration(self) -> float:
        if self._analysis is None:
            return 0.0
        return float(max(1, int(self._analysis.duration_ms)))

    def _min_span_ms(self) -> float:
        return 500.0

    def _max_zoom(self) -> float:
        duration = self._duration()
        if duration <= 0:
            return 1.0
        return max(1.0, min(2048.0, duration / self._min_span_ms()))

    def zoom_factor(self) -> float:
        return float(self._zoom)

    def visible_range(self):
        duration = self._duration()
        if duration <= 0:
            return 0.0, 0.0
        span = duration / max(1.0, self._zoom)
        start = max(0.0, min(duration - span, self._view_start_ms))
        return start, start + span

    def zoom_level(self) -> int:
        max_zoom = self._max_zoom()
        if max_zoom <= 1.0:
            return 0
        import math

        ratio = max(
            0.0,
            min(1.0, math.log(max(1.0, self._zoom)) / math.log(max_zoom)),
        )
        return int(round(ratio * 1000))

    def set_zoom_level(self, level: int):
        max_zoom = self._max_zoom()
        if max_zoom <= 1.0:
            return
        level = max(0, min(1000, int(level)))
        start, end = self.visible_range()
        anchor = (start + end) / 2.0
        zoom = max_zoom ** (level / 1000.0)
        self.set_zoom(zoom, anchor_ms=anchor)

    def _set_view(self, start_ms: float, span_ms: float, notify: bool = True):
        duration = self._duration()
        if duration <= 0:
            return
        min_span = min(duration, self._min_span_ms())
        span = max(min_span, min(duration, float(span_ms)))
        start = max(0.0, min(duration - span, float(start_ms)))
        self._zoom = duration / span
        self._view_start_ms = start
        if notify:
            self.viewChanged.emit()
        self.update()

    def set_zoom(self, zoom: float, anchor_ms=None):
        duration = self._duration()
        if duration <= 0:
            return
        zoom = max(1.0, min(self._max_zoom(), float(zoom)))
        new_span = duration / zoom
        start, end = self.visible_range()
        span = max(1.0, end - start)
        if anchor_ms is None:
            anchor_ms = (start + end) / 2.0
        anchor_ms = max(start, min(end, float(anchor_ms)))
        ratio = (anchor_ms - start) / span
        self._set_view(anchor_ms - ratio * new_span, new_span)

    def set_view_start(self, start_ms: float):
        duration = self._duration()
        if duration <= 0:
            return
        start, end = self.visible_range()
        span = max(1.0, end - start)
        self._set_view(start_ms, span)

    def zoom_by(self, factor: float, anchor_x=None):
        if self._analysis is None:
            return
        start, end = self.visible_range()
        if anchor_x is None:
            anchor_ms = (start + end) / 2.0
        else:
            plot = self._plot_rect()
            frac = (float(anchor_x) - plot.left()) / max(1.0, plot.width())
            frac = max(0.0, min(1.0, frac))
            anchor_ms = start + frac * (end - start)
        self.set_zoom(self._zoom * factor, anchor_ms=anchor_ms)

    def zoom_in(self):
        self.zoom_by(1.6)

    def zoom_out(self):
        self.zoom_by(1.0 / 1.6)

    def reset_view(self):
        duration = self._duration()
        if duration <= 0:
            return
        self._zoom = 1.0
        self._view_start_ms = 0.0
        self.viewChanged.emit()
        self.update()

    def set_message(self, message: str):
        changed = self._analysis is not None
        self._analysis = None
        self._gaps = []
        self._message = message or ""
        self._zoom = 1.0
        self._view_start_ms = 0.0
        self._dragging = False
        self._result_mode = False
        self._splice_points = []
        self._play_position_ms = None
        if changed:
            self.viewChanged.emit()
        self.update()

    def is_result_mode(self) -> bool:
        return self._result_mode

    def set_result(self, analysis, splice_points):
        """显示切分后的波形，并在拼接位置画切点标记。"""
        self._analysis = analysis
        self._result_mode = True
        self._splice_points = [int(p) for p in (splice_points or [])]
        self._selected_splice = 0
        self._gaps = []
        self._noise_percent = 1.0
        self._zoom = 1.0
        self._view_start_ms = 0.0
        self._dragging = False
        self._play_position_ms = 0.0
        self.viewChanged.emit()
        self.update()

    def select_splice(self, index):
        self._selected_splice = index
        if self._result_mode and 0 <= index < len(self._splice_points):
            start, end = self.visible_range()
            span = end - start
            self._set_view(self._splice_points[index] - span / 2, span)
        self.update()

    def set_play_position(self, position_ms, follow: bool = False):
        self._play_position_ms = (
            None if position_ms is None else max(0.0, float(position_ms))
        )
        if (
            follow
            and self._analysis is not None
            and self._play_position_ms is not None
            and self._zoom > 1.001
        ):
            start, end = self.visible_range()
            span = max(1.0, end - start)
            p = min(float(self._analysis.duration_ms), self._play_position_ms)
            if p < start or p > end:
                self._set_view(p - span / 2.0, span)
        self.update()

    def set_data(self, analysis, gaps, noise_percent: float):
        previous = self._analysis
        same_media = (
            previous is not None
            and analysis is not None
            and previous.path == analysis.path
            and previous.duration_ms == analysis.duration_ms
        )
        was_result = self._result_mode
        self._analysis = analysis
        self._gaps = list(gaps or [])
        self._noise_percent = float(noise_percent)
        self._result_mode = False
        self._splice_points = []
        if was_result:
            self._play_position_ms = 0.0
        if not same_media:
            self._zoom = 1.0
            self._view_start_ms = 0.0
            self._dragging = False
        else:
            duration = self._duration()
            span = duration / max(1.0, self._zoom)
            self._view_start_ms = max(
                0.0, min(duration - span, self._view_start_ms)
            )
        self.viewChanged.emit()
        self.update()

    # ---- 鼠标交互 ----
    def _plot_rect(self) -> QRectF:
        w, h = self.width(), self.height()
        return QRectF(10.0, 10.0, max(1.0, w - 20.0), max(1.0, h - 30.0))

    def mousePressEvent(self, event):
        if self._analysis is not None and event.button() == Qt.LeftButton:
            self._dragging = True
            self._drag_x = float(event.x())
            self._drag_start_ms = self.visible_range()[0]
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging and self._analysis is not None:
            plot = self._plot_rect()
            dx = float(event.x()) - self._drag_x
            start, end = self.visible_range()
            span = max(1.0, end - start)
            new_start = (
                self._drag_start_ms - dx / max(1.0, plot.width()) * span
            )
            self._set_view(new_start, span)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._dragging and event.button() == Qt.LeftButton:
            self._dragging = False
            self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self._analysis is not None and event.button() == Qt.LeftButton:
            self.reset_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event):
        if self._analysis is None:
            super().wheelEvent(event)
            return
        delta = event.angleDelta().y()
        if not delta:
            event.ignore()
            return
        factor = 1.25 ** (delta / 120.0)
        self.zoom_by(factor, anchor_x=event.x())
        event.accept()

    # ---- 绘制 ----
    @staticmethod
    def _tick_step(span_ms: float, width: float) -> float:
        target = max(1.0, span_ms / max(3.0, width / 105.0))
        steps = (
            50, 100, 200, 500, 1000, 2000, 5000, 10000, 15000, 30000,
            60000, 120000, 300000, 600000, 1800000, 3600000,
        )
        for step in steps:
            if step >= target:
                return float(step)
        return steps[-1]

    def paintEvent(self, event):
        painter = QPainter(self)
        w, h = self.width(), self.height()
        dark = isDarkTheme()
        painter.fillRect(
            self.rect(), QColor("#1E1E1E" if dark else "#F3F3F3")
        )
        analysis = self._analysis
        if analysis is None or not analysis.rms or not analysis.duration_ms:
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setPen(QColor("#999999" if dark else "#777777"))
            painter.drawText(
                QRectF(0, 0, w, h), Qt.AlignCenter, self._message or ""
            )
            painter.end()
            return

        plot = QRectF(0.0, 0.0, float(w), max(1.0, h - 20.0))
        wave_top = 8.0
        wave_h = max(30.0, plot.height() - wave_top - 2.0)
        wave_cy = wave_top + wave_h / 2.0
        rms = analysis.rms
        duration = max(1, int(analysis.duration_ms))
        vstart, vend = self.visible_range()
        span = max(1.0, vend - vstart)
        threshold = max(1e-6, self._noise_percent / 100.0)

        # 与检查字幕面板一致：10ms 峰值桶；旧缓存没有峰值时退回 RMS
        peaks = list(getattr(analysis, "peaks", None) or [])
        bucket_ms = max(
            1, int(getattr(analysis, "peak_bucket_ms", 10) or 10)
        )
        if not peaks:
            peaks = rms
            bucket_ms = max(
                1, int(getattr(analysis, "sampling_ms", 50) or 50)
            )

        def x_of(ms: float) -> float:
            return plot.left() + (ms - vstart) / span * plot.width()

        def peak_at(start_ms: float, end_ms: float) -> float:
            if not peaks or end_ms <= 0:
                return 0.0
            if start_ms >= duration:
                return 0.0
            i0 = max(0, int(start_ms / bucket_ms))
            i1 = max(i0 + 1, int(end_ms / bucket_ms))
            chunk = peaks[i0:i1]
            return max(chunk) if chunk else 0.0

        # 静音区间底色（切分结果视图不显示原静音区间）
        if not self._result_mode:
            painter.save()
            painter.setClipRect(plot)
            for start, end in self._gaps:
                if end <= vstart or start >= vend:
                    continue
                x0 = max(plot.left(), x_of(max(0, start)))
                x1 = min(plot.right(), x_of(min(duration, end)))
                if x1 > x0:
                    painter.fillRect(
                        QRectF(x0, plot.top(), x1 - x0, plot.height()),
                        QColor(245, 166, 35, 46 if dark else 44),
                    )
            painter.restore()

        # 峰值圆角波形条：与检查字幕面板同款
        # （8px 间距、4px 圆头竖条、#28F08B，按绝对时间网格取样）
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#28F08B"))
        step_px = 8
        bar_w = 4.0
        slots = max(1, int(round(plot.width() / step_px)))
        raw_interval = span / float(slots)
        bar_interval = max(1, int(round(raw_interval)))
        width = max(1, int(round(plot.width())))
        k = int(math.floor(vstart / float(bar_interval)))
        while True:
            t0 = k * bar_interval
            if t0 >= vend:
                break
            k += 1
            t1 = t0 + bar_interval
            if t1 <= 0 or t0 >= duration:
                continue
            x = int(round((t0 - vstart) / span * plot.width()))
            if x >= width:
                break
            if x + bar_w < 0:
                continue
            pv = peak_at(max(0, t0), t1)
            half = max(1.5, float(pv * (wave_h - 6) / 2.0))
            top = int(round(wave_cy - half))
            bar_h = max(3, int(round(half * 2)))
            painter.drawRoundedRect(
                QRectF(plot.left() + x, top, bar_w, bar_h),
                bar_w / 2,
                bar_w / 2,
            )
        painter.setRenderHint(QPainter.Antialiasing, True)

        font = painter.font()
        font.setPixelSize(11)
        painter.setFont(font)
        if not self._result_mode:
            # 阈值线
            ty = wave_cy - min(
                (wave_h - 6) / 2.0, threshold * (wave_h - 6) / 2.0
            )
            painter.setPen(
                QPen(
                    QColor("#FF5A5F") if dark else QColor("#D93025"),
                    1.2,
                    Qt.DashLine,
                )
            )
            painter.drawLine(QPointF(plot.left(), ty), QPointF(plot.right(), ty))
            painter.setPen(QColor("#FF7A7F") if dark else QColor("#C5221F"))
            painter.drawText(
                QRectF(plot.left() + 4, max(0.0, ty - 16), 100, 14),
                Qt.AlignLeft | Qt.AlignVCenter,
                f"阈值 {self._noise_percent:g}%",
            )

            # 静音分界线与编号
            gap_color = QColor("#FFC53D") if dark else QColor("#B26A00")
            if self._gaps:
                painter.save()
                painter.setClipRect(plot)
                painter.setPen(QPen(gap_color, 1.2))
                for idx, (start, end) in enumerate(self._gaps, 1):
                    if end <= vstart or start >= vend:
                        continue
                    x0 = x_of(max(0, min(duration, start)))
                    x1 = x_of(max(0, min(duration, end)))
                    painter.drawLine(
                        QPointF(x0, plot.top()), QPointF(x0, plot.bottom())
                    )
                    painter.drawLine(
                        QPointF(x1, plot.top()), QPointF(x1, plot.bottom())
                    )
                    vis_x0 = max(plot.left(), x0)
                    vis_x1 = min(plot.right(), x1)
                    vis_w = vis_x1 - vis_x0
                    if vis_w >= 18.0:
                        label = str(idx)
                        if vis_w >= 78.0:
                            label = (
                                f"{idx} 剪{max(0, end - start) / 1000.0:.1f}s"
                            )
                        painter.setPen(gap_color)
                        painter.drawText(
                            QRectF(
                                vis_x0 + 3,
                                plot.top() + 2,
                                max(16.0, vis_w - 6),
                                14,
                            ),
                            Qt.AlignLeft | Qt.AlignVCenter,
                            label,
                        )
                painter.restore()
        else:
            # 切分后的拼接点标记
            base_color = QColor("#FFC53D") if dark else QColor("#B26A00")
            if self._splice_points:
                painter.save()
                painter.setClipRect(plot)
                for idx, point in enumerate(self._splice_points, 1):
                    if point < vstart or point > vend:
                        continue
                    active = idx - 1 == self._selected_splice
                    splice_color = (QColor("#62cdff" if dark else "#0067c0")
                                    if active else base_color)
                    x = x_of(point)
                    painter.setPen(QPen(splice_color, 2.5 if active else 1.6))
                    painter.drawLine(
                        QPointF(x, plot.top()), QPointF(x, plot.bottom())
                    )
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(splice_color)
                    painter.drawPolygon(
                        QPolygonF([
                            QPointF(x, plot.top() + 1),
                            QPointF(x - 5, plot.top() + 10),
                            QPointF(x + 5, plot.top() + 10),
                        ])
                    )
                    painter.setPen(splice_color)
                    label = f"切点 {idx}"
                    lx = x + 7
                    if lx + 58 > plot.right():
                        lx = max(plot.left() + 2, x - 62)
                    painter.drawText(
                        QRectF(lx, plot.top() + 2, 60, 14),
                        Qt.AlignLeft | Qt.AlignVCenter,
                        label,
                    )
                painter.restore()

        # 时间刻度
        step = self._tick_step(span, plot.width())
        first_tick = int(math.ceil(vstart / step) * step)
        tick_count = 0
        ms = first_tick
        while ms <= vend + 0.5 and tick_count < 32:
            tx = x_of(ms)
            if plot.left() - 1 <= tx <= plot.right() + 1:
                painter.setPen(
                    QColor(255, 255, 255, 40) if dark else QColor(0, 0, 0, 30)
                )
                painter.drawLine(
                    QPointF(tx, plot.bottom() - 5),
                    QPointF(tx, plot.bottom()),
                )
                painter.setPen(QColor("#999999" if dark else "#777777"))
                text = _fmt_clock(int(round(ms)))
                if tx <= plot.left() + 2:
                    rect = QRectF(tx + 4, plot.bottom() + 2, 72, 14)
                    align = Qt.AlignLeft
                elif tx >= plot.right() - 2:
                    rect = QRectF(tx - 76, plot.bottom() + 2, 72, 14)
                    align = Qt.AlignRight
                else:
                    rect = QRectF(tx - 40, plot.bottom() + 2, 80, 14)
                    align = Qt.AlignHCenter
                painter.drawText(rect, align | Qt.AlignVCenter, text)
            ms += step
            tick_count += 1

        # 播放位置线
        if self._play_position_ms is not None:
            pms = max(0.0, min(float(duration), float(self._play_position_ms)))
            if vstart <= pms <= vend:
                px = x_of(pms)
                painter.setPen(QPen(QColor("#FF7A45"), 1.8))
                painter.drawLine(
                    QPointF(px, plot.top()), QPointF(px, plot.bottom())
                )
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#FF7A45"))
                painter.drawEllipse(QPointF(px, plot.top() + 4), 3.2, 3.2)
        painter.end()


class _RunThread(QThread):
    progress = pyqtSignal(int, str)
    file_done = pyqtSignal(str, bool, str)
    done = pyqtSignal(list, list)
    silence_cut_done = pyqtSignal(object)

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

        if kind == "silence_export_audio":
            return self._run_silence_export_audio(job)

        if kind in ("silence_cut", "silence_export"):
            return self._run_silence_job(job)

        return []

    def _run_silence_export_audio(self, job: dict):
        """把预览切分音频复制到输出目录，并按需重映射所选字幕。"""
        preview_path = Path(str(job.get("preview_path") or ""))
        if not preview_path.is_file():
            raise RuntimeError("切分预览文件不存在，请重新切分")
        src = str(job.get("src") or "")
        stem = job.get("out_stem") or (
            Path(src).stem if src else preview_path.stem
        )
        if self.out_dir:
            out_root = Path(self.out_dir)
        elif src:
            out_root = Path(src).parent
        else:
            out_root = preview_path.parent
        out_root.mkdir(parents=True, exist_ok=True)
        ext = preview_path.suffix.lower()
        dst = unique_path(out_root / f"{stem}_去气口{ext}")
        self.progress.emit(20, f"正在导出音频：{dst.name}")
        shutil.copy2(preview_path, dst)
        saved = [(str(dst), [])]
        sub_src = str(job.get("subtitle_file") or "")
        if sub_src:
            if not Path(sub_src).is_file():
                raise RuntimeError(f"字幕文件不存在：{sub_src}")
            sub_ext = Path(sub_src).suffix.lower() or ".srt"
            sub_dst = unique_path(out_root / f"{stem}_去气口{sub_ext}")
            remap_subtitles_file(
                sub_src, str(sub_dst), job.get("keeps") or []
            )
            saved.append((str(sub_dst), []))
        self.progress.emit(100, "完成")
        return saved

    def _run_silence_job(self, job: dict):
        """去气口：分析静音后切分音频，或导出切点文件。"""
        kind = job["kind"]
        src = job["src"]
        info = probe_media(src)
        streams = info.audio_streams
        if not streams:
            raise RuntimeError("这个文件里没有音频轨")
        track_ordinal = int(job.get("audio_track", 0) or 0)
        stream = next(
            (st for st in streams if int(st.ordinal) == track_ordinal),
            streams[0],
        )
        track = streams.index(stream)
        channels = max(1, int(stream.channels or 1))
        channel = max(0, min(int(job.get("channel", 0)), channels - 1))
        sampling_ms = int(job.get("sampling_ms", 50))

        cached = job.get("analysis")
        reuse = (
            cached is not None
            and str(getattr(cached, "path", "")) == str(src)
            and int(getattr(cached, "sampling_ms", 0) or 0) == sampling_ms
            and int(getattr(cached, "audio_track_index", -1)) == int(stream.ordinal)
            and int(getattr(cached, "channel_index", -1)) == channel
        )
        if reuse:
            analysis = cached
            self.progress.emit(8, f"正在切分：{Path(src).name}")
        else:
            self.progress.emit(2, f"正在分析音频：{Path(src).name}")

            def analyze_progress(pct: int, _msg: str):
                self.progress.emit(
                    max(2, min(35, int(2 + pct * 0.33))),
                    f"正在分析音频：{pct}%",
                )

            analysis = analyze_audio_rms(
                src,
                sampling_ms=sampling_ms,
                audio_track_index=stream.ordinal,
                channel_index=channel,
                duration_ms=info.duration_ms,
                channel_count=channels,
                progress=analyze_progress,
                cancel_token=self.token,
            )
        gaps = effective_silence_gaps(analysis, job, job.get("preserved", ()))
        keeps = keep_segments(analysis.duration_ms, gaps)
        if not gaps or not keeps:
            raise RuntimeError("未检测到静音，无需剪辑")

        stem = job.get("out_stem") or Path(src).stem
        out_root = Path(self.out_dir or Path(src).parent)
        params = {
            "noise_percent": job.get("noise_percent", 1.0),
            "min_silence_ms": job.get("min_silence_ms", 1000),
            "sampling_ms": sampling_ms,
            "offset_in_ms": job.get("offset_in_ms", 0),
            "offset_out_ms": job.get("offset_out_ms", 0),
            "audio_track": track + 1,
            "channel": channel + 1,
        }

        if kind == "silence_export":
            self.progress.emit(60, "正在导出切点…")
            saved = export_cut_points(
                src,
                str(out_root),
                stem,
                analysis.duration_ms,
                gaps,
                keeps,
                params,
                info=info,
                fmt=job.get("fmt", "json"),
            )
            self.progress.emit(100, "完成")
            return [(str(p), []) for p in saved]

        ext = cut_audio_output_ext(src)
        preview_root = (
            Path(tempfile.gettempdir()) / "VideoCaptioner_silence_preview"
        )
        preview_root.mkdir(parents=True, exist_ok=True)
        dst = unique_path(preview_root / f"{stem}_去气口{ext}")
        cut_progress_start = 8 if reuse else 35

        def cut_progress(pct: int, _msg: str):
            overall = cut_progress_start + int(
                pct * (100 - cut_progress_start) / 100
            )
            self.progress.emit(overall, f"正在切分：{pct}%")

        path = cut_audio_by_segments(
            src,
            str(dst),
            keeps,
            info=info,
            audio_ordinal=stream.ordinal,
            progress=cut_progress,
            cancel_token=self.token,
        )
        splice_points = review_points(gaps, keeps)
        result_analysis = build_cut_analysis(analysis, keeps)
        payload = {
            "src": src,
            "output_path": str(path),
            "preview": True,
            "keeps": [(int(a), int(b)) for a, b in keeps],
            "gaps": [(int(a), int(b)) for a, b in gaps],
            "splice_points": splice_points,
            "source_analysis": analysis,
            "streams": streams,
            "result_analysis": result_analysis,
            "result_duration_ms": int(result_analysis.duration_ms),
            "original_duration_ms": int(analysis.duration_ms),
        }
        self.silence_cut_done.emit(payload)
        self.progress.emit(100, "完成")
        return [(str(path), [])]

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
        self.count_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(self.count_label, 1)
        layout.addLayout(row)

        self.table = ToolFileTable(self, self.tr("拖入文件，或点击上方「{0}」").format(label))
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(
            [self.tr("文件"), self.tr("大小"), self.tr("状态")]
        )
        self.table.setEditTriggers(TableWidget.NoEditTriggers)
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
        self._refresh()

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
        self.remove_btn.setEnabled(bool(self.table.selectedIndexes()))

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
        self.remove_btn.setEnabled(bool(self.table.selectedIndexes()))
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

    def __init__(
        self, parent=None, video_only: bool = False, silence_only: bool = False
    ):
        super().__init__(parent=parent)
        self.video_only = video_only
        self.silence_only = silence_only
        if silence_only:
            self.setObjectName("silenceInterface")
            self.setWindowTitle(self.tr("去气口"))
        else:
            self.setObjectName(
                "muxInterface" if video_only else "transcodeInterface"
            )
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
        # 去气口（静音剪辑）
        self._silence_cache = {}  # (path, sampling, track, channel) -> (analysis, streams)
        self._silence_analysis = None
        self._silence_streams = []
        self._silence_gaps = []
        self._silence_info = None
        self._silence_thread = None
        self._silence_token = None
        self._silence_running_key = None
        self._silence_pending_full = False
        self._silence_action = ""
        self._silence_updating = False
        self._silence_presets = _load_silence_presets()
        self._silence_preset_updating = False
        self._silence_result = None
        self._silence_results = {}
        self._silence_preview_files = []
        # 原始区间列表同时充当撤销栈；切分后的时间和序号不能作标识。
        self._preserved_gaps = {}
        self._review_params = {}
        self._all_preserved = set()
        self._review_index = 0
        self._review_range = None
        self._silence_running_action = ""
        self._silence_subtitles = {}
        self._silence_play_source = ""
        self._silence_play_duration = 0
        self._silence_play_syncing = False
        self._silence_play_error_shown = False
        self._silence_play_want_playing = False
        self._silence_seek_guard_until = 0.0
        self._silence_timer = QTimer(self)
        self._silence_timer.setSingleShot(True)
        self._silence_timer.setInterval(180)
        self._silence_timer.timeout.connect(self._run_silence_refresh)
        self._silence_need_full = True

        self._init_ui()

    # ---------------------------------------------------------------- UI
    def _init_ui(self):
        if self.silence_only:
            self._init_silence_only_ui()
            return
        # 不再整页套滚动区：默认窗口下所有按钮、选项、文件列表和音轨表
        # 全部直接可见；窗口放大只让文件/轨道表格变高，多显示几行。
        layout = QVBoxLayout(self)
        configure_tool_layout(layout)
        self._tool_layout = layout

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
                    "视频 / 音频 / 图片格式互转、提取音轨；"
                    "双击轨道行可改输出名称。"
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
        self.silence_page = None

        page_items = [
            ("video", self.tr("视频转码"), self.video_page),
            ("audio", self.tr("音频转码"), self.audio_page),
            ("image", self.tr("图片转码"), self.image_page),
            ("subtitle", self.tr("字幕转换"), self.subtitle_page),
            ("extract", self.tr("提取音频"), self.extract_page),
        ]

        for key, text, page in page_items:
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
        self.status_label.setFixedWidth(212)
        self.open_btn = PushButton(self.tr("打开输出目录"), self, FIF.FOLDER)
        self.open_btn.clicked.connect(self._open_output)
        self.cancel_btn = PushButton(self.tr("取消"), self, FIF.CANCEL)
        self.cancel_btn.clicked.connect(self._cancel)
        self.cancel_btn.setVisible(False)
        self.start_btn = PrimaryPushButton(self.tr("开始转码"), self, FIF.PLAY)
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

        for file_list in self._all_file_lists():
            file_list.changed.connect(self._sync_start_button)
        self._sync_start_button()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self.video_only and not self.silence_only:
            short = fit_tool_header(self._tool_layout, event.size())
            self._fit_video_tools(short, event.size().width())

    def _fit_video_tools(self, short, width):
        compact = width < 890
        table = self.video_audio_table
        table.horizontalHeader().setMinimumSectionSize(42 if compact else 50)
        for column, pixels in ((0, 42), (1, 46), (3, 52), (4, 86)) if compact else ((0, 50), (1, 70), (3, 80), (4, 120)):
            table.setColumnWidth(column, pixels)

        self.video_page.layout().setSpacing(3 if short else 6)
        self.video_files.table.setMinimumHeight(70 if short else 96)
        for table in (self.video_audio_table, self.video_sub_table, self.extract_table):
            table.setMinimumHeight(72 if short else 112)

    def _sync_start_button(self):
        mode = self._current_mode()
        labels = {"subtitle": self.tr("开始转换"), "extract": self.tr("开始提取")}
        default = self.tr("开始压制") if self.video_only else self.tr("开始转码")
        self.start_btn.setText(labels.get(mode, default))
        self.start_btn.setEnabled(bool(self._current_file_list().files) and self.worker is None)

    def _init_silence_only_ui(self):
        layout = QVBoxLayout(self)
        configure_tool_layout(layout)

        title = SubtitleLabel(self.tr("去气口"), self)
        desc = BodyLabel(
            self.tr(
                "自动剪掉音频里的静音气口：分析波形、预览切点、试听切分结果并导出音频；"
                "支持同步重映射字幕。空格仅用于播放 / 暂停。"
            ),
            self,
        )
        desc.setWordWrap(False)
        self.title_label = title
        self.desc_label = desc
        layout.addWidget(title)
        layout.addWidget(desc)

        self._build_silence_page()
        layout.addWidget(self.silence_page, 1)

        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        out_row.addWidget(BodyLabel(self.tr("输出目录"), self))
        self.out_edit = LineEdit(self)
        self.out_edit.setPlaceholderText(
            self.tr("留空表示输出到每个源文件所在目录")
        )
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
        self.open_btn = PushButton(
            self.tr("打开输出目录"), self, FIF.FOLDER
        )
        self.open_btn.clicked.connect(self._open_output)
        self.cancel_btn = PushButton(self.tr("取消"), self, FIF.CANCEL)
        self.cancel_btn.clicked.connect(self._cancel)
        self.cancel_btn.setVisible(False)
        action_row.addWidget(self.progress, 1)
        action_row.addWidget(self.status_label)
        action_row.addWidget(self.open_btn)
        action_row.addWidget(self.cancel_btn)
        layout.addLayout(action_row)

        action_row.addWidget(self.silence_cut_btn)

        # 空格只负责播放/暂停，不触发任何已聚焦按钮或控件
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

    def _on_silence_space(self):
        if not getattr(self, "_silence_play_source", ""):
            return
        self._toggle_silence_play()

    def eventFilter(self, obj, event):
        if (
            self.silence_only
            and event.type() == QEvent.KeyPress
            and event.key() == Qt.Key_Space
            and (event.modifiers() & ~Qt.KeypadModifier) == Qt.NoModifier
            and isinstance(obj, QWidget)
            and (obj is self or self.isAncestorOf(obj))
        ):
            if not event.isAutoRepeat():
                self._on_silence_space()
            event.accept()
            return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        if self.silence_only and event.key() == Qt.Key_Space:
            if not event.isAutoRepeat():
                self._on_silence_space()
            event.accept()
            return
        super().keyPressEvent(event)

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
        self.subtitle_format.setMinimumWidth(158)
        for label, ext in SUBTITLE_TARGETS:
            self.subtitle_format.addItem(label, userData=ext)
        self.subtitle_format.currentIndexChanged.connect(
            self._on_subtitle_format_changed
        )
        opts.addWidget(self.subtitle_format)

        opts.addSpacing(4)
        opts.addWidget(BodyLabel(self.tr("源编码"), page))
        self.subtitle_encoding = ComboBox(page)
        self.subtitle_encoding.setMinimumWidth(134)
        for label, value in SUBTITLE_ENCODINGS:
            self.subtitle_encoding.addItem(label, userData=value)
        opts.addWidget(self.subtitle_encoding)

        opts.addSpacing(4)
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

    # ------------------------------------------------------------ 去气口
    def _build_silence_page(self):
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(6)

        self.silence_files = FileListWidget(
            self.tr("添加音频"), AUDIO_EXTS, True, page
        )
        self.silence_files.changed.connect(self._on_silence_files_changed)
        self.silence_files.selection_changed.connect(
            self._on_silence_selection_changed
        )
        layout.addWidget(self.silence_files, 1)

        # 参数预设
        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        preset_row.addWidget(BodyLabel(self.tr("参数预设"), page))
        self.silence_preset_combo = ComboBox(page)
        self.silence_preset_combo.setFixedWidth(180)
        self.silence_preset_combo.setPlaceholderText(self.tr("选择预设…"))
        self.silence_preset_combo.setToolTip(
            self.tr("选择已保存的气口参数预设并一键套用")
        )
        self.silence_preset_combo.activated.connect(
            self._on_silence_preset_selected
        )
        preset_row.addWidget(self.silence_preset_combo)
        self.silence_preset_save = PushButton(
            self.tr("保存预设"), page, FIF.SAVE
        )
        self.silence_preset_save.setToolTip(
            self.tr("把当前阈值、偏移、采样间隔等参数保存为预设")
        )
        self.silence_preset_save.clicked.connect(
            self._on_save_silence_preset
        )
        preset_row.addWidget(self.silence_preset_save)
        self.silence_preset_delete = ToolButton(FIF.DELETE, page)
        self.silence_preset_delete.setToolTip(
            self.tr("删除当前选中的参数预设")
        )
        self.silence_preset_delete.clicked.connect(
            self._on_delete_silence_preset
        )
        preset_row.addWidget(self.silence_preset_delete)
        preset_row.addStretch(1)
        preset_hint = CaptionLabel(
            self.tr("可把常用的阈值 / 偏移 / 采样组合保存成预设，下次直接套用"),
            page,
        )
        preset_hint.setStyleSheet("color: rgba(128,128,128,0.9);")
        preset_row.addWidget(preset_hint)
        layout.addLayout(preset_row)

        # 参数第一行：能量阈值 / 最短静音 / 采样间隔
        row1 = QHBoxLayout()
        row1.setSpacing(4)
        row1.addWidget(BodyLabel(self.tr("噪声阈值"), page))
        self.silence_noise = CompactDoubleSpinBox(page)
        self.silence_noise.setRange(0.1, 100.0)
        self.silence_noise.setDecimals(1)
        self.silence_noise.setSingleStep(0.5)
        self.silence_noise.setValue(1.0)
        self.silence_noise.setSuffix(" %")
        self.silence_noise.setFixedWidth(90)
        self.silence_noise.setToolTip(
            self.tr("音量低于该百分比时视为静音（默认 1%）")
        )
        row1.addWidget(self.silence_noise)
        row1.addSpacing(8)

        row1.addWidget(BodyLabel(self.tr("最短静音"), page))
        self.silence_min = CompactSpinBox(page)
        self.silence_min.setRange(100, 10000)
        self.silence_min.setSingleStep(100)
        self.silence_min.setValue(1000)
        self.silence_min.setSuffix(" ms")
        self.silence_min.setFixedWidth(106)
        self.silence_min.setToolTip(
            self.tr("连续静音达到该时长就会被剪掉（默认 1000 ms）")
        )
        row1.addWidget(self.silence_min)
        row1.addSpacing(8)

        row1.addWidget(BodyLabel(self.tr("采样间隔"), page))
        self.silence_sampling = CompactSpinBox(page)
        self.silence_sampling.setRange(10, 1000)
        self.silence_sampling.setSingleStep(5)
        self.silence_sampling.setValue(50)
        self.silence_sampling.setSuffix(" ms")
        self.silence_sampling.setFixedWidth(106)
        self.silence_sampling.setToolTip(
            self.tr("每隔多少毫秒分析一次音量（默认 50 ms，越小越精细）")
        )
        row1.addWidget(self.silence_sampling)
        row1.addStretch(1)
        sub_box = QVBoxLayout()
        sub_box.setSpacing(2)
        sub_head = QHBoxLayout()
        sub_head.setSpacing(6)
        sub_head.addStretch(1)
        sub_head.addWidget(BodyLabel(self.tr("字幕"), page))
        self.silence_sub_btn = PushButton(
            self.tr("选择字幕"), page, FIF.ADD
        )
        self.silence_sub_btn.setToolTip(
            self.tr("选择要一起切气口的字幕文件（SRT / ASS / SSA / VTT）")
        )
        self.silence_sub_btn.clicked.connect(
            self._choose_silence_subtitle
        )
        sub_head.addWidget(self.silence_sub_btn)
        sub_box.addLayout(sub_head)
        sub_name_row = QHBoxLayout()
        sub_name_row.setSpacing(4)
        sub_name_row.addStretch(1)
        self.silence_sub_label = CaptionLabel(self.tr("未选择"), page)
        self.silence_sub_label.setAlignment(
            Qt.AlignRight | Qt.AlignVCenter
        )
        self.silence_sub_label.setStyleSheet(
            "color: rgba(128,128,128,0.9);"
        )
        self.silence_sub_btn.setEnabled(False)
        sub_name_row.addWidget(self.silence_sub_label)
        self.silence_sub_clear = ToolButton(FIF.CANCEL, page)
        self.silence_sub_clear.setToolTip(self.tr("取消字幕"))
        self.silence_sub_clear.setVisible(False)
        self.silence_sub_clear.clicked.connect(
            self._clear_silence_subtitle
        )
        sub_name_row.addWidget(self.silence_sub_clear)
        sub_box.addLayout(sub_name_row)
        self._sub_name_row = sub_name_row
        self._sub_box = sub_box
        self._preset_row = preset_row
        self._preset_hint = preset_hint
        self._noise_row = row1
        row1.addLayout(sub_box)
        layout.addLayout(row1)

        # 参数第二行：前后偏移 / 音轨 / 声道
        row2 = QHBoxLayout()
        row2.setSpacing(4)
        row2.addWidget(BodyLabel(self.tr("前偏移"), page))
        self.silence_offset_in = CompactSpinBox(page)
        self.silence_offset_in.setRange(-3000, 3000)
        self.silence_offset_in.setSingleStep(10)
        self.silence_offset_in.setValue(0)
        self.silence_offset_in.setSuffix(" ms")
        self.silence_offset_in.setFixedWidth(104)
        self.silence_offset_in.setToolTip(
            self.tr("静音起点向后收缩的毫秒数（正数多保留开头，负数多剪掉）")
        )
        row2.addWidget(self.silence_offset_in)
        row2.addSpacing(6)

        row2.addWidget(BodyLabel(self.tr("后偏移"), page))
        self.silence_offset_out = CompactSpinBox(page)
        self.silence_offset_out.setRange(-3000, 3000)
        self.silence_offset_out.setSingleStep(10)
        self.silence_offset_out.setValue(0)
        self.silence_offset_out.setSuffix(" ms")
        self.silence_offset_out.setFixedWidth(104)
        self.silence_offset_out.setToolTip(
            self.tr("静音终点向前收缩的毫秒数（正数多保留结尾，负数多剪掉）")
        )
        row2.addWidget(self.silence_offset_out)

        self.silence_lock = CheckBox(self.tr("联动"), page)
        self.silence_lock.setChecked(False)
        self.silence_lock.setToolTip(self.tr("前后偏移保持相同数值"))
        self.silence_offset_out.setEnabled(True)
        row2.addWidget(self.silence_lock)
        row2.addSpacing(8)

        self._track_title = BodyLabel(self.tr("音轨"), page)
        row2.addWidget(self._track_title)
        self.silence_track = ComboBox(page)
        self.silence_track.addItem(self.tr("音轨 1"), userData=0)
        self.silence_track.setFixedWidth(210)
        row2.addWidget(self.silence_track)
        row2.addSpacing(6)

        self._channel_title = BodyLabel(self.tr("声道"), page)
        row2.addWidget(self._channel_title)
        self.silence_channel = ComboBox(page)
        self.silence_channel.addItem(self.tr("声道 1"), userData=0)
        self.silence_channel.setFixedWidth(88)
        row2.addWidget(self.silence_channel)
        row2.addStretch(1)
        layout.addLayout(row2)

        # 波形预览缩放工具条
        zoom_row = QHBoxLayout()
        zoom_row.setSpacing(4)
        zoom_row.addWidget(BodyLabel(self.tr("气口预览"), page))
        self.silence_zoom_out = ToolButton(FIF.ZOOM_OUT, page)
        self.silence_zoom_out.setToolTip(self.tr("缩小波形"))
        self.silence_zoom_out.clicked.connect(
            lambda: self.silence_preview.zoom_out()
        )
        zoom_row.addWidget(self.silence_zoom_out)
        self.silence_zoom_slider = Slider(Qt.Horizontal, page)
        self.silence_zoom_slider.setRange(0, 1000)
        self.silence_zoom_slider.setValue(0)
        self.silence_zoom_slider.setFixedWidth(130)
        self.silence_zoom_slider.setToolTip(
            self.tr("拖动缩放波形，查看每段静音的切点")
        )
        zoom_row.addWidget(self.silence_zoom_slider)
        self.silence_zoom_in = ToolButton(FIF.ZOOM_IN, page)
        self.silence_zoom_in.setToolTip(self.tr("放大波形"))
        self.silence_zoom_in.clicked.connect(
            lambda: self.silence_preview.zoom_in()
        )
        zoom_row.addWidget(self.silence_zoom_in)
        self.silence_zoom_fit = PushButton(
            self.tr("全览"), page, FIF.FIT_PAGE
        )
        self.silence_zoom_fit.setFixedWidth(82)
        self.silence_zoom_fit.setToolTip(self.tr("恢复完整时间轴（双击波形也可复位）"))
        self.silence_zoom_fit.clicked.connect(
            lambda: self.silence_preview.reset_view()
        )
        zoom_row.addWidget(self.silence_zoom_fit)
        self.silence_zoom_label = CaptionLabel("", page)
        self.silence_zoom_label.setStyleSheet(
            "color: rgba(128,128,128,0.95);"
        )
        zoom_row.addWidget(self.silence_zoom_label)
        zoom_row.addStretch(1)
        layout.addLayout(zoom_row)

        self.silence_preview = SilencePreviewWidget(page)
        self.silence_preview.viewChanged.connect(self._sync_silence_zoom_ui)
        layout.addWidget(self.silence_preview)
        self._silence_zoom_syncing = False
        self.silence_zoom_slider.valueChanged.connect(
            self._on_silence_zoom_slider_changed
        )
        self.silence_scroll = QScrollBar(Qt.Horizontal, page)
        self.silence_scroll.setFixedHeight(10)
        self.silence_scroll.setToolTip(self.tr("左右拖动查看波形不同位置"))
        self.silence_scroll.setStyleSheet(
            """
            QScrollBar:horizontal {
                background: transparent;
                height: 10px;
                margin: 0px;
            }
            QScrollBar::handle:horizontal {
                background: rgba(128, 128, 128, 0.55);
                border-radius: 5px;
                min-width: 28px;
            }
            QScrollBar::handle:horizontal:hover {
                background: rgba(128, 128, 128, 0.78);
            }
            QScrollBar::handle:horizontal:disabled {
                background: rgba(128, 128, 128, 0.28);
            }
            QScrollBar::add-line:horizontal,
            QScrollBar::sub-line:horizontal {
                width: 0px;
                height: 0px;
            }
            QScrollBar::add-page:horizontal,
            QScrollBar::sub-page:horizontal {
                background: transparent;
            }
            """
        )
        self.silence_scroll.valueChanged.connect(
            self._on_silence_scroll_changed
        )
        layout.addWidget(self.silence_scroll)

        # 播放控制放在波形组件下方，进度条从左到右铺满
        play_row = QHBoxLayout()
        play_row.setSpacing(8)
        self.silence_play_btn = PushButton(
            self.tr("播放"), page, FIF.PLAY
        )
        self.silence_play_btn.setFixedWidth(82)
        self.silence_play_btn.setEnabled(False)
        self.silence_play_btn.setToolTip(
            self.tr("播放当前预览的音频，确认切分处是否正常")
        )
        self.silence_play_btn.clicked.connect(self._toggle_silence_play)
        play_row.addWidget(self.silence_play_btn)
        self.silence_play_slider = Slider(Qt.Horizontal, page)
        self.silence_play_slider.setRange(0, 1000)
        self.silence_play_slider.setEnabled(False)
        self.silence_play_slider.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        self.silence_play_slider.valueChanged.connect(
            self._on_silence_play_slider_changed
        )
        play_row.addWidget(self.silence_play_slider, 1)
        self.silence_play_time = CaptionLabel(
            "00:00.0 / 00:00.0", page
        )
        self.silence_play_time.setStyleSheet(
            "color: rgba(128,128,128,0.95);"
        )
        self.silence_play_time.setAlignment(
            Qt.AlignRight | Qt.AlignVCenter
        )
        self.silence_play_time.setFixedWidth(112)
        play_row.addWidget(self.silence_play_time)
        layout.addLayout(play_row)

        row3 = QHBoxLayout()
        row3.setSpacing(8)
        self.silence_stats = CaptionLabel("", page)
        self.silence_stats.setStyleSheet(
            "color: rgba(128,128,128,0.95);"
        )
        self.silence_stats.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Preferred
        )
        self.review_bar = QWidget(page)
        review = QHBoxLayout(self.review_bar)
        review.setSpacing(4)
        review.setContentsMargins(0, 0, 0, 0)
        self.review_prev = ToolButton(FIF.LEFT_ARROW, self.review_bar)
        self.review_prev.setToolTip(self.tr("上一个切点"))
        self.review_prev.clicked.connect(lambda: self._move_review(-1))
        self.review_count = CaptionLabel("", self.review_bar)
        self.review_count.setAlignment(Qt.AlignCenter)
        self.review_count.setMinimumWidth(46)
        self.review_next = ToolButton(FIF.RIGHT_ARROW, self.review_bar)
        self.review_next.setToolTip(self.tr("下一个切点"))
        self.review_next.clicked.connect(lambda: self._move_review(1))
        self.review_listen = PushButton(self.tr("试听"), self.review_bar)
        self.review_listen.setToolTip(self.tr("试听当前切点前后各 1 秒"))
        self.review_listen.clicked.connect(self._listen_review)
        self.review_loop = CheckBox(self.tr("循环"), self.review_bar)
        self.review_loop.setFixedWidth(self.review_loop.sizeHint().width())
        self.review_loop.setToolTip(self.tr("循环试听当前切点，点击停止或按空格退出"))
        self.review_keep = PushButton(self.tr("保留停顿"), self.review_bar)
        self.review_keep.setToolTip(self.tr("不剪掉这个停顿，重新生成当前音频的预览"))
        self.review_keep.clicked.connect(lambda: self._edit_review(False))
        self.review_restore = ToolButton(FIF.HISTORY, self.review_bar)
        for button in (self.review_prev, self.review_next, self.review_restore):
            button.setFixedWidth(32)
        self.review_restore.clicked.connect(lambda: self._edit_review(True))
        for control in (self.review_prev, self.review_count, self.review_next,
                        self.review_listen, self.review_loop, self.review_keep,
                        self.review_restore):
            review.addWidget(control)
        self.review_bar.hide()
        row3.addWidget(self.review_bar)
        row3.addWidget(self.silence_stats, 1)

        self.silence_back_btn = PushButton(
            self.tr("返回原音频"), page, FIF.RETURN
        )
        self.silence_back_btn.setToolTip(
            self.tr("回到原音频波形，调整参数后可重新切分")
        )
        self.silence_back_btn.setMinimumWidth(138)
        self.silence_back_btn.setVisible(False)
        self.silence_back_btn.clicked.connect(
            self._on_silence_back_to_original
        )
        row3.addWidget(self.silence_back_btn)

        self.silence_export_result_btn = PushButton(
            self.tr("导出音频"), page, FIF.SAVE
        )
        self.silence_export_result_btn.setToolTip(
            self.tr("导出列表中已切分的音频及各自绑定的字幕（已全部保留的音频不导出）")
        )
        self.silence_export_result_btn.setVisible(False)
        self.silence_export_result_btn.setEnabled(False)
        self.silence_export_result_btn.clicked.connect(
            lambda: self._start_silence("export_audio")
        )
        row3.addWidget(self.silence_export_result_btn)

        self.silence_cut_btn = PrimaryPushButton(
            self.tr("开始切分"), page, FIF.CUT
        )
        self.silence_cut_btn.setToolTip(
            self.tr("按当前切点剪掉静音，生成带 _去气口 后缀的音频并在波形中预览试听")
        )
        self.silence_cut_btn.clicked.connect(
            lambda: self._start_silence("cut")
        )
        layout.addLayout(row3)
        self.silence_cut_btn.setEnabled(False)

        # 参数信号
        self.silence_noise.valueChanged.connect(
            lambda *_: self._schedule_silence_refresh(False)
        )
        self.silence_min.valueChanged.connect(
            lambda *_: self._schedule_silence_refresh(False)
        )
        self.silence_offset_in.valueChanged.connect(
            lambda *_: self._on_silence_offset_changed(self.silence_offset_in)
        )
        self.silence_offset_out.valueChanged.connect(
            lambda *_: self._on_silence_offset_changed(self.silence_offset_out)
        )
        self.silence_lock.toggled.connect(self._on_silence_lock_toggled)
        self.silence_sampling.valueChanged.connect(
            lambda *_: self._schedule_silence_refresh(True)
        )
        self.silence_track.currentIndexChanged.connect(
            lambda *_: self._on_silence_track_changed()
        )
        self.silence_channel.currentIndexChanged.connect(
            lambda *_: self._schedule_silence_refresh(True)
        )

        hint = CaptionLabel(
            self.tr("滚轮缩放 · 拖动平移 · 双击复位。切分后可试听，确认后点击「导出音频」。"), page
        )
        hint.setStyleSheet("color: rgba(128,128,128,0.9);")
        layout.addWidget(hint)
        self._silence_hint = hint
        self.silence_page = page
        self.silence_player = QMediaPlayer(self)
        self.silence_player.setVolume(80)
        self.silence_player.positionChanged.connect(
            self._on_silence_play_position
        )
        self.silence_player.durationChanged.connect(
            self._on_silence_play_duration
        )
        self.silence_player.stateChanged.connect(
            self._on_silence_play_state
        )
        self.silence_player.mediaStatusChanged.connect(
            self._on_silence_media_status
        )
        self.silence_player.error.connect(self._on_silence_play_error)
        self._silence_play_clock = QTimer(self)
        self._silence_play_clock.setTimerType(Qt.PreciseTimer)
        self._silence_play_clock.setInterval(16)
        self._silence_play_clock.timeout.connect(
            self._silence_play_clock_tick
        )
        self._refresh_silence_preset_combo()
        self._sync_silence_zoom_ui()

    def _on_silence_zoom_slider_changed(self, value: int):
        if getattr(self, "_silence_zoom_syncing", False):
            return
        self.silence_preview.set_zoom_level(value)

    def _on_silence_scroll_changed(self, value: int):
        if getattr(self, "_silence_zoom_syncing", False):
            return
        self.silence_preview.set_view_start(float(value))

    def _current_silence_preset_data(self) -> dict:
        return {
            "noise_percent": float(self.silence_noise.value()),
            "min_silence_ms": int(self.silence_min.value()),
            "sampling_ms": int(self.silence_sampling.value()),
            "offset_in_ms": int(self.silence_offset_in.value()),
            "offset_out_ms": int(self.silence_offset_out.value()),
            "lock_offset": bool(self.silence_lock.isChecked()),
        }

    def _refresh_silence_preset_combo(self, select_name: str = ""):
        combo = getattr(self, "silence_preset_combo", None)
        if combo is None:
            return
        self._silence_preset_updating = True
        try:
            combo.blockSignals(True)
            combo.clear()
            for name in self._silence_presets:
                combo.addItem(name, userData=name)
            idx = combo.findData(select_name) if select_name else -1
            if idx < 0:
                idx = combo.findData(combo.currentData() or "")
            if idx >= 0:
                combo.setCurrentIndex(idx)
            else:
                combo.setCurrentIndex(-1)
            combo.blockSignals(False)
        finally:
            self._silence_preset_updating = False

    def _default_silence_preset_name(self) -> str:
        index = 1
        while True:
            name = self.tr("预设 {0}").format(index)
            if name not in self._silence_presets:
                return name
            index += 1

    def _on_save_silence_preset(self):
        current = ""
        combo = getattr(self, "silence_preset_combo", None)
        if combo is not None and combo.currentData():
            current = str(combo.currentData())
        name = current or self._default_silence_preset_name()
        dialog = _PresetNameDialog(
            self.tr("保存参数预设"), name, self.window()
        )
        if not dialog.exec_():
            return
        preset_name = dialog.name()
        if not preset_name:
            return
        self._silence_presets[preset_name] = (
            self._current_silence_preset_data()
        )
        try:
            _save_silence_presets(self._silence_presets)
        except Exception as e:  # noqa: BLE001
            self._warn(self.tr("保存预设失败：{0}").format(e))
            return
        self._refresh_silence_preset_combo(select_name=preset_name)
        InfoBar.success(
            self.tr("已保存预设"),
            self.tr("参数预设「{0}」已保存").format(preset_name),
            duration=INFOBAR_DURATION_SUCCESS,
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_delete_silence_preset(self):
        combo = getattr(self, "silence_preset_combo", None)
        if combo is None or not combo.currentData():
            self._warn(self.tr("请先选择要删除的预设"))
            return
        name = str(combo.currentData())
        box = MessageBox(
            self.tr("删除预设"),
            self.tr("确定删除参数预设「{0}」吗？").format(name),
            self.window(),
        )
        if not box.exec_():
            return
        self._silence_presets.pop(name, None)
        try:
            _save_silence_presets(self._silence_presets)
        except Exception as e:  # noqa: BLE001
            self._warn(self.tr("删除预设失败：{0}").format(e))
            return
        self._refresh_silence_preset_combo()
        InfoBar.success(
            self.tr("已删除预设"),
            self.tr("参数预设「{0}」已删除").format(name),
            duration=INFOBAR_DURATION_SUCCESS,
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_silence_preset_selected(self, index: int):
        if getattr(self, "_silence_preset_updating", False):
            return
        combo = self.silence_preset_combo
        name = str(combo.itemData(index) or "") if index >= 0 else ""
        data = self._silence_presets.get(name)
        if not data:
            return
        widgets = (
            self.silence_noise,
            self.silence_min,
            self.silence_sampling,
            self.silence_offset_in,
            self.silence_offset_out,
            self.silence_lock,
        )
        previous = [w.blockSignals(True) for w in widgets]
        self._silence_updating = True
        try:
            try:
                self.silence_noise.setValue(
                    float(data.get("noise_percent", 1.0))
                )
            except (TypeError, ValueError):
                self.silence_noise.setValue(1.0)
            try:
                self.silence_min.setValue(
                    int(data.get("min_silence_ms", 1000))
                )
            except (TypeError, ValueError):
                self.silence_min.setValue(1000)
            try:
                self.silence_sampling.setValue(
                    int(data.get("sampling_ms", 50))
                )
            except (TypeError, ValueError):
                self.silence_sampling.setValue(50)
            lock = bool(data.get("lock_offset", False))
            self.silence_lock.setChecked(lock)
            self.silence_offset_out.setEnabled(not lock)
            try:
                self.silence_offset_in.setValue(
                    int(data.get("offset_in_ms", 0))
                )
            except (TypeError, ValueError):
                self.silence_offset_in.setValue(0)
            try:
                self.silence_offset_out.setValue(
                    int(data.get("offset_out_ms", 0))
                )
            except (TypeError, ValueError):
                self.silence_offset_out.setValue(0)
        finally:
            self._silence_updating = False
            for widget, blocked in zip(widgets, previous):
                widget.blockSignals(blocked)
        self._schedule_silence_refresh(True)

    # ---- 字幕选择 ----
    def _choose_silence_subtitle(self):
        src = self._current_silence_source()
        start_dir = str(Path(src).parent) if src else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("选择字幕文件"),
            start_dir,
            self.tr("字幕文件 (*.srt *.ass *.ssa *.vtt)"),
        )
        if not path:
            return
        if not src:
            return
        self._silence_subtitles[src] = path
        self._update_silence_subtitle_ui()

    def _clear_silence_subtitle(self):
        self._silence_subtitles.pop(self._current_silence_source(), None)
        self._update_silence_subtitle_ui()

    def _update_silence_subtitle_ui(self):
        if not hasattr(self, "silence_sub_label"):
            return
        src = self._current_silence_source()
        self.silence_sub_btn.setEnabled(bool(src))
        path = self._silence_subtitles.get(src, "")
        if path and Path(path).is_file():
            name = Path(path).name
            display = self.silence_sub_label.fontMetrics().elidedText(name, Qt.ElideMiddle, 82 if self._compact else 134)
            self.silence_sub_label.setText(display)
            self.silence_sub_label.setToolTip(path)
            self.silence_sub_btn.setText(self.tr("更换字幕"))
            self.silence_sub_clear.setVisible(True)
        else:
            self._silence_subtitles.pop(src, None)
            self.silence_sub_label.setText(self.tr("未选择"))
            self.silence_sub_label.setToolTip("")
            self.silence_sub_btn.setText(self.tr("选择字幕"))
            self.silence_sub_clear.setVisible(False)

    # ---- 切分结果与播放 ----
    def _refresh_review(self):
        result = self._silence_result or {}
        gaps = result.get("gaps", [])
        preserved = self._preserved_gaps.get(self._current_silence_source(), [])
        self.review_bar.setVisible(bool(gaps or preserved))
        self.silence_stats.setVisible(not self._compact or not gaps)
        self.review_restore.setEnabled(bool(preserved))
        self.review_restore.setToolTip(self.tr("恢复上次保留的停顿（共 {0} 处）").format(len(preserved)))
        for widget in (self.review_prev, self.review_next, self.review_listen,
                       self.review_loop, self.review_keep):
            widget.setVisible(bool(gaps))
        if not gaps:
            self.review_count.setText(self.tr("恢复切点"))
            self.review_count.setToolTip("")
            return
        self._review_index = min(self._review_index, len(gaps) - 1)
        self.review_prev.setEnabled(len(gaps) > 1)
        self.review_next.setEnabled(len(gaps) > 1)
        self.review_count.setText(f"{self._review_index + 1}/{len(gaps)}")
        start, end = gaps[self._review_index]
        tip = self.tr("原音频停顿：{0} – {1}").format(_fmt_clock(start), _fmt_clock(end))
        self.review_count.setToolTip(tip)
        self.review_keep.setToolTip(tip + self.tr("，保留并重新切分当前音频"))
        self.silence_preview.select_splice(self._review_index)

    def _move_review(self, step):
        if not self._silence_result:
            return
        points = self._silence_result["splice_points"]
        listening = self._review_range is not None
        self._review_index = (self._review_index + step) % len(points)
        self._refresh_review()
        if listening:
            self._start_review()
        else:
            self._seek_review(points[self._review_index])

    def _seek_review(self, position):
        self._silence_seek_guard_until = time.monotonic() + 0.05
        self.silence_player.setPosition(position)
        self._apply_silence_play_position(position, follow=True)

    def _end_review(self):
        self._review_range = None
        self.review_listen.setText(self.tr("试听"))

    def _listen_review(self):
        if self._review_range is not None:
            self._end_review()
            self._silence_play_want_playing = False
            self.silence_player.pause()
        else:
            self._start_review()

    def _start_review(self):
        if not self._silence_result or not self.isVisible():
            return
        point = self._silence_result["splice_points"][self._review_index]
        start = max(0, point - 1000)
        end = min(self._silence_play_duration, point + 1000)
        self._review_range = (start, end)
        self.review_listen.setText(self.tr("停止"))
        self._seek_review(start)
        self._silence_play_want_playing = True
        self.silence_player.play()
        self._silence_play_clock.start()

    def _edit_review(self, restore):
        if self.worker is not None or self._silence_analysis is None:
            return
        src = self._current_silence_source()
        if src != self._silence_analysis.path:
            return
        if restore:
            if not self._preserved_gaps.get(src):
                return
            gap = self._preserved_gaps[src].pop()
            if not self._preserved_gaps[src]:
                del self._preserved_gaps[src]
        elif self._silence_result:
            gap = self._silence_result["gaps"][self._review_index]
            self._preserved_gaps.setdefault(src, []).append(gap)
        else:
            return
        self._discard_silence_result(src)
        self._apply_silence_gaps(self._silence_analysis)
        if self._silence_gaps:
            if restore and gap in self._silence_gaps:
                self._review_index = self._silence_gaps.index(gap)
            self._start_silence("review")
        else:
            self.silence_files.set_status(src, self.tr("已全部保留"))

    def _discard_silence_result(self, src):
        result = self._silence_results.pop(src, None)
        if not result:
            return
        if result is self._silence_result:
            self._leave_silence_result_view()
        path = Path(result["output_path"])
        try:
            path.unlink(missing_ok=True)
        except OSError:
            # 播放器可能仍占用，退出时统一重试。
            return
        if str(path) in self._silence_preview_files:
            self._silence_preview_files.remove(str(path))

    def _cleanup_silence_previews(self):
        for path in list(getattr(self, "_silence_preview_files", [])):
            try:
                _safe_unlink(path)
            except Exception:
                pass
        if hasattr(self, "_silence_preview_files"):
            self._silence_preview_files.clear()

    def _leave_silence_result_view(self):
        if not hasattr(self, "silence_back_btn"):
            return
        if self._silence_result is None and not self.silence_preview.is_result_mode():
            return
        self._silence_result = None
        self._stop_silence_playback(clear_media=True)
        self.review_bar.hide()
        self.silence_back_btn.setVisible(False)
        self.silence_export_result_btn.setVisible(False)
        self.silence_export_result_btn.setEnabled(False)
        self.silence_cut_btn.setText(self.tr("开始切分"))

    def _on_silence_back_to_original(self):
        if self._silence_analysis is None:
            return
        self._discard_silence_result(self._current_silence_source())
        self._apply_silence_gaps(self._silence_analysis)
        self.status_label.setText(self.tr("原音频"))

    def _on_silence_cut_done(self, payload):
        if not payload or not hasattr(self, "silence_preview"):
            return
        src = str(payload.get("src") or "")
        self._silence_results[src] = payload
        analysis = payload["source_analysis"]
        self._review_params[src] = {
            "audio_track": analysis.audio_track_index,
            "channel": analysis.channel_index,
        }
        preview_path = str(payload.get("output_path") or "")
        if preview_path and preview_path not in self._silence_preview_files:
            self._silence_preview_files.append(preview_path)
        if src != self._current_silence_source():
            return
        self._silence_analysis = payload["source_analysis"]
        self._silence_streams = payload["streams"]
        self._populate_silence_controls(self._silence_streams, self._silence_analysis)
        self._silence_gaps = payload["gaps"]
        self._silence_result = payload
        self.status_label.setText(self.tr("切分完成，试听后可导出音频"))
        self.silence_preview.set_result(
            payload.get("result_analysis"),
            payload.get("splice_points", []),
        )
        self._refresh_review()
        self.silence_back_btn.setVisible(True)
        self.silence_export_result_btn.setVisible(True)
        self.silence_cut_btn.setText(self.tr("重新切分"))
        result_duration = int(payload.get("result_duration_ms", 0))
        points = len(payload.get("splice_points", []) or [])
        self.silence_stats.setText(
            self.tr("切分完成：{0} · {1} 个切点").format(
                _fmt_clock(result_duration), points
            )
        )
        self._load_silence_media(
            str(payload.get("output_path") or ""), result_duration
        )
        self._update_silence_buttons()

    def _ensure_silence_media(self, path, duration_ms, force: bool = False):
        if not hasattr(self, "silence_player"):
            return
        path = str(path or "")
        if not path or not Path(path).is_file():
            return
        if (
            not force
            and self._silence_play_source == path
            and self.silence_player.mediaStatus() != QMediaPlayer.NoMedia
        ):
            if duration_ms and int(duration_ms) != self._silence_play_duration:
                self._silence_play_duration = int(duration_ms)
                self._sync_silence_play_range()
            return
        self._load_silence_media(path, duration_ms)

    def _load_silence_media(self, path, duration_ms):
        if not hasattr(self, "silence_player"):
            return
        path = str(path or "")
        if not path or not Path(path).is_file():
            return
        self._stop_silence_playback(clear_media=False)
        self._silence_play_source = path
        self._silence_play_duration = max(1, int(duration_ms or 0))
        self._silence_play_error_shown = False
        self._sync_silence_play_range()
        self.silence_player.setMedia(
            QMediaContent(QUrl.fromLocalFile(path))
        )
        self.silence_play_btn.setEnabled(True)
        self.silence_play_slider.setEnabled(True)

    def _sync_silence_play_range(self):
        if not hasattr(self, "silence_play_slider"):
            return
        dur = max(1, int(self._silence_play_duration or 0))
        self._silence_play_syncing = True
        try:
            self.silence_play_slider.setRange(0, dur)
            self.silence_play_slider.setValue(0)
        finally:
            self._silence_play_syncing = False
        self.silence_play_time.setText(
            f"{_fmt_short(0)} / {_fmt_short(dur)}"
        )
        self.silence_preview.set_play_position(0)

    def _stop_silence_playback(self, clear_media: bool = False):
        if not hasattr(self, "silence_player"):
            return
        self._end_review()
        self._silence_play_want_playing = False
        clock = getattr(self, "_silence_play_clock", None)
        if clock is not None:
            clock.stop()
        try:
            self.silence_player.stop()
        except Exception:
            pass
        self._update_silence_play_button(QMediaPlayer.StoppedState)
        if clear_media:
            try:
                self.silence_player.setMedia(QMediaContent())
            except Exception:
                pass
            self._silence_play_source = ""
            self._silence_play_duration = 0
            if hasattr(self, "silence_play_slider"):
                self._silence_play_syncing = True
                try:
                    self.silence_play_slider.setRange(0, 1000)
                    self.silence_play_slider.setValue(0)
                finally:
                    self._silence_play_syncing = False
                self.silence_play_time.setText(
                    "00:00.0 / 00:00.0"
                )
                self.silence_play_btn.setEnabled(False)
                self.silence_play_slider.setEnabled(False)
            if hasattr(self, "silence_preview"):
                self.silence_preview.set_play_position(None)

    def _update_silence_play_button(self, state):
        if not hasattr(self, "silence_play_btn"):
            return
        playing = state == QMediaPlayer.PlayingState
        self.silence_play_btn.setText(
            self.tr("暂停") if playing else self.tr("播放")
        )
        try:
            self.silence_play_btn.setIcon(
                FIF.PAUSE if playing else FIF.PLAY
            )
        except Exception:
            pass

    def _apply_silence_play_position(
        self, position, follow: bool = False
    ):
        if not hasattr(self, "silence_play_slider"):
            return
        position = max(0, int(position or 0))
        self._silence_play_syncing = True
        try:
            self.silence_play_slider.setValue(
                min(position, self.silence_play_slider.maximum())
            )
        finally:
            self._silence_play_syncing = False
        dur = max(
            1,
            self._silence_play_duration
            or int(self.silence_player.duration() or 0),
        )
        self.silence_play_time.setText(
            f"{_fmt_short(position)} / {_fmt_short(dur)}"
        )
        self.silence_preview.set_play_position(position, follow=follow)

    def _silence_play_clock_tick(self):
        """按帧轮询播放器位置，让进度条和播放头实时平滑滚动。"""
        if not hasattr(self, "silence_player"):
            return
        if self.silence_player.state() != QMediaPlayer.PlayingState:
            if not self._silence_play_want_playing:
                self._silence_play_clock.stop()
            return
        if time.monotonic() < self._silence_seek_guard_until:
            return
        position = self.silence_player.position()
        if self._review_range and position >= self._review_range[1]:
            if self.review_loop.isChecked():
                self._seek_review(self._review_range[0])
            else:
                self._listen_review()
            return
        self._apply_silence_play_position(position, follow=True)

    def _toggle_silence_play(self):
        self._end_review()
        if not hasattr(self, "silence_player") or not self._silence_play_source:
            return
        state = self.silence_player.state()
        if state == QMediaPlayer.PlayingState or self._silence_play_want_playing:
            self._silence_play_want_playing = False
            self._silence_play_clock.stop()
            if state == QMediaPlayer.PlayingState:
                self.silence_player.pause()
            else:
                try:
                    self.silence_player.pause()
                except Exception:
                    pass
            self._update_silence_play_button(QMediaPlayer.PausedState)
            return
        if (
            state == QMediaPlayer.StoppedState
            and self.silence_play_slider.value()
            >= self.silence_play_slider.maximum() - 20
        ):
            self.silence_play_slider.setValue(0)
            self.silence_preview.set_play_position(0)
        self._silence_play_want_playing = True
        self.silence_player.play()
        self._update_silence_play_button(QMediaPlayer.PlayingState)
        self._silence_play_clock.start()

    def _on_silence_play_state(self, state):
        clock = getattr(self, "_silence_play_clock", None)
        if state == QMediaPlayer.PlayingState:
            self._silence_play_want_playing = True
            if clock is not None and not clock.isActive():
                clock.start()
            self._update_silence_play_button(state)
            return
        if state == QMediaPlayer.PausedState:
            if clock is not None:
                clock.stop()
            self._update_silence_play_button(state)
            return
        # StoppedState：媒体还在加载时用户已经点了播放，不要被瞬时状态覆盖
        if (
            self._silence_play_want_playing
            and self.silence_player.mediaStatus()
            in (
                QMediaPlayer.LoadingMedia,
                QMediaPlayer.LoadedMedia,
                QMediaPlayer.BufferedMedia,
            )
        ):
            self._update_silence_play_button(QMediaPlayer.PlayingState)
            return
        if clock is not None:
            clock.stop()
        self._silence_play_want_playing = False
        self._update_silence_play_button(state)

    def _on_silence_play_position(self, position):
        if not hasattr(self, "silence_play_slider"):
            return
        if self._silence_play_syncing:
            return
        if time.monotonic() < self._silence_seek_guard_until:
            return
        self._apply_silence_play_position(
            position,
            follow=self.silence_player.state() == QMediaPlayer.PlayingState,
        )

    def _on_silence_play_duration(self, duration):
        if not hasattr(self, "silence_play_slider"):
            return
        if not duration or duration <= 0:
            return
        duration = int(duration)
        self._silence_play_duration = duration
        current = self.silence_play_slider.value()
        self._silence_play_syncing = True
        try:
            self.silence_play_slider.setRange(0, duration)
            self.silence_play_slider.setValue(min(current, duration))
        finally:
            self._silence_play_syncing = False
        self.silence_play_time.setText(
            f"{_fmt_short(self.silence_play_slider.value())} / "
            f"{_fmt_short(duration)}"
        )

    def _on_silence_play_slider_changed(self, value):
        if self._silence_play_syncing:
            return
        self._end_review()
        value = int(value)
        self._silence_seek_guard_until = time.monotonic() + 0.15
        if hasattr(self, "silence_player"):
            self.silence_player.setPosition(value)
        dur = max(1, self._silence_play_duration or 0)
        self.silence_play_time.setText(
            f"{_fmt_short(value)} / {_fmt_short(dur)}"
        )
        self.silence_preview.set_play_position(value)

    def _on_silence_media_status(self, status):
        if status == QMediaPlayer.EndOfMedia:
            if self._review_range and self.review_loop.isChecked():
                QTimer.singleShot(0, self._resume_review_at_end)
                return
            self._end_review()
            self._silence_play_want_playing = False
            clock = getattr(self, "_silence_play_clock", None)
            if clock is not None:
                clock.stop()
            self._update_silence_play_button(QMediaPlayer.StoppedState)
            self._apply_silence_play_position(
                self._silence_play_duration, follow=False
            )
        elif status in (
            QMediaPlayer.LoadedMedia,
            QMediaPlayer.BufferedMedia,
        ):
            if (
                self._silence_play_want_playing
                and self.silence_player.state() != QMediaPlayer.PlayingState
            ):
                self.silence_player.play()
                self._update_silence_play_button(QMediaPlayer.PlayingState)
                clock = getattr(self, "_silence_play_clock", None)
                if clock is not None:
                    clock.start()
        elif status == QMediaPlayer.InvalidMedia:
            self._on_silence_play_error()

    def _resume_review_at_end(self):
        if self._review_range and self.isVisible():
            self._start_review()

    def _on_silence_play_error(self, *args):
        self._end_review()
        self._silence_play_want_playing = False
        clock = getattr(self, "_silence_play_clock", None)
        if clock is not None:
            clock.stop()
        self._update_silence_play_button(QMediaPlayer.StoppedState)
        if getattr(self, "_silence_play_error_shown", False):
            return
        self._silence_play_error_shown = True
        detail = ""
        try:
            detail = self.silence_player.errorString()
        except Exception:
            pass
        self._warn(
            self.tr("音频播放失败：{0}").format(
                detail or self.tr("当前音频格式无法预览播放")
            )
        )

    def _sync_silence_zoom_ui(self):
        if not hasattr(self, "silence_zoom_slider"):
            return
        preview = self.silence_preview
        has_data = preview._analysis is not None
        for widget in (
            self.silence_zoom_out,
            self.silence_zoom_in,
            self.silence_zoom_slider,
            self.silence_zoom_fit,
        ):
            widget.setEnabled(has_data)
        self._silence_zoom_syncing = True
        try:
            self.silence_zoom_slider.setValue(preview.zoom_level())
        finally:
            self._silence_zoom_syncing = False
        if not has_data:
            self.silence_zoom_label.setText("")
            if hasattr(self, "silence_scroll"):
                self.silence_scroll.blockSignals(True)
                self.silence_scroll.setRange(0, 0)
                self.silence_scroll.setValue(0)
                self.silence_scroll.setEnabled(False)
                self.silence_scroll.blockSignals(False)
            return
        start, end = preview.visible_range()
        span = max(1.0, end - start)
        duration = preview._duration()
        if hasattr(self, "silence_scroll"):
            self._silence_zoom_syncing = True
            try:
                self.silence_scroll.blockSignals(True)
                max_scroll = max(0, int(round(duration - span)))
                self.silence_scroll.setRange(0, max_scroll)
                self.silence_scroll.setPageStep(max(1, int(round(span))))
                self.silence_scroll.setSingleStep(
                    max(1, int(round(span / 20.0)))
                )
                self.silence_scroll.setValue(int(round(start)))
                self.silence_scroll.setEnabled(True)
                self.silence_scroll.blockSignals(False)
            finally:
                self._silence_zoom_syncing = False
        zoom = preview.zoom_factor()
        if zoom <= 1.001:
            self.silence_zoom_label.setText(
                self.tr("全览 {0} – {1}").format(
                    _fmt_clock(int(start)), _fmt_clock(int(end))
                )
            )
        else:
            self.silence_zoom_label.setText(
                self.tr("{0:.1f}×  {1} – {2}").format(
                    zoom, _fmt_clock(int(start)), _fmt_clock(int(end))
                )
            )

    def _silence_params(self) -> dict:
        return {
            "noise_percent": float(self.silence_noise.value()),
            "min_silence_ms": int(self.silence_min.value()),
            "sampling_ms": int(self.silence_sampling.value()),
            "offset_in_ms": int(self.silence_offset_in.value()),
            "offset_out_ms": int(self.silence_offset_out.value()),
            "audio_track": int(self.silence_track.currentData() or 0),
            "channel": int(self.silence_channel.currentData() or 0),
        }

    def _on_silence_lock_toggled(self, checked: bool):
        self.silence_offset_out.setDisabled(bool(checked))
        if not checked:
            return
        self._silence_updating = True
        try:
            self.silence_offset_out.setValue(self.silence_offset_in.value())
        finally:
            self._silence_updating = False
        self._schedule_silence_refresh(False)

    def _on_silence_offset_changed(self, widget):
        if self._silence_updating:
            return
        if self.silence_lock.isChecked():
            self._silence_updating = True
            try:
                if widget is self.silence_offset_in:
                    self.silence_offset_out.setValue(widget.value())
                else:
                    self.silence_offset_in.setValue(widget.value())
            finally:
                self._silence_updating = False
        self._schedule_silence_refresh(False)

    def _on_silence_track_changed(self):
        if self._silence_updating:
            return
        # 换音轨后声道数可能变化：先重置到声道 1，分析返回后再刷新声道列表
        self._silence_updating = True
        try:
            self.silence_channel.blockSignals(True)
            self.silence_channel.clear()
            self.silence_channel.addItem(self.tr("声道 1"), userData=0)
            self.silence_channel.setCurrentIndex(0)
            self.silence_channel.blockSignals(False)
        finally:
            self._silence_updating = False
        self._schedule_silence_refresh(True)

    def _on_silence_files_changed(self):
        remaining = set(self.silence_files.files)
        self._all_preserved.intersection_update(remaining)
        for mapping in (self._silence_subtitles, self._preserved_gaps, self._review_params):
            for src in mapping.keys() - remaining:
                del mapping[src]
        for src in self._silence_results.keys() - remaining:
            self._discard_silence_result(src)
        for key in list(self._silence_cache):
            if key[0] not in remaining:
                del self._silence_cache[key]
        self._update_silence_subtitle_ui()
        self._leave_silence_result_view()
        self._silence_need_full = True
        self._silence_pending_full = False
        self._cancel_silence_analysis()
        self._schedule_silence_refresh(True, immediate=True)

    def _on_silence_selection_changed(self, src: str):
        self._update_silence_subtitle_ui()
        self._leave_silence_result_view()
        self._silence_need_full = True
        self._silence_pending_full = False
        self._cancel_silence_analysis()
        self._schedule_silence_refresh(True, immediate=True)

    def _cancel_silence_analysis(self):
        if self._silence_token is not None:
            self._silence_token.cancel()
            self._silence_token = None

    def _schedule_silence_refresh(self, full: bool = False, immediate: bool = False):
        if not hasattr(self, "silence_page") or self.silence_page is None:
            return
        if full:
            self._silence_need_full = True
        if self._current_mode() != "silence":
            return
        self._review_index = 0
        self._silence_gaps = []
        self.review_bar.hide()
        self.silence_stats.show()
        self.silence_cut_btn.setEnabled(False)
        if immediate:
            self._silence_timer.stop()
            result = self._silence_results.get(self._current_silence_source())
            if result:
                self._on_silence_cut_done(result)
            else:
                self._run_silence_refresh()
        else:
            # 参数对整批音频生效。立即撤销旧结果，避免防抖期间仍可导出。
            self._leave_silence_result_view()
            for src in list(self._silence_results):
                self._discard_silence_result(src)
            self._review_params.clear()
            self._all_preserved.clear()
            if self._preserved_gaps:
                self._preserved_gaps.clear()
                InfoBar.info(self.tr("参数已变更"), self.tr("已重置各音频保留的停顿"),
                             duration=2500, position=InfoBarPosition.TOP, parent=self)
            self._silence_timer.start()

    def _current_silence_source(self) -> str:
        src = self.silence_files.current_source()
        if not src and self.silence_files.files:
            src = self.silence_files.files[0]
        return src or ""

    def _run_silence_refresh(self):
        if not hasattr(self, "silence_page") or self.silence_page is None:
            return
        if self._current_mode() != "silence":
            return
        src = self._current_silence_source()
        need_full = self._silence_need_full
        self._silence_need_full = False
        if not src:
            self._cancel_silence_analysis()
            self._leave_silence_result_view()
            self._stop_silence_playback(clear_media=True)
            self._silence_analysis = None
            self._silence_streams = []
            self._silence_gaps = []
            self._silence_info = None
            self.silence_preview.set_message(
                self.tr("添加音频后自动显示音频波形与静音切点")
            )
            self.silence_stats.setText("")
            self._update_silence_buttons()
            return

        params = self._silence_params()
        params.update(self._review_params.get(src, {}))
        key = (
            src,
            params["sampling_ms"],
            params["audio_track"],
            params["channel"],
        )
        if need_full:
            cached = self._silence_cache.get(key)
            if cached is not None:
                self._cancel_silence_analysis()
                self._silence_pending_full = False
                analysis, streams = cached
                self._silence_analysis = analysis
                self._silence_streams = streams
                self._populate_silence_controls(streams, analysis)
                self._apply_silence_gaps(analysis)
                return
            cur = self._silence_analysis
            if cur is not None and (
                cur.path == src
                and cur.sampling_ms == params["sampling_ms"]
                and cur.audio_track_index == params["audio_track"]
                and cur.channel_index == params["channel"]
            ):
                self._apply_silence_gaps(cur)
                return
            if self._silence_thread is not None and self._silence_thread.isRunning():
                if self._silence_running_key == key and self._silence_token is not None:
                    return
                self._silence_pending_full = True
                self._cancel_silence_analysis()
                return
            self._start_silence_analysis(src, params)
            return

        cur = self._silence_analysis
        if cur is not None and cur.path == src:
            self._apply_silence_gaps(cur)
        else:
            self._silence_need_full = True
            self._run_silence_refresh()

    def _start_silence_analysis(self, src: str, params: dict):
        if self._silence_thread is not None and self._silence_thread.isRunning():
            self._silence_pending_full = True
            self._cancel_silence_analysis()
            return
        self._cancel_silence_analysis()
        token = CancelToken()
        self._silence_token = token
        key = (
            src,
            params["sampling_ms"],
            params["audio_track"],
            params["channel"],
        )
        self._leave_silence_result_view()
        self._stop_silence_playback(clear_media=True)
        self.silence_preview.set_message(self.tr("正在分析音频…"))
        self.silence_stats.setText(self.tr("正在分析音频…"))
        self._update_silence_buttons()
        thread = _SilenceAnalyzeThread(
            src,
            params["sampling_ms"],
            params["audio_track"],
            params["channel"],
            token,
        )
        thread.done.connect(
            lambda analysis, error, streams, info, p=src, t=token, k=key: (
                self._on_silence_analyzed(analysis, error, streams, info, p, t, k)
            )
        )
        self._silence_thread = thread
        self._silence_running_key = key
        if self._current_mode() == "silence":
            self.status_label.setText(self.tr("正在分析音频…"))
        thread.start()

    def _on_silence_analyzed(
        self, analysis, error: str, streams, info, path: str, token, key
    ):
        self._silence_thread = None
        self._silence_running_key = None
        is_current = token is self._silence_token and token is not None
        if is_current:
            self._silence_token = None
        if self._silence_pending_full:
            self._silence_pending_full = False
            self._silence_need_full = True
            QTimer.singleShot(0, self._run_silence_refresh)
            return
        if not is_current:
            return
        if self._current_mode() == "silence":
            self.status_label.setText(self.tr("就绪"))
        if path != self._current_silence_source():
            return
        if error or analysis is None:
            self._silence_analysis = None
            self._silence_streams = []
            self._silence_gaps = []
            self.silence_preview.set_message(
                self.tr("分析失败：{0}").format(error or "未知错误")
            )
            self.silence_stats.setText("")
            self._update_silence_buttons()
            return
        self._silence_cache[key] = (analysis, streams)
        self._silence_analysis = analysis
        self._silence_streams = list(streams or [])
        self._silence_info = info
        self._populate_silence_controls(self._silence_streams, analysis)
        self._apply_silence_gaps(analysis)

    def _populate_silence_controls(self, streams, analysis):
        self._silence_updating = True
        try:
            self.silence_track.blockSignals(True)
            self.silence_track.clear()
            for stream in streams:
                label = self.tr("音轨 {0}").format(stream.ordinal + 1)
                lang = stream.language_label
                if lang and lang != "未标注语言":
                    label += f" · {lang}"
                if stream.codec:
                    label += f" · {stream.codec}"
                if stream.channels:
                    label += self.tr(" · {0} 声道").format(stream.channels)
                self.silence_track.addItem(label, userData=stream.ordinal)
            if not streams:
                self.silence_track.addItem(self.tr("音轨 1"), userData=0)
            idx = self.silence_track.findData(analysis.audio_track_index)
            self.silence_track.setCurrentIndex(idx if idx >= 0 else 0)
            self.silence_track.blockSignals(False)
            self._fit_track_text()

            channel_count = 1
            for stream in streams:
                if stream.ordinal == analysis.audio_track_index:
                    channel_count = max(1, int(stream.channels or 1))
                    break
            self.silence_channel.blockSignals(True)
            self.silence_channel.clear()
            for i in range(channel_count):
                self.silence_channel.addItem(
                    self.tr("声道 {0}").format(i + 1), userData=i
                )
            cidx = self.silence_channel.findData(analysis.channel_index)
            self.silence_channel.setCurrentIndex(cidx if cidx >= 0 else 0)
            self.silence_channel.blockSignals(False)
        finally:
            self._silence_updating = False

    def _apply_silence_gaps(self, analysis):
        self._leave_silence_result_view()
        params = self._silence_params()
        gaps = effective_silence_gaps(analysis, params, self._preserved_gaps.get(analysis.path, ()))
        self._silence_gaps = gaps
        if not gaps and self._preserved_gaps.get(analysis.path):
            self._all_preserved.add(analysis.path)
        else:
            self._all_preserved.discard(analysis.path)
        self._refresh_review()
        self.silence_preview.set_data(
            analysis, gaps, params["noise_percent"]
        )
        if self._silence_result is None:
            self._ensure_silence_media(
                analysis.path, analysis.duration_ms
            )
        if gaps:
            cut_ms = sum(e - s for s, e in gaps)
            keeps = keep_segments(analysis.duration_ms, gaps)
            keep_ms = sum(e - s for s, e in keeps)
            self.silence_stats.setText(
                self.tr("检测到 {0} 段静音：剪掉 {1}，保留 {2}").format(
                    len(gaps), _fmt_clock(cut_ms), _fmt_clock(keep_ms)
                )
            )
        else:
            if analysis.path in self._all_preserved:
                self.status_label.setText(self.tr("无切点，当前音频不导出"))
            self.silence_stats.setText(
                self.tr("已保留全部停顿，无切点") if self._preserved_gaps.get(analysis.path)
                else self.tr("未检测到符合当前参数的静音")
            )
        self._update_silence_buttons()

    def _update_silence_buttons(self):
        if not hasattr(self, "silence_cut_btn"):
            return
        busy = self.worker is not None and self.worker.isRunning()
        ready = bool(self._silence_gaps) and bool(self.silence_files.files) and not busy
        self.silence_cut_btn.setEnabled(ready)
        if hasattr(self, "silence_back_btn"):
            self.silence_back_btn.setVisible(
                bool(self._silence_result) and not busy
            )
        if hasattr(self, "silence_export_result_btn"):
            has_result = bool(self._silence_result) and not busy
            self.silence_export_result_btn.setVisible(has_result)
            self.silence_export_result_btn.setEnabled(has_result)
        if hasattr(self, "silence_play_btn"):
            has_media = (
                bool(self._silence_play_source)
                and Path(self._silence_play_source).is_file()
                and not busy
            )
            self.silence_play_btn.setEnabled(has_media)
            self.silence_play_slider.setEnabled(has_media)

    def _start_silence(self, action: str):
        if self.worker is not None and self.worker.isRunning():
            return
        if not self.silence_files.files:
            self._warn(self.tr("请先添加音频文件"))
            return
        if action == "export_audio":
            if not self._silence_result or not self._silence_results:
                self._warn(
                    self.tr("请先点击「开始切分」生成可试听的切分结果")
                )
                return
        elif not self._silence_gaps:
            self._warn(self.tr("当前文件没有检测到静音，请先调整阈值或最短静音"))
            return
        self._silence_action = action
        try:
            self._start()
        finally:
            self._silence_action = ""

    def _on_subtitle_format_changed(self, *args):
        ext = self.subtitle_format.currentData()
        # 输出 VTT / ASS 时默认保留样式；SRT / LRC 默认清理
        self.subtitle_clean.setChecked(ext in (".srt", ".lrc"))

    # ------------------------------------------------------------ 页面切换
    def _on_page_changed(self, index):
        page = self.stack.widget(index)
        if page:
            key = page.objectName().replace("transcode_", "")
            self.segmented.setCurrentItem(key)
            if hasattr(self, "start_btn"):
                self._sync_start_button()
            if key == "silence":
                if hasattr(self, "status_label"):
                    self.status_label.setText(self.tr("就绪"))
                self._silence_need_full = True
                self._schedule_silence_refresh(True, immediate=True)

    def _current_mode(self) -> str:
        if self.silence_only:
            return "silence"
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
                    position=InfoBarPosition.TOP, parent=self,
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

        if mode == "silence":
            files = list(self.silence_files.files)
            if not files:
                self._warn(self.tr("请先添加音频文件"))
                return []
            params = self._silence_params()
            action = self._silence_action or "cut"
            if action == "export_audio":
                jobs = []
                for f in files:
                    result = self._silence_results.get(f)
                    if not result:
                        continue
                    jobs.append({
                        "kind": "silence_export_audio",
                        "src": f,
                        "preview_path": result.get("output_path", ""),
                        "keeps": result.get("keeps", []),
                        "subtitle_file": self._silence_subtitles.get(f, ""),
                        "out_stem": self.silence_files.output_stem(f),
                    })
                if not jobs:
                    self._warn(
                        self.tr("请先点击「开始切分」生成可试听的切分结果")
                    )
                return jobs
            if action == "review":
                files = [self._current_silence_source()]
            else:
                files = [f for f in files if f not in self._all_preserved]
            return [{
                "kind": "silence_cut", "src": f,
                "preserved": tuple(self._preserved_gaps.get(f, ())),
                **params,
                **self._review_params.get(f, {}),
                "analysis": self._silence_analysis,
                "out_stem": self.silence_files.output_stem(f),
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

        if hasattr(self, "start_btn"):
            self.start_btn.setEnabled(False)
        self.cancel_btn.setVisible(True)
        self.progress.setValue(0)
        self.status_label.setText(self.tr("开始处理…"))
        self._notes = []
        if self.silence_only:
            self._end_review()
            if self._silence_play_want_playing:
                self._toggle_silence_play()
            if self._silence_action == "cut":
                self._review_index = 0
                for job in jobs:
                    self._discard_silence_result(job["src"])
        for widget in self._all_file_lists():
            if self.silence_only:
                for job in jobs:
                    widget.set_status(job["src"], self.tr("等待"))
            else:
                widget.reset_status()
            widget.setEnabled(False)
        if hasattr(self, "silence_cut_btn"):
            self.silence_cut_btn.setEnabled(False)

        self._running_mode = self._current_mode()
        if self._current_mode() == "silence" and hasattr(self, "silence_page"):
            self._silence_running_action = self._silence_action or "cut"
            self.silence_page.setEnabled(False)
        self.worker = _RunThread(jobs, self.out_edit.text().strip())
        self.worker.progress.connect(self._on_progress)
        self.worker.file_done.connect(self._on_file_done)
        self.worker.silence_cut_done.connect(self._on_silence_cut_done)
        self.worker.done.connect(self._on_done)
        self.worker.start()

    def _all_file_lists(self):
        widgets = []
        for name in (
            "video_files", "audio_files", "image_files",
            "subtitle_files", "extract_files", "silence_files",
        ):
            widget = getattr(self, name, None)
            if widget is not None:
                widgets.append(widget)
        return widgets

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
        action = getattr(self, "_silence_running_action", "")
        if ok and self._current_mode() == "silence":
            if action in ("cut", "review"):
                status_text = self.tr("已切分")
            elif action == "export_audio":
                status_text = self.tr("已导出")
            else:
                status_text = self.tr("完成")
        else:
            status_text = self.tr("完成") if ok else self.tr("失败")
        for widget in self._all_file_lists():
            widget.set_status(src, status_text)
        if ok and message:
            self._notes.append(message)
            self.status_label.setText(message)

    def _on_done(self, saved: list, errors: list):
        cancelled = self.worker is not None and self.worker.token.cancelled
        action = getattr(self, "_silence_running_action", "")
        self._silence_running_action = ""
        self.cancel_btn.setVisible(False)
        for widget in self._all_file_lists():
            widget.setEnabled(True)

        preview_only = (
            action in ("cut", "review") and self._current_mode() == "silence"
        )
        if saved:
            self.progress.setValue(100)
            if preview_only:
                self.status_label.setText(
                    self.tr("切分完成，试听后可导出音频")
                )
            elif action == "export_audio":
                audio_count = sum(Path(f).suffix.lower() in AUDIO_EXTS for f in saved)
                summary = self.tr("已导出 {0} 个音频、{1} 个字幕").format(
                    audio_count, len(saved) - audio_count
                )
                self.status_label.setText(summary)
                InfoBar.success(self.tr("处理完成"), summary, duration=2500,
                                position=InfoBarPosition.TOP, parent=self)
            else:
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
                    position=InfoBarPosition.TOP,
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
                position=InfoBarPosition.TOP,
                parent=self,
            )

        if errors:
            InfoBar.warning(
                self.tr("部分文件失败"),
                "\n".join(errors[:5]),
                duration=8000,
                position=InfoBarPosition.TOP,
                parent=self,
            )

        if not cancelled:
            run_mode = getattr(self, "_running_mode", "")
            if self.silence_only or run_mode == "silence":
                label = "去气口导出" if action == "export_audio" else "去气口切分"
            elif self.video_only:
                label = "视频压制"
            else:
                label = {
                    "video": "视频转码",
                    "audio": "音频转码",
                    "image": "图片转码",
                    "subtitle": "字幕转换",
                    "extract": "提取音频",
                }.get(run_mode, "转码")
            is_silence_preview = (
                (self.silence_only or run_mode == "silence")
                and action in ("cut", "review")
            )
            if saved and not errors:
                if not is_silence_preview:
                    if action == "export_audio" and (self.silence_only or run_mode == "silence"):
                        audio_count = sum(
                            Path(f).suffix.lower() in AUDIO_EXTS for f in saved
                        )
                        message = f"已导出 {audio_count} 个音频、{len(saved) - audio_count} 个字幕"
                    elif len(saved) == 1:
                        message = f"已生成 {Path(saved[0]).name}"
                    else:
                        message = f"已生成 {len(saved)} 个文件"
                    notify_task(f"{label}完成", message)
            elif errors:
                title = f"{label}部分失败" if saved else f"{label}失败"
                detail = errors[0]
                if len(errors) > 1:
                    detail = f"成功 {len(saved)} 个，失败 {len(errors)} 个：{detail}"
                elif saved:
                    detail = f"成功 {len(saved)} 个，失败 1 个：{detail}"
                notify_task(title, detail, success=False)
            elif not saved:
                notify_task(f"{label}失败", "没有生成文件", success=False)

        self.worker = None
        if hasattr(self, "start_btn"):
            self._sync_start_button()
        if self.silence_page is not None:
            self.silence_page.setEnabled(True)
            if action in ("cut", "review") and not self._silence_result and self._silence_analysis:
                self._apply_silence_gaps(self._silence_analysis)
        self._update_silence_buttons()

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
        files = []
        for name in (
            "video_files", "audio_files", "image_files",
            "extract_files", "silence_files",
        ):
            widget = getattr(self, name, None)
            if widget is not None and widget.files:
                files = widget.files
                break
        if files:
            open_folder(str(Path(files[0]).parent))

    def _warn(self, message: str):
        InfoBar.warning(
            self.tr("提示"), message,
            duration=INFOBAR_DURATION_WARNING,
            position=InfoBarPosition.TOP, parent=self,
        )

    def _current_file_list(self) -> FileListWidget:
        mode = self._current_mode()
        mapping = {}
        for key, name in (
            ("video", "video_files"),
            ("audio", "audio_files"),
            ("image", "image_files"),
            ("extract", "extract_files"),
            ("subtitle", "subtitle_files"),
            ("silence", "silence_files"),
        ):
            widget = getattr(self, name, None)
            if widget is not None:
                mapping[key] = widget
        return mapping[mode]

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
        try:
            self._silence_timer.stop()
        except Exception:
            pass
        if getattr(self, "_silence_token", None) is not None:
            try:
                self._silence_token.cancel()
            except Exception:
                pass
        if getattr(self, "_silence_thread", None) is not None:
            try:
                self._silence_thread.wait(800)
            except Exception:
                pass
        try:
            self._stop_silence_playback(clear_media=True)
            self._cleanup_silence_previews()
        except Exception:
            pass


class SilenceInterface(TranscodeInterface):
    """独立「去气口」页面。"""

    def __init__(self, parent=None):
        super().__init__(parent=parent, silence_only=True)
        self._compact = False
        self.silence_stats.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.silence_track.currentIndexChanged.connect(self._fit_track_text)
        self.title_label.setToolTip(self.desc_label.text())
        self.silence_preset_combo.setToolTip(self._preset_hint.text())
        self.silence_cut_btn.setToolTip(self._silence_hint.text())

    def hideEvent(self, event):
        self._end_review()
        if self._silence_play_want_playing or self.silence_player.state() == QMediaPlayer.PlayingState:
            self._toggle_silence_play()
        super().hideEvent(event)

    def _fit_track_text(self, *_):
        combo = self.silence_track
        if combo.currentIndex() >= 0:
            label = combo.itemText(combo.currentIndex())
            combo.setToolTip(label)
            combo.setText(label.split(" · ")[0] if self._compact else combo.fontMetrics().elidedText(
                label, Qt.ElideRight, combo.maximumWidth() - 46
            ))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        width, height = event.size().width(), event.size().height()
        narrow = width < 880
        short = height < 785
        if narrow != self._compact:
            self._compact = narrow
            self._preset_hint.setVisible(not narrow)
            old, new = self._noise_row, self._preset_row
            if not narrow:
                old, new = new, old
            old.removeItem(self._sub_box)
            new.addLayout(self._sub_box)
            self._track_title.setVisible(not narrow)
            self._channel_title.setVisible(not narrow)
            self.silence_track.setFixedWidth(122 if narrow else 210)
            self._fit_track_text()
            for spin in (self.silence_offset_in, self.silence_offset_out):
                spin.setFixedWidth(94 if narrow else 104)
            if narrow:
                self._sub_box.removeItem(self._sub_name_row)
                self._noise_row.addLayout(self._sub_name_row)
            else:
                self._noise_row.removeItem(self._sub_name_row)
                self._sub_box.addLayout(self._sub_name_row)
            self._update_silence_subtitle_ui()
        self.title_label.setVisible(height >= 680)
        self.desc_label.setVisible(not narrow and height >= 680)
        self._silence_hint.setVisible(not short and not narrow)
        self.silence_stats.setVisible(not narrow or not self._silence_result)
        self.layout().setContentsMargins(12 if narrow else 30, 6 if short else 16,
                                         12 if narrow else 30, 6 if short else 16)
        self.layout().setSpacing(3 if short else 8)
        self.silence_page.layout().setSpacing(3 if short else 8)
        self.silence_files.table.setMinimumHeight(70 if short else 96)
        self.silence_preview.setMinimumHeight(max(64, min(160, height - 480)) if short else 160)

