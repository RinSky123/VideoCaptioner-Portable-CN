"""精准检查字幕（方案 B：文稿 + 列表 + 预览）。

这个模块提供两个东西：

1. ``SubtitleInspectorPage`` —— 主窗口里的独立页面（不是弹窗）。
   左边文稿、中间字幕列表、右边视频预览，底部波形；
   从转录页的「精准检查字幕」入口直接切换进来，带返回按钮。

2. ``FullscreenInspectorDialog`` —— 全屏波形对照弹窗。
   只有波形和按时间排列的字幕块，没有视频、列表、搜索等其它东西。
"""

import hashlib
import json
import math
import os
import pickle
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Optional

try:
    import audioop  # type: ignore
except Exception:  # Python 3.13+ 移除
    audioop = None

from PyQt5.QtCore import (
    QBuffer,
    QEvent,
    QEventLoop,
    QIODevice,
    QItemSelectionModel,
    QObject,
    QPoint,
    QPointF,
    QProcess,
    QRect,
    QRectF,
    QSettings,
    QSize,
    Qt,
    QThread,
    QTimer,
    QUrl,
    pyqtSignal,
)
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QFontMetrics,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
    QTextCursor,
    QTextLayout,
    QTextOption,
)
from PyQt5.QtMultimedia import QAudioFormat, QAudioOutput
from PyQt5.QtWidgets import (
    QAbstractItemDelegate,
    QAbstractItemView,
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidgetItem,
    QPlainTextEdit,
    QScrollArea,
    QScrollBar,
    QShortcut,
    QSizePolicy,
    QSplitter,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    Action,
    BodyLabel,
    CaptionLabel,
    CheckBox,
    ComboBox,
    FluentIcon as FIF,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    MessageBox,
    MessageBoxBase,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    Slider,
    TableItemDelegate,
    TableWidget,
    TitleLabel,
    isDarkTheme,
)
from qfluentwidgets import ListWidget as _FluentListWidget

from videocaptioner.config import CACHE_PATH
from videocaptioner.ui.components.inspector_review import InspectorDraft, issue_rows
from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.entities import SubtitleLayoutEnum
from videocaptioner.core.subtitle.subtitle_extractor import ffmpeg_path
from videocaptioner.core.utils.timeline_align import (
    compute_model_alignment,
    models_available,
)
from videocaptioner.core.utils.semantic_split import (
    MIN_PIECE_WORDS,
    model_available as semantic_split_model_available,
    split_subtitles_by_semantics,
    split_translation_by_weights,
)
from videocaptioner.ui.components.SpinBoxSettingCard import (
    DoubleSpinBoxSettingCard,
    SpinBoxSettingCard,
)
from videocaptioner.core.utils.text_utils import count_words
from videocaptioner.core.utils.platform_words import PlatformWordsScanner
from videocaptioner.core.utils.hallucination import detect_trailing_hallucinations
from videocaptioner.core.utils.video_utils import (
    get_media_duration_ms,
    get_video_fps,
)
from videocaptioner.ui.common.config import cfg


def _screen_frame_interval() -> int:
    """按当前屏幕刷新率算一帧的毫秒数（60Hz→16ms，144Hz→7ms）。"""
    try:
        screen = QApplication.primaryScreen()
        rate = screen.refreshRate() if screen is not None else 0.0
        if not rate or rate <= 0:
            rate = 60.0
        return max(1, int(round(1000.0 / rate)))
    except Exception:
        return 16


def _forward_editor_margin_mouse(editor, event):
    """把落在 QPlainTextEdit 内边距里的鼠标事件映射进文本视口。

    QPlainTextEdit 带 padding 时 viewport 比控件本身小；点到内边距事件会发给
    QPlainTextEdit 本身，冒泡到波形后触发“点到外面，提交并关闭编辑器”。
    转发到 viewport 后光标能正常落位，编辑器不会退出。
    """
    try:
        vp = editor.viewport()
        local = vp.mapFrom(editor, event.pos())
        x = max(0, min(max(0, vp.width() - 1), local.x()))
        y = max(0, min(max(0, vp.height() - 1), local.y()))
        button = event.button()
        if button == Qt.NoButton:
            button = Qt.LeftButton
        buttons = (
            Qt.NoButton
            if event.type() == QEvent.MouseButtonRelease
            else Qt.LeftButton
        )
        forwarded = QMouseEvent(
            event.type(),
            QPointF(x, y),
            button,
            buttons,
            event.modifiers(),
        )
        QApplication.sendEvent(vp, forwarded)
    except Exception:
        pass


def _format_ms(ms: int) -> str:
    """毫秒 -> HH:MM:SS,mmm（与 SRT 一致，方便直接编辑）。"""
    ms = max(0, int(ms))
    total_seconds, milliseconds = divmod(ms, 1000)
    minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def _parse_ms(text: str) -> Optional[int]:
    """解析 HH:MM:SS,mmm / MM:SS.mmm / 纯秒数。解析失败返回 None。"""
    text = (text or "").strip().replace(",", ".")
    if not text:
        return None
    match = re.match(r"^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$", text)
    if match:
        hours = int(match.group(1) or 0)
        minutes = int(match.group(2))
        seconds = float(match.group(3))
        return int((hours * 3600 + minutes * 60 + seconds) * 1000)
    try:
        return int(float(text) * 1000)
    except ValueError:
        return None


def _current_text(seg: ASRDataSeg, layout: SubtitleLayoutEnum) -> str:
    """按当前字幕排布取要显示/叠加的文本。"""
    original = (seg.text or "").strip()
    translated = (seg.translated_text or "").strip()
    if layout == SubtitleLayoutEnum.ONLY_TRANSLATE:
        return translated or original
    if layout == SubtitleLayoutEnum.ORIGINAL_ON_TOP:
        return "\n".join(x for x in (original, translated) if x)
    if layout == SubtitleLayoutEnum.TRANSLATE_ON_TOP:
        return "\n".join(x for x in (translated, original) if x)
    return original


class FlowBar(QWidget):
    """按可用宽度自动换行的工具条容器。

    QVBoxLayout 不支持 heightForWidth，所以这里在 resizeEvent 里自行排版
    并设置固定高度，窗口变窄时控件换行，窗口变宽时恢复一行。
    addStretch 插入的弹性间隔在一行放得下时撑开两侧分组（左侧搜索、
    右侧编辑按钮），放不下时分组整体换行到下一行并靠右。
    """

    def __init__(self, parent=None, h_spacing=6, v_spacing=6, *, center_items=False):
        super().__init__(parent)
        self._center_items = center_items
        self._widgets = []
        self._items = []
        self._h_spacing = int(h_spacing)
        self._v_spacing = int(v_spacing)
        self._in_relayout = False
        self._relayout_pending = False
        self._last_width = 0
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.setMinimumHeight(0)

    def addStretch(self, stretch=1):
        self._items.append(None)
        self._schedule_relayout()
        self.updateGeometry()

    def addWidget(self, widget):
        if widget is None:
            return
        if widget.parent() is not self:
            widget.setParent(self)
        self._widgets.append(widget)
        self._items.append(widget)
        widget.installEventFilter(self)
        widget.show()
        self._in_relayout = True
        try:
            self._do_layout(max(320, self.width() or 900))
        finally:
            self._in_relayout = False
        self.updateGeometry()

    def eventFilter(self, obj, event):
        if (
            obj in self._widgets
            and event.type() in (QEvent.ShowToParent, QEvent.HideToParent)
        ):
            self._schedule_relayout()
        return super().eventFilter(obj, event)

    def event(self, event):
        if event.type() == QEvent.LayoutRequest and not self._in_relayout:
            self._schedule_relayout()
        return super().event(event)

    def _schedule_relayout(self):
        if not self._in_relayout and not self._relayout_pending:
            self._relayout_pending = True
            QTimer.singleShot(0, self._relayout_current)

    def _relayout_current(self):
        self._relayout_pending = False
        if self._in_relayout:
            return
        self._do_layout(max(1, self.width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        width = max(1, event.size().width())
        if width != self._last_width:
            self._in_relayout = True
            try:
                self._do_layout(width)
            finally:
                self._in_relayout = False

    @staticmethod
    def _measure(widget):
        hint = widget.sizeHint()
        ww = max(widget.minimumWidth(), hint.width())
        hh = max(widget.minimumHeight(), hint.height())
        if widget.maximumWidth() < ww:
            ww = max(widget.minimumWidth(), widget.maximumWidth())
        return ww, hh

    def _do_layout(self, width):
        margins = self.contentsMargins()
        left = margins.left()
        top = margins.top()
        avail = max(1, width - margins.left() - margins.right())
        entries = []
        for item in self._items:
            if item is None:
                entries.append(None)
            elif not item.isHidden():
                ww, hh = self._measure(item)
                entries.append((item, ww, hh))
        while entries and entries[0] is None:
            entries.pop(0)
        while entries and entries[-1] is None:
            entries.pop()
        placements = []
        if not entries:
            target = margins.top() + margins.bottom()
            if self.minimumHeight() != target or self.maximumHeight() != target:
                self.setFixedHeight(target)
            self._last_width = width
            return
        visible_count = sum(1 for entry in entries if entry is not None)
        natural = sum(
            entry[1] for entry in entries if entry is not None
        ) + self._h_spacing * max(0, visible_count - 1)
        if natural <= avail:
            stretches = sum(1 for entry in entries if entry is None)
            extra = (
                max(0.0, (avail - natural) / stretches) if stretches else 0.0
            )
            x = float(left)
            line_height = max(e[2] for e in entries if e is not None)
            for entry in entries:
                if entry is None:
                    x += extra
                    continue
                widget, ww, hh = entry
                placements.append((widget, int(round(x)), top + ((line_height - hh) // 2 if self._center_items else 0), ww, hh))
                x += ww + self._h_spacing
            total = top + line_height + margins.bottom()
        else:
            # 按弹性间隔分组：第一组左对齐，后续分组整体靠右换行
            groups = []
            current = []
            for entry in entries:
                if entry is None:
                    if current:
                        groups.append(current)
                    current = []
                else:
                    current.append(entry)
            if current:
                groups.append(current)
            y = top
            for group_index, group in enumerate(groups):
                lines = []
                line = []
                line_width = 0
                for entry in group:
                    _, ww, _ = entry
                    needed = (
                        ww
                        if not line
                        else line_width + self._h_spacing + ww
                    )
                    if line and needed > avail + 1:
                        lines.append(line)
                        line = [entry]
                        line_width = ww
                    else:
                        line.append(entry)
                        line_width = needed
                if line:
                    lines.append(line)
                for line_items in lines:
                    line_w = sum(
                        entry[1] for entry in line_items
                    ) + self._h_spacing * (len(line_items) - 1)
                    x = (
                        left
                        if group_index == 0
                        else left + avail - line_w
                    )
                    line_height = max(item[2] for item in line_items)
                    for widget, ww, hh in line_items:
                        placements.append(
                            (widget, int(round(x)), y + ((line_height - hh) // 2 if self._center_items else 0), ww, hh)
                        )
                        x += ww + self._h_spacing
                    y += line_height + self._v_spacing
            total = y - self._v_spacing + margins.bottom()
        for widget, wx, wy, ww, hh in placements:
            widget.setGeometry(wx, wy, ww, hh)
        target = max(0, int(total))
        if self.minimumHeight() != target or self.maximumHeight() != target:
            self.setFixedHeight(target)
        self._last_width = width


class HeaderBar(QWidget):
    """检查字幕页顶部栏。

    宽度足够时与上一版一致：返回、标题、路径在左，校正时间轴到全屏检查
    的全部操作与保存按钮都在同一行靠右；窗口变窄时先压缩路径文字，
    再让右侧按钮自动换行并保持右对齐。
    """

    PATH_MIN_WIDTH = 72

    def __init__(self, parent=None, h_spacing=6, v_spacing=6):
        super().__init__(parent)
        self._lead = []
        self._path = None
        self._buttons = []
        self._h_spacing = int(h_spacing)
        self._v_spacing = int(v_spacing)
        self._last_width = 0
        self._layout_depth = 0
        self._relayout_pending = False
        self.on_path_width_changed = None
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumWidth(0)

    def addLead(self, widget):
        widget.setParent(self)
        self._lead.append(widget)
        widget.installEventFilter(self)
        widget.show()
        self._schedule_relayout()

    def setPathLabel(self, widget):
        widget.setParent(self)
        self._path = widget
        widget.installEventFilter(self)
        widget.show()
        self._schedule_relayout()

    def addButton(self, widget):
        widget.setParent(self)
        self._buttons.append(widget)
        widget.installEventFilter(self)
        widget.show()
        self._schedule_relayout()

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.ShowToParent, QEvent.HideToParent):
            self._schedule_relayout()
        return super().eventFilter(obj, event)

    def event(self, event):
        if event.type() == QEvent.LayoutRequest and not self._layout_depth:
            self._schedule_relayout()
        return super().event(event)

    def _schedule_relayout(self):
        if not self._layout_depth and not self._relayout_pending:
            self._relayout_pending = True
            QTimer.singleShot(0, self._relayout_current)

    def _relayout_current(self):
        self._relayout_pending = False
        if self._layout_depth:
            return
        self._do_layout(max(1, self.width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        width = max(1, event.size().width())
        if width != self._last_width:
            self._layout_depth += 1
            try:
                self._do_layout(width)
            finally:
                self._layout_depth -= 1

    @staticmethod
    def _measure(widget):
        hint = widget.sizeHint()
        ww = max(widget.minimumWidth(), hint.width())
        hh = max(widget.minimumHeight(), hint.height())
        return ww, hh

    def _do_layout(self, width):
        margins = self.contentsMargins()
        left = margins.left()
        top = margins.top()
        avail = max(1, width - margins.left() - margins.right())
        h = self._h_spacing
        lead = []
        for widget in self._lead:
            if not widget.isHidden():
                lead.append((widget, *self._measure(widget)))
        buttons = []
        for widget in self._buttons:
            if not widget.isHidden():
                buttons.append((widget, *self._measure(widget)))
        path = None
        if self._path is not None and not self._path.isHidden():
            path = self._path
        lead_w = sum(item[1] for item in lead) + h * max(0, len(lead) - 1)
        buttons_w = sum(item[1] for item in buttons) + h * max(
            0, len(buttons) - 1
        )
        path_x = left + lead_w + (h if lead else 0)
        path_room = left + avail - path_x
        min_path = min(self.PATH_MIN_WIDTH, max(0, path_room))
        if buttons:
            need_path = min_path + h if path is not None else 0
            if buttons_w + need_path <= max(0, path_room):
                one_line = True
            else:
                one_line = False
        else:
            one_line = True
        placements = []
        if one_line:
            line_h = 0
            for widget, ww, hh in lead:
                line_h = max(line_h, hh)
            for widget, ww, hh in buttons:
                line_h = max(line_h, hh)
            path_ww = path_hh = 0
            button_x = left + avail - buttons_w
            path_w = max(0, button_x - h - path_x) if buttons else path_room
            if path is not None:
                _, path_hh = self._measure(path)
                path_ww = path_w
                line_h = max(line_h, path_hh)
            x = left
            for widget, ww, hh in lead:
                placements.append(
                    (widget, int(round(x)),
                     top + (line_h - hh) // 2, ww, hh)
                )
                x += ww + h
            if path is not None:
                placements.append(
                    (path, int(round(path_x)),
                     top + (line_h - path_hh) // 2, path_ww, path_hh)
                )
            x = button_x
            for widget, ww, hh in buttons:
                placements.append(
                    (widget, int(round(x)),
                     top + (line_h - hh) // 2, ww, hh)
                )
                x += ww + h
            total_height = top + line_h + margins.bottom()
        else:
            line_h = 0
            for widget, ww, hh in lead:
                line_h = max(line_h, hh)
            path_ww = path_hh = 0
            if path is not None:
                _, path_hh = self._measure(path)
                path_ww = max(0, int(round(left + avail - path_x)))
                # 工具组放不下时，将保存、另存为和全屏作为一组靠标题行右侧。
                if buttons_w > avail and len(buttons) >= 3:
                    actions = buttons[-3:]
                    reserved = sum(ww + h for _, ww, _ in actions)
                    if reserved <= path_ww:
                        buttons = buttons[:-3]
                        path_ww -= reserved
                        x = path_x + path_ww + h
                        for widget, ww, hh in actions:
                            placements.append((widget, x, top + (line_h - hh) // 2, ww, hh))
                            x += ww + h
                line_h = max(line_h, path_hh)
            x = left
            for widget, ww, hh in lead:
                placements.append(
                    (widget, int(round(x)),
                     top + (line_h - hh) // 2, ww, hh)
                )
                x += ww + h
            if path is not None:
                placements.append(
                    (path, int(round(path_x)),
                     top + (line_h - path_hh) // 2, path_ww, path_hh)
                )
            y = top + line_h + self._v_spacing
            lines = []
            line = []
            line_w = 0
            for item in buttons:
                _, ww, _ = item
                needed = ww if not line else line_w + h + ww
                if line and needed > avail + 1:
                    lines.append(line)
                    line = [item]
                    line_w = ww
                else:
                    line.append(item)
                    line_w = needed
            if line:
                lines.append(line)
            for line_items in lines:
                line_w = sum(item[1] for item in line_items) + h * (
                    len(line_items) - 1
                )
                x = left + avail - line_w
                bottom_h = max(item[2] for item in line_items)
                for widget, ww, hh in line_items:
                    placements.append(
                        (widget, int(round(x)),
                         y + (bottom_h - hh) // 2, ww, hh)
                    )
                    x += ww + h
                y += bottom_h + self._v_spacing
            total_height = y - self._v_spacing + margins.bottom()
        old_path_rect = None
        if self._path is not None:
            old_path_rect = (
                self._path.x(), self._path.y(),
                self._path.width(), self._path.height(),
            )
        changed = False
        for widget, wx, wy, ww, hh in placements:
            if (
                widget.x(), widget.y(),
                widget.width(), widget.height(),
            ) != (wx, wy, ww, hh):
                widget.setGeometry(wx, wy, ww, hh)
                changed = True
        target = max(0, int(total_height))
        if self.minimumHeight() != target or self.maximumHeight() != target:
            self.setFixedHeight(target)
        self._last_width = width
        path_changed = False
        if self._path is not None:
            path_changed = old_path_rect != (
                self._path.x(), self._path.y(),
                self._path.width(), self._path.height(),
            )
        if path_changed and self.on_path_width_changed is not None:
            try:
                self.on_path_width_changed()
            except Exception:
                pass


class KaraokeOverlay(QWidget):
    """视频预览上的字幕：白色文字，播放进度按主色绿色染色。"""

    PROGRESS_COLOR = QColor("#28F08B")
    TEXT_COLOR = QColor("#FFFFFF")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        # 作为视频子控件时不能有系统背景，否则会盖住画面
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAutoFillBackground(False)
        self._text = ""
        self._start = 0
        self._end = 0
        self._position = 0
        self._max_width = 900
        self._font = QFont()
        self._font.setPointSize(20)
        self.setFont(self._font)
        self._line_key = None
        self._line_cache: List[str] = []
        # 白字+描边、绿字各缓存成一张位图；播放时每帧只做 1~3 次 drawPixmap，
        # 不再逐字画 10 遍。
        self._base_pixmap: Optional[QPixmap] = None
        self._green_pixmap: Optional[QPixmap] = None
        self._pixmap_key = None
        self.hide()

    def set_font(self, font: QFont):
        self._font = QFont(font)
        self.setFont(self._font)
        self._line_key = None
        self._line_cache = []

    def set_segment(self, text: str, start_ms: int, end_ms: int,
                    position_ms: int, max_width: Optional[int] = None):
        self._text = text or ""
        self._start = int(start_ms)
        self._end = int(end_ms)
        self._position = int(position_ms)
        if max_width:
            self._max_width = max(160, int(max_width))
        self._resize_to_text()
        self.show()
        self.raise_()
        self.update()

    def set_position(self, position_ms: int):
        self._position = int(position_ms)
        if self._text:
            self.update()

    def set_max_width(self, max_width: int):
        max_width = max(160, int(max_width))
        if max_width == self._max_width:
            return
        self._max_width = max_width
        self._resize_to_text()
        self.update()

    def _layout_lines(self):
        """按视频宽度自动换行；中英文都按 WrapAtWordBoundaryOrAnywhere。"""
        self.ensurePolished()
        key = (self._text, self._max_width, self._font.key())
        if key == self._line_key:
            return self._line_cache
        lines = []
        if not self._text:
            self._line_key = key
            self._line_cache = lines
            return lines
        # 先按用户输入的换行分段，再对每段自动换行。
        # QTextLayout 不会把 "\n" 当成硬换行，直接丢整段进去会把第二行算成
        # 第一行的一部分，高度只按一行算，于是第二行被裁掉。
        normalized = self._text.replace("\r\n", "\n").replace("\r", "\n")
        wrap_width = max(80, self._max_width)
        for paragraph in normalized.split("\n"):
            if not paragraph:
                lines.append("")
                continue
            layout = QTextLayout(paragraph, self._font)
            option = QTextOption()
            option.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
            layout.setTextOption(option)
            layout.beginLayout()
            while True:
                line = layout.createLine()
                if not line.isValid():
                    break
                line.setLineWidth(wrap_width)
                start = line.textStart()
                length = line.textLength()
                chunk = paragraph[start:start + length].rstrip()
                if chunk:
                    lines.append(chunk)
            layout.endLayout()
        self._line_key = key
        self._line_cache = lines
        return lines

    def _resize_to_text(self):
        # 用显式保存的字幕字体度量，避免顶层窗被系统默认字体覆盖
        metrics = QFontMetrics(self._font)
        lines = self._layout_lines() or [""]
        width = max(
            (metrics.horizontalAdvance(line) for line in lines), default=0
        )
        # 行距用 lineSpacing（含上下留白），避免字母下缘/第二行被裁掉
        line_h = metrics.lineSpacing()
        height = line_h * max(1, len(lines)) + 12
        self.resize(min(self._max_width + 16, width + 20), height)

    def _build_pixmaps(self):
        """把白字+描边、绿字预渲染成位图，播放时只做几次 blit。"""
        key = (
            self._text,
            self._max_width,
            self._font.key(),
            self.width(),
            self.height(),
            self.devicePixelRatioF(),
        )
        if key == self._pixmap_key and self._base_pixmap is not None:
            return
        size = self.size()
        if size.width() <= 0 or size.height() <= 0:
            return
        dpr = self.devicePixelRatioF() or 1.0
        base = QPixmap(int(size.width() * dpr), int(size.height() * dpr))
        base.fill(Qt.transparent)
        green = QPixmap(int(size.width() * dpr), int(size.height() * dpr))
        green.fill(Qt.transparent)

        lines = self._layout_lines()
        metrics = QFontMetrics(self._font)
        line_h = metrics.lineSpacing()
        offsets = (
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (-1, 1), (1, -1), (-1, -1),
        )
        for pixmap, color, with_shadow in (
            (base, self.TEXT_COLOR, True),
            (green, self.PROGRESS_COLOR, False),
        ):
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.scale(dpr, dpr)
            painter.setFont(self._font)
            y = 6
            for line in lines:
                line_width = metrics.horizontalAdvance(line)
                x = (self.width() - line_width) / 2
                for ch in line:
                    advance = max(1, metrics.horizontalAdvance(ch))
                    if with_shadow:
                        # 与旧版逐字描边完全一致，只画一次到缓存
                        painter.setPen(QColor(0, 0, 0, 215))
                        for dx, dy in offsets:
                            painter.drawText(
                                int(x) + dx, int(y) + dy,
                                int(advance), int(line_h),
                                Qt.AlignLeft | Qt.AlignVCenter, ch,
                            )
                    painter.setPen(color)
                    painter.drawText(
                        int(x), int(y), int(advance), int(line_h),
                        Qt.AlignLeft | Qt.AlignVCenter, ch,
                    )
                    x += advance
                y += line_h
            painter.end()
        self._base_pixmap = base
        self._green_pixmap = green
        self._pixmap_key = key

    def paintEvent(self, event):
        if not self._text:
            return
        self._build_pixmaps()
        if self._base_pixmap is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        # 作为视频控件的子控件时，父控件每帧都会重绘画面；
        # 这里绝不能再用 CompositionMode_Source 填透明色，否则没有
        # alpha 通道的 backing store 会被写成黑色，字幕后面出现黑块。
        painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
        target = QRectF(0, 0, self.width(), self.height())
        source = QRectF(
            0, 0, self._base_pixmap.width(), self._base_pixmap.height()
        )
        painter.drawPixmap(target, self._base_pixmap, source)

        lines = self._layout_lines()
        total_chars = sum(len(line) for line in lines)
        span = max(1, self._end - self._start)
        ratio = max(0.0, min(1.0, (self._position - self._start) / span))
        # 连续阈值：同一秒内也能让正在唱的那个字从左往右慢慢变绿
        green_until = ratio * total_chars if total_chars else 0.0
        if green_until <= 0 or self._green_pixmap is None:
            return
        metrics = QFontMetrics(self._font)
        line_h = metrics.lineSpacing()
        drawn = 0.0
        y = 6
        for line in lines:
            line_len = len(line)
            line_fill = max(0.0, min(float(line_len), green_until - drawn))
            if line_fill > 0:
                full = int(line_fill)
                frac = line_fill - full
                width = 0.0
                if full >= line_len:
                    width = metrics.horizontalAdvance(line)
                else:
                    width = sum(
                        max(1, metrics.horizontalAdvance(ch))
                        for ch in line[:full]
                    )
                    if frac > 0 and full < line_len:
                        width += (
                            max(1, metrics.horizontalAdvance(line[full]))
                            * frac
                        )
                if width > 0:
                    line_width = metrics.horizontalAdvance(line)
                    x = (self.width() - line_width) / 2
                    painter.save()
                    painter.setClipRect(QRectF(x, y, width, line_h))
                    painter.drawPixmap(
                        target, self._green_pixmap, source
                    )
                    painter.restore()
            drawn += line_len
            y += line_h


class ClickableLabel(QLabel):
    clicked = pyqtSignal()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class InspectorTable(TableWidget):
    """右键菜单用重写事件实现，避免 qfluentwidgets 表格吞掉自定义信号。"""

    def __init__(self, page, parent=None):
        super().__init__(parent)
        self.page = page
        self._menu_guard = 0.0
        # qfluentwidgets 的 TableWidget 有时把右键转成表格自己的信号，
        # 有时走 viewport；两边都接上，并统一换算成 viewport 坐标。
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(
            lambda pos: self._open_menu(pos, from_table=True)
        )
        self.viewport().setContextMenuPolicy(Qt.CustomContextMenu)
        self.viewport().customContextMenuRequested.connect(
            lambda pos: self._open_menu(pos, from_table=False)
        )

    def _open_menu(self, pos, from_table: bool):
        now = time.monotonic()
        if now < self._menu_guard:
            return
        self._menu_guard = now + 0.4
        if from_table:
            pos = self.viewport().mapFrom(self, pos)
        self.page._show_context_menu(pos)

    def contextMenuEvent(self, event):
        self._open_menu(event.pos(), from_table=True)
        event.accept()

    def mousePressEvent(self, event):
        # 右键直接在按下时出菜单，不依赖平台是否发 ContextMenu 事件
        if event.button() == Qt.RightButton:
            self._open_menu(event.pos(), from_table=False)
            event.accept()
            return
        # 记下这次点击的 Ctrl/Shift 状态，供 cellClicked 判断多选
        self.page._table_click_modifiers = event.modifiers()
        super().mousePressEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        try:
            self.page._position_empty_label()
        except Exception:
            pass

    def mouseDoubleClickEvent(self, event):
        # 自己处理双击编辑，避免某些 Qt/qfluentwidgets 组合下
        # DoubleClicked 触发器不生效、双击没反应。
        index = self.indexAt(event.pos())
        if index.isValid() and (index.flags() & Qt.ItemIsEditable):
            self.setCurrentIndex(index)
            self.edit(index)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class UnifiedTableItemDelegate(TableItemDelegate):
    """列表统一使用 Windows 中文系统字体（微软雅黑 UI）。"""

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        font = QFont("Microsoft YaHei UI")
        font.setPixelSize(13)
        option.font = font
        # qfluentwidgets 会在选中/深色主题下把文字刷成白色，
        # 绿色高亮行上就变成白字配亮绿，几乎看不清。
        # 这里强制使用单元格自己的前景色（选中行是深墨绿）。
        color = None
        bg = index.data(Qt.BackgroundRole)
        try:
            bg_color = (
                bg.color() if isinstance(bg, QBrush) else QColor(bg)
            ) if bg is not None else None
        except Exception:
            bg_color = None
        if bg_color is not None and bg_color.isValid() and (
            bg_color.name().lower() == "#28f08b"
        ):
            # 绿色高亮行：不管是否处于选中状态，都强制深墨绿字
            color = QColor("#102010")
        else:
            fg = index.data(Qt.ForegroundRole)
            try:
                color = fg.color() if isinstance(fg, QBrush) else QColor(fg)
            except Exception:
                color = None
        if color is not None and color.isValid():
            for role in (
                QPalette.Text,
                QPalette.WindowText,
                QPalette.ButtonText,
                QPalette.HighlightedText,
            ):
                option.palette.setColor(role, color)


class SubtitleTextDelegate(UnifiedTableItemDelegate):
    """字幕文本单元格：双击后直接原地编辑，外观与单元格完全一致。

    不再套一个带绿色边框的黑色输入框；回车提交，Alt+回车换行，
    Shift+回车（或 Ctrl+回车）在光标处拆分。
    """

    def __init__(self, page, parent=None):
        super().__init__(parent)
        self.page = page

    def createEditor(self, parent, option, index):
        # 用原生 QPlainTextEdit：qfluentwidgets 的 PlainTextEdit 自带
        # EditLayer 焦点下划线（就是编辑时那条绿色横线），这里不要。
        editor = QPlainTextEdit(parent)
        editor.setTabChangesFocus(False)
        editor.setFrameStyle(0)
        editor.setContextMenuPolicy(Qt.NoContextMenu)
        editor.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        editor.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        editor.document().setDocumentMargin(2)
        # 编辑框必须是不透明的单元格同色底，才能盖住下面那层原文字。
        # qfluentwidgets 传进来的 option.palette 在深色主题下也可能是浅色，
        # 所以直接按当前主题取表格行的实际颜色。
        dark = isDarkTheme()
        try:
            selected = self.page.table.selectionModel().isRowSelected(
                index.row(), index.parent()
            )
        except Exception:
            selected = False
        if dark:
            bg = "#242424" if selected else "#202020"
            fg = "#FFFFFF"
        else:
            bg = "#EFEFEF" if selected else "#F7F7F7"
            fg = "#000000"
        row = index.row()
        if 0 <= row < len(self.page.segments):
            self.page._fit_row_height(row)
        row_h = max(44, self.page.table.rowHeight(row))
        if 0 <= row < len(self.page.segments):
            self.page.table.setRowHeight(row, row_h)
        table_font = QFont(
            option.font if option is not None else self.page.table.font()
        )
        editor.setFont(table_font)
        editor.document().setDefaultFont(table_font)
        editor.setPlainText("")
        # 单行居中；多行时用小内边距，保证第二行不会被裁掉
        if row_h <= 46:
            pad = max(1, (row_h - editor.fontMetrics().height()) // 2 - 2)
        else:
            pad = 4
        editor.setStyleSheet(
            "QPlainTextEdit{background:%s;color:%s;"
            "border:none;padding:%dpx 10px;margin:0px;"
            "selection-background-color:#28F08B;selection-color:#202020;}"
            "QPlainTextEdit:focus{border:none;outline:none;}"
            "QAbstractScrollArea{background:%s;border:none;}"
            % (bg, fg, pad, bg)
        )
        editor.viewport().setAutoFillBackground(True)
        editor.viewport().setStyleSheet("background:%s;" % bg)
        editor.setProperty("row", row)
        editor.setProperty("column", index.column())
        editor.installEventFilter(self)
        return editor

    def setEditorData(self, editor, index):
        row = index.row()
        if 0 <= row < len(self.page.segments):
            seg = self.page.segments[row]
            if index.column() == 4:
                editor.setPlainText(seg.translated_text or "")
            else:
                editor.setPlainText(seg.text or "")
        else:
            editor.setPlainText("")
        # 光标回到开头，避免 Qt 默认定位到末尾把视图滚到 “know.” 这种结尾
        editor.moveCursor(QTextCursor.Start)
        editor.ensureCursorVisible()

    def setModelData(self, editor, model, index):
        if editor.property("split_done"):
            return
        translated = index.column() == 4
        self.page._apply_editor_text(
            index.row(), editor.toPlainText(), translated=translated
        )

    def updateEditorGeometry(self, editor, option, index):
        rect = self.page.table.visualRect(index)
        if rect.isValid():
            # 与单元格严丝合缝，覆盖整个单元格；否则点到 1~2px 缝隙会落到表格上，
            # 触发结束编辑，只能重新双击。
            editor.setGeometry(rect)

    def eventFilter(self, obj, event):
        # 编辑框样式带内边距，QPlainTextEdit 的 viewport 比整个编辑框小；
        # 点在左侧/顶部内边距时事件会发给编辑框本身并冒泡到表格，导致直接退出编辑。
        # 这里把落在内边距里的鼠标事件映射进 viewport，光标能正常定位，编辑不中断。
        if isinstance(obj, QPlainTextEdit) and event.type() in (
            QEvent.MouseButtonPress,
            QEvent.MouseButtonDblClick,
            QEvent.MouseButtonRelease,
        ):
            try:
                vp = obj.viewport()
                local = vp.mapFrom(obj, event.pos())
                x = max(0, min(max(0, vp.width() - 1), local.x()))
                y = max(0, min(max(0, vp.height() - 1), local.y()))
                forwarded = QMouseEvent(
                    event.type(),
                    QPointF(x, y),
                    Qt.LeftButton,
                    Qt.LeftButton
                    if event.type() != QEvent.MouseButtonRelease
                    else Qt.NoButton,
                    event.modifiers(),
                )
                QApplication.sendEvent(vp, forwarded)
            except Exception:
                pass
            return True
        if event.type() == QEvent.KeyPress:
            key = event.key()
            mods = event.modifiers()
            if key in (Qt.Key_Return, Qt.Key_Enter):
                if mods & (Qt.ControlModifier | Qt.ShiftModifier):
                    # 只有原文列支持拆分；译文列不拆分字幕
                    if obj.property("column") != 4:
                        self._split_editor(obj)
                    return True
                if mods & Qt.AltModifier:
                    # 换行改到 Alt+回车，Shift+回车让给拆分
                    obj.textCursor().insertText("\n")
                    return True
                # 回车提交
                self.commitData.emit(obj)
                self.closeEditor.emit(obj, QAbstractItemDelegate.NoHint)
                return True
        return super().eventFilter(obj, event)

    def _split_editor(self, editor):
        value = editor.property("row")
        row = -1 if value is None else int(value)
        text = editor.toPlainText()
        offset = editor.textCursor().position()
        self.page._apply_editor_text(row, text)
        editor.setProperty("split_done", True)
        self.page._split_segment(row, offset)
        editor.close()


class WaveformThread(QThread):
    """后台解码音频，计算 10ms 粒度的峰值，供波形自己画清晰的竖条。"""

    done = pyqtSignal(object)  # (peaks, bucket_ms, duration_ms)
    failed = pyqtSignal(str)

    SAMPLE_RATE = 8000
    BUCKET_MS = 10

    def __init__(self, video_path: str, cache_path: Path, parent=None):
        super().__init__(parent)
        self.video_path = video_path
        self.cache_path = cache_path

    def run(self):
        try:
            if self.cache_path.is_file():
                with self.cache_path.open("rb") as f:
                    data = pickle.load(f)
                self.done.emit(data)
                return
        except Exception:
            pass

        exe = ffmpeg_path()
        if not exe:
            self.failed.emit("找不到 ffmpeg，无法生成波形")
            return

        creationflags = (
            subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
        )
        cmd = [
            exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            self.video_path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(self.SAMPLE_RATE),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                creationflags=creationflags,
                timeout=600,
            )
        except Exception as e:
            self.failed.emit(str(e))
            return

        raw = proc.stdout or b""
        if proc.returncode != 0 or not raw:
            detail = (proc.stderr or b"").decode("utf-8", "replace")[:200]
            self.failed.emit(detail or "读取音频失败")
            return

        bucket_bytes = max(2, int(self.SAMPLE_RATE * self.BUCKET_MS / 1000) * 2)
        peaks = []
        for start in range(0, len(raw), bucket_bytes):
            chunk = raw[start:start + bucket_bytes]
            if not chunk:
                continue
            if audioop is not None:
                value = audioop.max(chunk, 2)
            else:
                value = max(
                    abs(int.from_bytes(chunk[i:i + 2], "little", signed=True))
                    for i in range(0, len(chunk) - 1, 2)
                )
            peaks.append(min(1.0, value / 32768.0))

        duration_ms = int(len(raw) / 2 / self.SAMPLE_RATE * 1000)
        data = {
            "peaks": peaks,
            "bucket_ms": self.BUCKET_MS,
            "duration_ms": duration_ms,
        }
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("wb") as f:
                pickle.dump(data, f, protocol=4)
        except Exception:
            pass
        self.done.emit(data)


class ScrubAudioStream(QIODevice):
    """持续供流的 PCM 设备；换位置只换待播片段，不重启音频输出。"""

    def __init__(self, engine, parent=None):
        super().__init__(parent)
        self.engine = engine
        self._lock = threading.Lock()
        self._buffer = b""
        self._offset = 0
        self._pending = None
        self._silence = b"\x00" * 16384

    def isSequential(self):
        return True

    def bytesAvailable(self):
        return 1 << 20

    def set_segment(self, position_ms, reverse, span_ms):
        with self._lock:
            self._pending = (position_ms, reverse, span_ms)
            self._buffer = b""
            self._offset = 0

    def clear(self):
        with self._lock:
            self._pending = None
            self._buffer = b""
            self._offset = 0

    def readData(self, maxlen):
        if maxlen <= 0:
            return b""
        with self._lock:
            if self._offset >= len(self._buffer):
                if self._pending is not None:
                    pos, rev, span = self._pending
                    self._pending = None
                    self._buffer = self.engine._build_chunk(pos, rev, span)
                    self._offset = 0
                elif self.engine._continuous:
                    self._buffer = self.engine._next_continuous(maxlen)
                    self._offset = 0
                if self._offset >= len(self._buffer):
                    return self._silence[:maxlen]
            data = self._buffer[self._offset:self._offset + maxlen]
            self._offset += len(data)
            return data

    def writeData(self, data):
        return len(data)


class ScrubAudioEngine(QObject):
    """拖拽试听 PCM：支持正向，也支持把一段 PCM 帧倒序播放。"""

    RATE = 16000
    CHUNK_MS = 120

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data = b""
        self._output = None
        self._stream = None
        self._format = None
        # 连续播放（倒放/倍速）：PCM 作为音频主时钟
        self._continuous = False
        self._cont_pos = 0.0          # 源采样点（帧）
        self._cont_reverse = False
        self._cont_speed = 1.0
        self._cont_start_ms = 0.0
        self._cont_lock = threading.Lock()

    def load(self, path: str):
        try:
            self._data = Path(path).read_bytes()
        except Exception:
            self._data = b""

    def available(self) -> bool:
        return len(self._data) >= 4

    def _build_chunk(self, position_ms, reverse, span_ms):
        if not self.available():
            return b""
        total = len(self._data) // 2
        target = max(0, min(total - 1, int(position_ms / 1000 * self.RATE)))
        if reverse and target <= 0:
            return b""
        count = max(
            4, int(self.RATE * max(40, min(400, int(span_ms))) / 1000)
        )
        if reverse:
            start = max(0, target - count)
            end = target
            raw = self._data[start * 2:end * 2]
            if audioop is not None:
                return audioop.reverse(raw, 2)
            frames = [raw[i:i + 2] for i in range(0, len(raw) - 1, 2)]
            return b"".join(reversed(frames))
        start = target
        end = min(total, target + count)
        return self._data[start * 2:end * 2]

    def _audio_format(self) -> QAudioFormat:
        fmt = QAudioFormat()
        fmt.setSampleRate(self.RATE)
        fmt.setChannelCount(1)
        fmt.setSampleSize(16)
        fmt.setCodec("audio/pcm")
        fmt.setByteOrder(QAudioFormat.LittleEndian)
        fmt.setSampleType(QAudioFormat.SignedInt)
        return fmt

    def start_scrub(self):
        if not self.available():
            return
        try:
            if self._output is None:
                self._format = self._audio_format()
                self._stream = ScrubAudioStream(self, self)
                self._stream.open(QIODevice.ReadOnly)
                self._output = QAudioOutput(self._format, self)
                self._output.setBufferSize(int(self.RATE * 2 * 0.04))
            self._stream.clear()
            self._output.start(self._stream)
        except Exception:
            pass

    def set_position(
        self, position_ms: int, reverse: bool, span_ms: int = CHUNK_MS
    ) -> bool:
        if not self.available() or self._stream is None:
            return False
        if self._continuous:
            return True
        self._stream.set_segment(position_ms, reverse, span_ms)
        return True

    # ------------------------------------------------------ 连续倒放 / 倍速
    def start_playback(self, position_ms: int, reverse: bool, speed: float = 1.0):
        if not self.available():
            return False
        try:
            if self._output is None:
                self._format = self._audio_format()
                self._stream = ScrubAudioStream(self, self)
                self._stream.open(QIODevice.ReadOnly)
                self._output = QAudioOutput(self._format, self)
                self._output.setBufferSize(int(self.RATE * 2 * 0.05))
            with self._cont_lock:
                self._continuous = True
                self._cont_reverse = bool(reverse)
                self._cont_speed = max(0.25, min(4.0, float(speed)))
                self._cont_pos = max(
                    0.0,
                    min(
                        len(self._data) / 2 - 1,
                        position_ms / 1000.0 * self.RATE,
                    ),
                )
            self._cont_start_ms = float(position_ms)
            self._stream.clear()
            self._output.stop()
            self._output.start(self._stream)
            return True
        except Exception:
            return False

    def stop_playback(self):
        with self._cont_lock:
            self._continuous = False
            self._cont_pos = 0.0
        self.stop()

    def playback_position_ms(self) -> int:
        with self._cont_lock:
            if not self._continuous:
                return int(self._cont_start_ms)
            speed = self._cont_speed
            reverse = self._cont_reverse
            start = self._cont_start_ms
        played_ms = 0.0
        try:
            if self._output is not None:
                played_ms = self._output.processedUSecs() / 1000.0
                elapsed_ms = self._output.elapsedUSecs() / 1000.0
                if elapsed_ms > 0:
                    played_ms = min(played_ms, elapsed_ms)
        except Exception:
            pass
        delta = played_ms * speed
        position = start - delta if reverse else start + delta
        total_ms = len(self._data) / 2 / self.RATE * 1000.0
        return int(max(0, min(total_ms, position)))

    def _next_continuous(self, maxlen: int) -> bytes:
        """按当前方向/速度生成下一块 PCM（在音频读取线程里调用）。"""
        with self._cont_lock:
            if not self._continuous or not self._data:
                return b""
            frames = max(2, int(maxlen) // 2)
            speed = self._cont_speed
            reverse = self._cont_reverse
            total = len(self._data) // 2
            span = max(2, int(frames * speed) + 2)
            if reverse:
                begin = max(0, int(self._cont_pos) - span)
                end = min(total, int(self._cont_pos))
                if end <= begin:
                    return b""
                raw = self._data[begin * 2:end * 2]
                if audioop is not None:
                    raw = audioop.reverse(raw, 2)
                self._cont_pos = max(0.0, self._cont_pos - frames * speed)
            else:
                begin = max(0, int(self._cont_pos))
                end = min(total, begin + span)
                if end <= begin:
                    return b""
                raw = self._data[begin * 2:end * 2]
                self._cont_pos = min(float(total), self._cont_pos + frames * speed)
            if speed != 1.0 and audioop is not None:
                try:
                    raw = audioop.ratecv(
                        raw, 2, 1, int(self.RATE * speed), self.RATE, None
                    )[0]
                except Exception:
                    pass
            if len(raw) < maxlen:
                raw += b"\x00" * (maxlen - len(raw))
            return raw[:maxlen]

    def stop(self):
        try:
            if self._output is not None:
                self._output.stop()
            if self._stream is not None:
                self._stream.clear()
        except Exception:
            pass


class WaveformWidget(QWidget):
    """可缩放、可直接拖出入点的波形。"""

    seekRequested = pyqtSignal(int)
    segmentSelected = pyqtSignal(int)
    segmentTimesChanged = pyqtSignal(int)
    viewChanged = pyqtSignal(int, int)
    contextMenuRequested = pyqtSignal(int, QPoint)
    scrubStarted = pyqtSignal(int)
    scrubMoved = pyqtSignal(int)
    scrubEnded = pyqtSignal()
    blockDoubleClicked = pyqtSignal(int)
    blockTextEdited = pyqtSignal(int, str)
    blockTranslationEdited = pyqtSignal(int, str)
    blockSplitRequested = pyqtSignal(int, int)
    interactionStarted = pyqtSignal()
    blockMoveStarted = pyqtSignal(int)
    selectionChanged = pyqtSignal(list)
    rangeSelected = pyqtSignal(int, int)

    MIN_SPAN_MS = 3000
    MAX_SPAN_MS = 180000
    BLOCK_TOP = 4
    BLOCK_H = 26

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(120)
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)
        self._peaks: List[float] = []
        self._bucket_ms = 20
        self._duration_ms = 0
        self._position_ms = 0
        self._segments: List[ASRDataSeg] = []
        self._current_index = -1
        # 多选：普通点击选一条，Ctrl/Shift+点击或框选可选多条
        self._selected: List[int] = []
        self._selection_anchor = -1
        self._box_selecting = False
        self._box_start = QPoint()
        self._box_end = QPoint()
        # 局部重转录：框选时间范围
        self._range_select_mode = False
        self._range_selecting = False
        self._range_anchor_ms = 0
        self._range_current_ms = 0
        self._retranscribe_range = None
        # 播放头模式：固定居中（默认）/ 跟随播放从左走到右再翻页
        self._fixed_playhead = True
        self._view_start_ms = 0
        self._view_start_f = 0.0
        self._view_span_ms = 10000
        # 第一次拿到播放位置时直接居中，不要从最左侧滑到播放头
        self._view_initialized = False
        self._drag_index = -1
        self._drag_edge = ""  # start / end
        self._drag_press_x = 0
        self._drag_activated = False
        self._block_drag_index = -1
        self._block_drag_press_x = 0
        self._block_drag_press_ms = 0
        self._block_drag_activated = False
        self._block_drag_orig_start = 0
        self._block_drag_orig_end = 0
        self._panning = False
        self._scrubbing = False
        self._pan_x = 0
        self._pan_start_ms = 0
        self._pan_start_position_ms = 0
        self._pan_scrub_started = False
        self._pan_moved = 0
        self._head_dragging = False
        self._head_start_ms = 0
        self._editor: Optional[QPlainTextEdit] = None
        self._editor_index = -1
        self._editor_translated = False
        # 多轨校对：第二行显示译文或参考轨
        self._multitrack = False
        self._second_lines: List[str] = []
        self._second_empty = ""
        self._second_editable = True
        self._placeholder = "波形生成中…"
        self._target_view_start = 0
        self._last_target_update = 0.0
        self._scroll_timer = QTimer(self)
        # 跟随屏幕刷新率（60Hz→16ms，144Hz→7ms）
        self._scroll_timer.setTimerType(Qt.PreciseTimer)
        self._scroll_timer.setInterval(_screen_frame_interval())
        self._scroll_timer.timeout.connect(self._scroll_tick)

    def set_placeholder(self, text: str):
        self._placeholder = text
        self.update()

    def set_peaks(self, peaks: List[float], bucket_ms: int):
        self._peaks = list(peaks or [])
        self._bucket_ms = max(1, int(bucket_ms or 20))
        self.update()

    def set_duration(self, duration_ms: int):
        self._duration_ms = max(0, int(duration_ms))
        self._clamp_view()
        self._target_view_start = self._clamp_view_start(
            self._target_view_start
        )
        if self._duration_ms <= 0:
            # 切换素材时先归零；等新素材的位置到了再重新居中
            self._view_initialized = False
        elif not self._view_initialized:
            # 先按当前位置居中占位，但不锁定视野；
            # 真正的播放位置（尤其是续播位置）到了还会再直接跳一次。
            self._snap_to_position(mark_initialized=False)
        self._emit_view()
        self.update()

    def set_fixed_playhead(self, enabled: bool):
        """切换播放头模式：固定居中 / 从左到右翻页。"""
        enabled = bool(enabled)
        if enabled == self._fixed_playhead:
            return
        self._fixed_playhead = enabled
        initialized = self._view_initialized
        if enabled:
            self._snap_to_position(mark_initialized=initialized)
        else:
            # 不固定：把当前播放位置放到最左边，然后从左往右走
            self._scroll_timer.stop()
            self._view_start_ms = self._clamp_start(self._position_ms)
            self._view_start_f = float(self._view_start_ms)
            self._target_view_start = self._view_start_ms
            self._view_initialized = initialized
        self._emit_view()
        self.update()

    def is_fixed_playhead(self) -> bool:
        return self._fixed_playhead

    def set_selected_indices(self, indices):
        selected = sorted(
            {int(i) for i in (indices or []) if 0 <= int(i) < len(self._segments)}
        )
        if selected == self._selected:
            return
        self._selected = selected
        self.update()

    def selected_indices(self) -> List[int]:
        return list(self._selected)

    def set_range_select_mode(self, enabled: bool, clear_range: bool = True):
        enabled = bool(enabled)
        self._range_select_mode = enabled
        if not enabled:
            self._range_selecting = False
            if clear_range:
                self._retranscribe_range = None
        self.setCursor(Qt.CrossCursor if enabled else Qt.PointingHandCursor)
        self.update()

    def is_range_select_mode(self) -> bool:
        return self._range_select_mode

    def set_retranscribe_range(self, start_ms: int, end_ms: int):
        start_ms, end_ms = sorted((max(0, int(start_ms)), max(0, int(end_ms))))
        self._retranscribe_range = (start_ms, end_ms)
        self.update()

    def clear_retranscribe_range(self):
        self._retranscribe_range = None
        self._range_selecting = False
        self.update()

    def set_multitrack(self, enabled: bool):
        enabled = bool(enabled)
        if enabled == self._multitrack:
            return
        self._multitrack = enabled
        self.update()

    def set_second_lines(self, lines, empty_text: str = ""):
        self._second_lines = list(lines or [])
        self._second_empty = empty_text or ""
        self.update()

    def set_second_editable(self, editable: bool):
        self._second_editable = bool(editable)

    def _block_height(self) -> int:
        if self._multitrack:
            return 42 if self.height() >= 140 else 38
        compact = self.height() < 140
        return self.BLOCK_H if compact else 34

    def _snap_to_position(self, mark_initialized: bool = True):
        """第一次显示时直接把播放头放到正中间，不做滑入动画。"""
        if self._fixed_playhead:
            target = self._clamp_user_start(
                self._position_ms - self._view_span_ms // 2
            )
        else:
            # 非固定模式：从最左侧开始，播放头跟着播放往右走
            target = self._clamp_start(0)
        self._scroll_timer.stop()
        self._view_start_ms = target
        self._view_start_f = float(target)
        self._target_view_start = target
        if mark_initialized:
            self._view_initialized = True

    def reset_view(self):
        """切换素材：清空上一份素材的波形视野和播放位置。"""
        self._scroll_timer.stop()
        self._position_ms = 0
        self._view_start_ms = 0
        self._view_start_f = 0.0
        self._target_view_start = 0
        self._view_initialized = False
        self._emit_view()
        self.update()

    def set_position(self, position_ms: int):
        self._position_ms = max(0, int(position_ms))
        paint_now = True
        # 手动拖播放头/拖动视野时不要自动滚屏，否则鼠标会跟播放头打架。
        if (
            self._duration_ms > 0
            and not self._panning
            and not self._scrubbing
            and not self._head_dragging
        ):
            if not self._fixed_playhead:
                # 非固定：播放头按真实时间从左走到右；
                # 走到右端后整页跳到左端继续。
                span = max(1, self._view_span_ms)
                if not self._view_initialized:
                    self._scroll_timer.stop()
                    self._view_start_ms = self._clamp_start(0)
                    self._view_start_f = float(self._view_start_ms)
                    self._target_view_start = self._view_start_ms
                    self._view_initialized = True
                    self._emit_view()
                elif (
                    self._position_ms < self._view_start_ms
                    or self._position_ms > self._view_start_ms + span
                ):
                    self._scroll_timer.stop()
                    target = self._clamp_start(self._position_ms)
                    self._view_start_ms = target
                    self._view_start_f = float(target)
                    self._target_view_start = target
                    self._emit_view()
            elif not self._view_initialized:
                self._snap_to_position()
            else:
                self._target_view_start = self._clamp_user_start(
                    self._position_ms - self._view_span_ms // 2
                )
                self._last_target_update = time.monotonic()
                if abs(self._target_view_start - self._view_start_f) <= 0.5:
                    self._view_start_f = float(self._target_view_start)
                    self._view_start_ms = self._target_view_start
                    self._scroll_timer.stop()
                elif not self._scroll_timer.isActive():
                    # 交给滚动定时器统一重绘，避免每帧画两遍波形
                    self._scroll_timer.start()
                    paint_now = False
                else:
                    paint_now = False
        if paint_now:
            self.update()

    def _clamp_start(self, start_ms: int) -> int:
        """播放跟随时的范围：不显示 0 秒之前的空白。"""
        if self._duration_ms <= 0:
            return 0
        max_start = max(0, self._duration_ms - self._view_span_ms)
        return max(0, min(int(start_ms), max_start))

    def _user_bounds(self):
        if self._duration_ms <= 0:
            return 0, 0
        low = -(self._view_span_ms // 2)
        high = max(low, self._duration_ms - self._view_span_ms // 2)
        return low, high

    def _clamp_user_start(self, start_ms: int) -> int:
        """手动拖动时的范围：允许把 0 秒拖到播放头（负半屏空白）。

        这样播放头左边、音频开头之前的那一小段也能被拖到播放头下面试听。
        """
        low, high = self._user_bounds()
        return max(low, min(int(start_ms), high))

    def _clamp_view_start(self, start_ms: int) -> int:
        """按当前播放头模式夹取视野左端。

        固定居中：允许负半屏，0 秒可以被拖到播放头下面；
        非固定：0 秒必须留在最左侧或右边，绝不能拖到中间。
        """
        if self._fixed_playhead:
            return self._clamp_user_start(start_ms)
        return self._clamp_start(start_ms)

    def _scroll_tick(self):
        # 用浮点数补间，避免 int 截断造成“走一下停一下”的抖动
        diff = self._target_view_start - self._view_start_f
        if abs(diff) <= 0.5:
            self._view_start_f = float(self._target_view_start)
            self._view_start_ms = int(round(self._view_start_f))
            # 播放中目标每几毫秒就会更新一次；如果一接近就停表，
            # 下一帧又重新启动，会产生一停一顿的微抖。
            # 只有目标半秒没动（播放已暂停/停止）才真正停表。
            if time.monotonic() - self._last_target_update > 0.5:
                self._scroll_timer.stop()
        else:
            low, high = self._user_bounds()
            self._view_start_f += diff * 0.35
            self._view_start_f = max(low, min(high, self._view_start_f))
            self._view_start_ms = int(round(self._view_start_f))
        self._emit_view()
        self.update()

    def set_view_start(self, start_ms: int):
        self._panning = False
        self._scroll_timer.stop()
        self._view_start_ms = self._clamp_view_start(start_ms)
        self._view_start_f = float(self._view_start_ms)
        self._target_view_start = self._view_start_ms
        self._view_initialized = True
        self._emit_view()
        self.update()

    def _emit_view(self):
        self.viewChanged.emit(self._view_start_ms, self._view_span_ms)

    def set_segments(self, segments: List[ASRDataSeg]):
        self._segments = list(segments)
        self._selected = [i for i in self._selected if i < len(self._segments)]
        self.update()

    def set_current_index(self, index: int):
        self._current_index = index
        self.update()

    def focus_on(self, start_ms: int, end_ms: int):
        """把某句字幕放进视野，并保证前后留一点上下文。

        非固定播放头模式不使用“居中”逻辑：定位交给 set_position，
        该翻页就翻页，视野不会为了选中句而强制居中。
        """
        if not self._fixed_playhead:
            return
        span = max(6000, int((end_ms - start_ms) * 3))
        span = min(self.MAX_SPAN_MS, max(self.MIN_SPAN_MS, span))
        self._view_span_ms = span
        self._center_on((start_ms + end_ms) // 2)
        self._emit_view()
        self.update()

    def zoom(self, factor: float):
        ratio = 0.5
        if not self._fixed_playhead and self._view_span_ms > 0:
            ratio = (
                (self._position_ms - self._view_start_ms) / self._view_span_ms
            )
            ratio = max(0.0, min(1.0, ratio))
        self._view_span_ms = int(
            min(
                self.MAX_SPAN_MS,
                max(self.MIN_SPAN_MS, self._view_span_ms * factor),
            )
        )
        if self._fixed_playhead:
            self._center_on(self._position_ms)
        else:
            # 非固定播放头：缩放时让播放头停在原来的横向比例位置
            self._scroll_timer.stop()
            self._view_start_ms = self._clamp_view_start(
                int(self._position_ms - ratio * self._view_span_ms)
            )
            self._view_start_f = float(self._view_start_ms)
            self._target_view_start = self._view_start_ms
            self._view_initialized = True
        self._emit_view()
        self.update()

    def view_span_seconds(self) -> int:
        return max(1, int(round(self._view_span_ms / 1000)))

    def _center_on(self, position_ms: int):
        self._scroll_timer.stop()
        self._view_start_ms = self._clamp_view_start(
            int(position_ms - self._view_span_ms / 2)
        )
        self._view_start_f = float(self._view_start_ms)
        self._target_view_start = self._view_start_ms
        self._view_initialized = True
        self._clamp_view()

    def _clamp_view(self):
        if self._duration_ms <= 0:
            self._view_start_ms = 0
            self._view_start_f = 0.0
            return
        self._view_span_ms = min(self._view_span_ms, self._duration_ms)
        self._view_start_ms = self._clamp_view_start(self._view_start_ms)
        self._view_start_f = float(self._view_start_ms)

    def _x(self, ms: int) -> int:
        if self._view_span_ms <= 0:
            return 0
        return int((ms - self._view_start_ms) / self._view_span_ms * self.width())

    def _ms_at(self, x: int) -> int:
        if self._view_span_ms <= 0:
            return 0
        ratio = max(0.0, min(1.0, x / max(1, self.width())))
        return int(self._view_start_ms + ratio * self._view_span_ms)

    def _center_ms(self) -> int:
        center = self._view_start_ms + self._view_span_ms // 2
        return max(0, min(self._duration_ms or center, center))

    def _playhead_x(self) -> int:
        """固定模式永远在正中间；非固定模式按真实时间从左走到右。"""
        if self._fixed_playhead:
            return self.width() // 2
        return max(0, min(self.width() - 1, self._x(self._position_ms)))

    def _single_line_text(self, text: str) -> str:
        text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
        return " ".join(text.split("\n"))

    def _text_font(self) -> QFont:
        """波形块文字跟字幕列表使用同一套字体。"""
        font = QFont("Microsoft YaHei UI")
        font.setPixelSize(13)
        return font

    def _peak_at(self, start_ms: int, end_ms: int) -> float:
        if not self._peaks:
            return 0.0
        # 0 秒左侧是留给播放头居中的空白，不要拿第一桶峰值去填
        if end_ms <= 0:
            return 0.0
        if self._duration_ms > 0 and start_ms >= self._duration_ms:
            return 0.0
        i0 = max(0, int(start_ms / self._bucket_ms))
        i1 = max(i0 + 1, int(end_ms / self._bucket_ms))
        chunk = self._peaks[i0:i1]
        return max(chunk) if chunk else 0.0

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect()
        dark = isDarkTheme()
        painter.fillRect(rect, QColor("#1E1E1E" if dark else "#F3F3F3"))

        compact = rect.height() < 140
        block_h = self._block_height()
        block_top = self.BLOCK_TOP
        wave_top = block_top + block_h + 6
        wave_h = max(30, rect.height() - wave_top - 4)
        wave_cy = wave_top + wave_h / 2

        # 字幕块 + 出入点手柄
        font = self._text_font()
        painter.setFont(font)
        metrics = QFontMetrics(font)
        for index, seg in enumerate(self._segments):
            x0 = self._x(seg.start_time)
            x1 = self._x(seg.end_time)
            if x1 < 0 or x0 > rect.width():
                continue
            width = max(3, x1 - x0)
            is_current = index == self._current_index
            is_selected = index in self._selected or is_current
            if is_current:
                brush_color = QColor("#6A4C93")
            elif is_selected:
                brush_color = QColor("#2E6248")
            else:
                brush_color = QColor("#3B2F52")
            painter.setBrush(brush_color)
            painter.setPen(
                QPen(
                    QColor("#28F08B") if is_selected else QColor("#6E5A94"),
                    2 if is_selected else 1,
                )
            )
            painter.drawRoundedRect(x0, block_top, width, block_h, 5, 5)

            # 左右边缘加粗成 4px 的抓手，明确告诉用户这里可以拖出入点
            handle_w = 4
            handle_color = (
                QColor("#28F08B") if is_selected else QColor("#D8C8F0")
            )
            painter.setPen(Qt.NoPen)
            painter.setBrush(handle_color)
            painter.drawRoundedRect(
                QRectF(x0 + 1, block_top + 2, handle_w, block_h - 4),
                2, 2,
            )
            painter.drawRoundedRect(
                QRectF(
                    x0 + width - handle_w - 1, block_top + 2,
                    handle_w, block_h - 4,
                ),
                2, 2,
            )

            if width >= 40:
                if self._multitrack:
                    half = block_h // 2
                    first = self._single_line_text(seg.text or "")
                    first = metrics.elidedText(
                        first, Qt.ElideRight, max(0, width - 20)
                    )
                    painter.setPen(QColor("#FFFFFF"))
                    painter.drawText(
                        QRect(x0 + 9, block_top, width - 18, half),
                        Qt.AlignCenter,
                        first,
                    )
                    second = (
                        self._second_lines[index]
                        if index < len(self._second_lines)
                        else ""
                    )
                    placeholder = not (second or "").strip()
                    if placeholder:
                        second = self._second_empty or "—"
                    second = self._single_line_text(second)
                    second = metrics.elidedText(
                        second, Qt.ElideRight, max(0, width - 20)
                    )
                    painter.setPen(
                        QColor("#8E88A3") if placeholder else QColor("#D6CCEB")
                    )
                    painter.drawText(
                        QRect(
                            x0 + 9, block_top + half,
                            width - 18, block_h - half,
                        ),
                        Qt.AlignCenter,
                        second,
                    )
                else:
                    text = seg.text or seg.translated_text or ""
                    # 波形块只有一行高，换行会画到块外面被裁掉；先并成一行再省略
                    text = self._single_line_text(text)
                    text = metrics.elidedText(
                        text, Qt.ElideRight, max(0, width - 20)
                    )
                    painter.setPen(QColor("#FFFFFF"))
                    painter.drawText(
                        x0 + 9, block_top, width - 18, block_h,
                        Qt.AlignCenter, text,
                    )

        # 峰值圆角波形条：软件绿 #28F08B，圆头圆角，矢量绘制。
        # 波形条按绝对时间网格取样，播放滚动时只是整条平移、形状不变，
        # 不会因为每帧按固定屏幕 x 重新取样而高度乱跳、糊成一片。
        painter.setRenderHint(QPainter.Antialiasing, False)
        if self._duration_ms > 0 and self._peaks:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#28F08B"))
            step_px = 8
            bar_w = 4.0
            slots = max(1, int(round(rect.width() / step_px)))
            raw_interval = self._view_span_ms / float(slots)
            bar_interval = max(1, int(round(raw_interval)))
            view_start = int(self._view_start_ms)
            view_end = view_start + int(self._view_span_ms)
            k0 = int(math.floor(view_start / float(bar_interval)))
            k = k0
            view_span = max(1, int(self._view_span_ms))
            width = max(1, rect.width())
            while True:
                t0 = k * bar_interval
                if t0 >= view_end:
                    break
                k += 1
                t1 = t0 + bar_interval
                if t1 <= 0 or t0 >= self._duration_ms:
                    continue
                x = int(round((t0 - view_start) / view_span * width))
                if x >= width:
                    break
                if x + bar_w < 0:
                    continue
                peak = self._peak_at(max(0, t0), t1)
                half = max(1.5, float(peak * (wave_h - 6) / 2))
                top = int(round(wave_cy - half))
                bar_h = max(3, int(round(half * 2)))
                painter.drawRoundedRect(
                    QRectF(x, top, bar_w, bar_h),
                    bar_w / 2,
                    bar_w / 2,
                )
        else:
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setPen(QColor("#999999" if dark else "#777777"))
            painter.drawText(
                0, wave_top, rect.width(), wave_h,
                Qt.AlignCenter, self._placeholder,
            )

        # 播放头：固定模式下永远在正中间；非固定模式按时间从左走到右
        x = self._playhead_x()
        painter.setPen(QPen(QColor("#FF7A45"), 2))
        painter.drawLine(x, 0, x, rect.height())

        # 局部重转录的时间选区
        range_pair = None
        if self._range_selecting:
            range_pair = sorted(
                (self._range_anchor_ms, self._range_current_ms)
            )
        elif self._retranscribe_range is not None:
            range_pair = self._retranscribe_range
        if range_pair is not None and range_pair[1] > range_pair[0]:
            rs, re = range_pair
            rx0 = max(0, self._x(rs))
            rx1 = min(rect.width(), self._x(re))
            if rx1 > rx0:
                painter.setRenderHint(QPainter.Antialiasing, True)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(40, 240, 139, 32))
                painter.drawRect(QRectF(rx0, 0, rx1 - rx0, rect.height()))
                painter.setPen(QPen(QColor("#28F08B"), 1, Qt.DashLine))
                painter.drawLine(rx0, 0, rx0, rect.height())
                painter.drawLine(rx1, 0, rx1, rect.height())

        # 框选中的橡皮筋
        if self._box_selecting:
            box = QRect(self._box_start, self._box_end).normalized()
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setPen(QPen(QColor("#28F08B"), 1, Qt.DashLine))
            painter.setBrush(QColor(40, 240, 139, 40))
            painter.drawRect(box)

    def _indices_in_box(self, box: QRect) -> List[int]:
        compact = self.height() < 140
        block_h = self._block_height()
        band_top = self.BLOCK_TOP
        band_bottom = self.BLOCK_TOP + block_h
        if box.bottom() < band_top or box.top() > band_bottom:
            return []
        left, right = box.left(), box.right()
        rows = []
        for index, seg in enumerate(self._segments):
            x0 = self._x(seg.start_time)
            x1 = self._x(seg.end_time)
            if x1 >= left and x0 <= right:
                rows.append(index)
        return rows

    def _toggle_selection(self, index: int):
        selected = list(self._selected)
        if index in selected:
            selected.remove(index)
        else:
            selected.append(index)
        if not selected:
            selected = [index]
        self._selected = sorted(selected)
        self._selection_anchor = index
        self.selectionChanged.emit(list(self._selected))
        self.update()

    def _extend_selection(self, index: int):
        anchor = self._selection_anchor
        if not (0 <= anchor < len(self._segments)):
            anchor = index
        lo, hi = sorted((anchor, index))
        self._selected = list(range(lo, hi + 1))
        self.selectionChanged.emit(list(self._selected))
        self.update()

    def _block_at(self, x: int) -> int:
        for index, seg in enumerate(self._segments):
            x0 = self._x(seg.start_time)
            x1 = self._x(seg.end_time)
            if x0 - 4 <= x <= x1 + 4:
                return index
        return -1

    def _edge_at(self, x: int, y: int):
        """找鼠标附近的字幕边缘；返回 (index, 'start'/'end')。

        相邻字幕很近时，不按“第一个碰到的块”判断，而是选距离最近的边；
        如果点在块外侧，优先外侧的那条边，避免拖错。
        """
        compact = self.height() < 140
        block_h = self._block_height()
        if not (self.BLOCK_TOP <= y <= self.BLOCK_TOP + block_h):
            return None
        candidates = []
        for index, seg in enumerate(self._segments):
            x0 = self._x(seg.start_time)
            x1 = self._x(seg.end_time)
            for edge, ex in (("start", x0), ("end", x1)):
                distance = abs(x - ex)
                if distance > 9:
                    continue
                inside_block = 0 if x0 <= x <= x1 else 1
                outside = (
                    0
                    if (edge == "start" and x < x0)
                    or (edge == "end" and x > x1)
                    else 1
                )
                candidates.append(
                    (distance, inside_block, outside, index, edge)
                )
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        return candidates[0][3], candidates[0][4]

    # ------------------------------------------------------ 波形上原地改字幕
    def edit_block(self, index: int, translated: bool = False):
        """在波形字幕块上直接改字，不再跳到下面的表格。"""
        if not (0 <= index < len(self._segments)):
            return
        if translated and not (self._multitrack and self._second_editable):
            translated = False
        self._close_block_editor()
        seg = self._segments[index]
        block_h = self._block_height()
        if self._multitrack:
            half = block_h // 2
            text = (seg.translated_text if translated else seg.text) or ""
            height = half
            top = self.BLOCK_TOP + (half if translated else 0)
        else:
            text = seg.text or ""
            lines = max(1, text.count("\n") + 1)
            height = block_h if lines == 1 else min(72, block_h + (lines - 1) * 18)
            top = self.BLOCK_TOP
        x0 = self._x(seg.start_time)
        x1 = self._x(seg.end_time)
        width = max(96, x1 - x0)
        x = max(0, min(x0, self.width() - width))
        width = min(width, max(96, self.width() - x))
        editor = QPlainTextEdit(self)
        editor.setPlainText(text)
        editor.setFrameStyle(0)
        editor.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        editor.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        editor.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        block_font = self._text_font()
        editor.setFont(block_font)
        editor.document().setDefaultFont(block_font)
        text_option = editor.document().defaultTextOption()
        text_option.setAlignment(Qt.AlignCenter)
        editor.document().setDefaultTextOption(text_option)
        vpad = max(
            1, (height - editor.fontMetrics().height()) // 2 - 1
        )
        editor.setStyleSheet(
            "QPlainTextEdit{background:#4A3566;color:#FFFFFF;border:none;"
            "border-radius:4px;padding:%dpx 4px;margin:0px;"
            "selection-background-color:#28F08B;selection-color:#202020;}"
            % vpad
        )
        editor.setGeometry(x, top, width, height)
        editor.installEventFilter(self)
        editor.show()
        editor.setFocus()
        editor.selectAll()
        self._editor = editor
        self._editor_index = index
        self._editor_translated = translated

    def _commit_block_editor(self):
        editor = self._editor
        index = self._editor_index
        if editor is None:
            return
        text = editor.toPlainText()
        translated = self._editor_translated
        self._editor = None
        self._editor_index = -1
        self._editor_translated = False
        try:
            editor.removeEventFilter(self)
            editor.deleteLater()
        except Exception:
            pass
        if 0 <= index < len(self._segments):
            if translated:
                self.blockTranslationEdited.emit(index, text)
            else:
                self.blockTextEdited.emit(index, text)

    def _close_block_editor(self):
        editor = self._editor
        self._editor = None
        self._editor_index = -1
        self._editor_translated = False
        if editor is not None:
            try:
                editor.removeEventFilter(self)
                editor.deleteLater()
            except Exception:
                pass

    def eventFilter(self, obj, event):
        if obj is self._editor:
            if event.type() in (
                QEvent.MouseButtonPress,
                QEvent.MouseButtonDblClick,
                QEvent.MouseButtonRelease,
            ):
                _forward_editor_margin_mouse(obj, event)
                return True
            if event.type() == QEvent.KeyPress:
                key = event.key()
                if key == Qt.Key_Escape:
                    self._close_block_editor()
                    return True
                if key in (Qt.Key_Return, Qt.Key_Enter):
                    mods = event.modifiers()
                    if mods & Qt.ShiftModifier:
                        index = self._editor_index
                        offset = (
                            self._editor.textCursor().position()
                            if self._editor is not None else 0
                        )
                        translated = self._editor_translated
                        self._commit_block_editor()
                        if not translated:
                            self.blockSplitRequested.emit(index, offset)
                        return True
                    if mods & Qt.AltModifier:
                        # 换行改到 Alt+回车
                        if self._editor is not None:
                            self._editor.textCursor().insertText("\n")
                        return True
                    self._commit_block_editor()
                    return True
            elif event.type() == QEvent.FocusOut:
                QTimer.singleShot(0, self._commit_block_editor)
        return super().eventFilter(obj, event)

    def mouseDoubleClickEvent(self, event):
        index = self._block_at(event.x())
        if index >= 0:
            translated = False
            if self._multitrack:
                block_h = self._block_height()
                if event.y() > self.BLOCK_TOP + block_h / 2:
                    if not self._second_editable:
                        # 参考轨只读：双击第二行不进入编辑
                        event.accept()
                        return
                    translated = True
            self.edit_block(index, translated=translated)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            # 一开始拖波形就结束正在进行的原地编辑，
            # 否则编辑框里的文字会跟着波形一起动。
            self.interactionStarted.emit()
            if self._editor is not None:
                self._commit_block_editor()
            if self._range_select_mode:
                if self._duration_ms <= 0:
                    return
                self._scroll_timer.stop()
                self._range_selecting = True
                ms = max(0, min(self._duration_ms, self._ms_at(event.x())))
                self._range_anchor_ms = ms
                self._range_current_ms = ms
                self._retranscribe_range = None
                self.setCursor(Qt.CrossCursor)
                self.update()
                return
        if event.button() == Qt.RightButton:
            index = self._block_at(event.x())
            if index >= 0:
                self.contextMenuRequested.emit(index, event.globalPos())
            return
        if self._duration_ms <= 0:
            return
        compact = self.height() < 140
        block_h = self._block_height()
        if event.y() <= self.BLOCK_TOP + block_h + 4:
            edge = self._edge_at(event.x(), event.y())
            if edge is not None:
                self._drag_index, self._drag_edge = edge
                self._drag_press_x = event.x()
                self._drag_activated = False
                self.setCursor(Qt.SizeHorCursor)
                return
            index = self._block_at(event.x())
            modifiers = event.modifiers()
            if index >= 0:
                if modifiers & (Qt.ControlModifier | Qt.MetaModifier):
                    self._toggle_selection(index)
                    self.seekRequested.emit(self._ms_at(event.x()))
                    return
                if modifiers & Qt.ShiftModifier:
                    self._extend_selection(index)
                    self.seekRequested.emit(self._ms_at(event.x()))
                    return
                # 普通按下：选中这条字幕，准备拖动整条字幕；
                # 松手时若没有拖动，再按原来的点击行为定位。
                self._selected = [index]
                self._selection_anchor = index
                self._block_drag_index = index
                self._block_drag_press_x = event.x()
                self._block_drag_press_ms = self._ms_at(event.x())
                self._block_drag_activated = False
                seg = self._segments[index]
                self._block_drag_orig_start = int(seg.start_time)
                self._block_drag_orig_end = int(seg.end_time)
                self.selectionChanged.emit([index])
                self.update()
                return
            # 字幕块之间的空白：拖出选框批量选择
            self._scroll_timer.stop()
            self._box_selecting = True
            self._box_start = event.pos()
            self._box_end = event.pos()
            self._selected = []
            self.selectionChanged.emit([])
            self.update()
            return
        # 按住播放头拖动：直接拖着声音走（位置跟着鼠标，不等放开）
        if abs(event.x() - self._playhead_x()) <= 9:
            self._head_dragging = True
            self._head_start_ms = self._position_ms
            self._scroll_timer.stop()
            position = self._ms_at(event.x())
            self._position_ms = max(0, position)
            self.scrubStarted.emit(self._position_ms)
            self.update()
            return
        # 空白处按下：拖动波形视野的同时，播放头下面那一帧/那段声音
        # 实时跟随，和剪辑软件一样边拖边预览。
        self._scroll_timer.stop()
        self._panning = True
        self._pan_start_position_ms = self._position_ms
        self._pan_x = event.x()
        self._pan_start_ms = self._view_start_ms
        self._pan_moved = 0
        # 真正拖动起来之后才开始试听，单纯点一下不会先响一声
        self._pan_scrub_started = False
        self._scrubbing = False

    def mouseMoveEvent(self, event):
        if self._range_selecting:
            self._range_current_ms = max(
                0, min(self._duration_ms, self._ms_at(event.x()))
            )
            self.update()
            return
        if self._range_select_mode:
            self.setCursor(Qt.CrossCursor)
            return
        if self._box_selecting:
            self._box_end = event.pos()
            self._selected = self._indices_in_box(
                QRect(self._box_start, self._box_end).normalized()
            )
            self.update()
            return
        if self._head_dragging:
            position = max(0, min(self._duration_ms, self._ms_at(event.x())))
            self._position_ms = position
            # 让播放头停在鼠标下面：只挪视野，不把位置强行拉回中间
            self._view_start_ms = self._clamp_view_start(
                int(position - event.x() / max(1, self.width()) * self._view_span_ms)
            )
            self._scroll_timer.stop()
            self._view_start_f = float(self._view_start_ms)
            self._target_view_start = self._view_start_ms
            self._emit_view()
            self.scrubMoved.emit(position)
            self.update()
            return
        if self._panning:
            delta = event.x() - self._pan_x
            self._pan_moved = max(self._pan_moved, abs(delta))
            self._view_start_ms = self._pan_start_ms - int(
                delta / max(1, self.width()) * self._view_span_ms
            )
            self._clamp_view()
            # 拖动期间直接跟手：清掉旧的滚动补间目标和定时器，防止松手/下一帧
            # 又按旧目标把波形拉回去出现抽搐。
            self._scroll_timer.stop()
            self._view_start_f = float(self._view_start_ms)
            self._target_view_start = self._view_start_ms
            self._emit_view()
            # 只有固定播放头模式才用“视野中心=播放位置”的拖动试听；
            # 非固定模式拖音轨只平移画面，播放头不跟着跑到中间。
            if self._pan_moved >= 4 and self._fixed_playhead:
                if not self._pan_scrub_started:
                    self._pan_scrub_started = True
                    self._scrubbing = True
                    self.scrubStarted.emit(self._center_ms())
                # 让播放位置跟着视野中心实时走，画面和声音一起预览
                self.scrubMoved.emit(self._center_ms())
            self.update()
            return
        if self._block_drag_index >= 0:
            index = self._block_drag_index
            if not (0 <= index < len(self._segments)):
                self._block_drag_index = -1
                return
            if not self._block_drag_activated:
                if abs(event.x() - self._block_drag_press_x) < 3:
                    return
                self._block_drag_activated = True
                self.setCursor(Qt.ClosedHandCursor)
                self.blockMoveStarted.emit(index)
            seg = self._segments[index]
            duration = max(
                100, self._block_drag_orig_end - self._block_drag_orig_start
            )
            delta_ms = self._ms_at(event.x()) - self._block_drag_press_ms
            target_start = self._block_drag_orig_start + delta_ms
            target_start = int(round(target_start / 10.0) * 10)
            lower = (
                0
                if index == 0
                else int(self._segments[index - 1].end_time) + 1
            )
            upper = (
                self._duration_ms
                if index + 1 >= len(self._segments)
                else int(self._segments[index + 1].start_time) - 1
            )
            max_start = upper - duration
            if max_start >= lower:
                new_start = max(lower, min(target_start, max_start))
                seg.start_time = new_start
                seg.end_time = new_start + duration
                self.segmentTimesChanged.emit(index)
            self.update()
            return
        if self._drag_index < 0:
            hit = self._edge_at(event.x(), event.y())
            if hit is not None:
                self.setCursor(Qt.SizeHorCursor)
            elif (
                event.y() <= self.BLOCK_TOP + self._block_height() + 4
                and self._block_at(event.x()) >= 0
            ):
                self.setCursor(Qt.OpenHandCursor)
            else:
                self.setCursor(Qt.PointingHandCursor)
            return
        index = self._drag_index
        if not (0 <= index < len(self._segments)):
            return
        if not self._drag_activated:
            if abs(event.x() - self._drag_press_x) < 3:
                return
            self._drag_activated = True
        seg = self._segments[index]
        value = int(round(self._ms_at(event.x()) / 10.0) * 10)
        if self._drag_edge == "start":
            lower = (
                0
                if index == 0
                else self._segments[index - 1].end_time + 1
            )
            seg.start_time = max(lower, min(value, seg.end_time - 100))
        else:
            upper = (
                self._duration_ms
                if index + 1 >= len(self._segments)
                else self._segments[index + 1].start_time - 1
            )
            seg.end_time = min(upper, max(value, seg.start_time + 100))
        self.segmentTimesChanged.emit(index)
        self.update()

    def mouseReleaseEvent(self, event):
        if self._range_selecting:
            self._range_selecting = False
            ms = max(0, min(self._duration_ms, self._ms_at(event.x())))
            self._range_current_ms = ms
            start, end = sorted((self._range_anchor_ms, ms))
            if end - start < 300:
                self._retranscribe_range = None
                self.seekRequested.emit((start + end) // 2)
                self.setCursor(
                    Qt.CrossCursor
                    if self._range_select_mode
                    else Qt.PointingHandCursor
                )
                self.update()
                return
            self._retranscribe_range = (start, end)
            self.setCursor(Qt.CrossCursor)
            self.update()
            self.rangeSelected.emit(start, end)
            return
        if self._box_selecting:
            self._box_selecting = False
            box = QRect(self._box_start, self._box_end).normalized()
            moved = max(box.width(), box.height())
            if moved < 4:
                # 空白处单击：清除多选，只定位
                self._selected = []
                self._selection_anchor = -1
                self.selectionChanged.emit([])
                self.seekRequested.emit(self._ms_at(event.x()))
                self.update()
                return
            self._selected = self._indices_in_box(box)
            self._selection_anchor = (
                self._selected[0] if self._selected else -1
            )
            self.selectionChanged.emit(list(self._selected))
            self.update()
            return
        if self._head_dragging:
            self._head_dragging = False
            # 拖到哪里就到哪里，拖出波形也不取消
            position = max(0, min(self._duration_ms, self._ms_at(event.x())))
            self._position_ms = position
            self.scrubEnded.emit()
            self.update()
            return
        if self._panning:
            self._panning = False
            moved = max(self._pan_moved, abs(event.x() - self._pan_x))
            scrubbed = self._pan_scrub_started
            self._pan_scrub_started = False
            if moved < 4:
                # 单击空白处：只定位，不试听
                position = self._ms_at(event.x())
                self._position_ms = position
                self.seekRequested.emit(position)
                self._scrubbing = False
                self.update()
                return
            if not self._fixed_playhead:
                # 非固定模式：拖音轨只平移，播放头保持在原来的时间位置
                self._scrubbing = False
                self.update()
                return
            # 拖动结束：停在视野中心（拖动过程中已经实时预览到这里）
            position = self._center_ms()
            self._position_ms = position
            if scrubbed:
                self.scrubMoved.emit(position)
                self.scrubEnded.emit()
            else:
                self.seekRequested.emit(position)
            self._scrubbing = False
            self.update()
            return
        if self._block_drag_index >= 0:
            index = self._block_drag_index
            activated = self._block_drag_activated
            self._block_drag_index = -1
            self._block_drag_activated = False
            self.setCursor(Qt.PointingHandCursor)
            if activated:
                if 0 <= index < len(self._segments):
                    self.segmentTimesChanged.emit(index)
            elif 0 <= index < len(self._segments):
                # 没拖动就是普通点击：按原来的行为选中并定位
                self.segmentSelected.emit(index)
            self.update()
            return
        if self._drag_index >= 0:
            index = self._drag_index
            activated = self._drag_activated
            self._drag_index = -1
            self._drag_edge = ""
            self._drag_activated = False
            self.setCursor(Qt.PointingHandCursor)
            if activated:
                self.segmentTimesChanged.emit(index)
            self.update()

    def wheelEvent(self, event):
        if event.modifiers() & Qt.ControlModifier:
            delta = event.angleDelta().y()
            if delta == 0:
                return
            self.interactionStarted.emit()
            if self._editor is not None:
                self._commit_block_editor()
            factor = 0.8 if delta > 0 else 1.25
            anchor_ms = self._ms_at(event.x())
            ratio = max(0.0, min(1.0, event.x() / max(1, self.width())))
            new_span = int(
                min(
                    self.MAX_SPAN_MS,
                    max(self.MIN_SPAN_MS, self._view_span_ms * factor),
                )
            )
            self._view_span_ms = new_span
            self._view_start_ms = int(anchor_ms - ratio * new_span)
            self._clamp_view()
            self._emit_view()
            self.update()
            event.accept()
            return
        super().wheelEvent(event)


class SubtitleTimelineCanvas(QWidget):
    """全屏波形对照：每行 6-7 条字幕 + 该时间段的波形，上下滚动。"""

    SEGMENTS_PER_ROW = 7
    ROW_H = 130
    TOP = 6
    BLOCK_H = 34
    BLOCK_WAVE_GAP = 6
    WAVE_H = 78

    seekRequested = pyqtSignal(int)
    contextMenuRequested = pyqtSignal(int, QPoint)
    blockTextEdited = pyqtSignal(int, str)
    blockTranslationEdited = pyqtSignal(int, str)
    blockSplitRequested = pyqtSignal(int, int)
    segmentTimesChanged = pyqtSignal(int)
    scrubStarted = pyqtSignal(int)
    scrubMoved = pyqtSignal(int)
    scrubEnded = pyqtSignal()
    zoomChanged = pyqtSignal(float)
    selectionChanged = pyqtSignal(list)

    MIN_ZOOM = 1.0
    MAX_ZOOM = 16.0

    def __init__(self, segments: List[ASRDataSeg], duration_ms: int,
                 peaks: Optional[List[float]] = None, bucket_ms: int = 20,
                 parent=None):
        super().__init__(parent)
        self.segments = list(segments)
        self.duration_ms = max(1, int(duration_ms or 1))
        self._peaks = list(peaks or [])
        self._bucket_ms = max(1, int(bucket_ms or 20))
        self.position_ms = 0
        self._editor: Optional[QPlainTextEdit] = None
        self._editor_index = -1
        self._head_dragging = False
        self._head_row = 0
        self._head_start_ms = 0
        self._drag_index = -1
        self._drag_edge = ""
        self._drag_press_x = 0
        self._drag_activated = False
        self._selected: List[int] = []
        self._selection_anchor = -1
        self._box_selecting = False
        self._box_start = QPoint()
        self._box_end = QPoint()
        self._multitrack = False
        self._second_lines: List[str] = []
        self._second_empty = ""
        self._second_editable = True
        self._editor_translated = False
        self.page = None
        # 全屏波形的横向缩放：只放大时间轴（波形和字幕块），
        # 行数/行高保持不变，始终维持至少 5 行的纵向布局。
        self.zoom = 1.0
        self._h_offset = 0.0
        self._rebuild_rows()
        self.setMinimumWidth(800)
        self.setMinimumHeight(max(1, len(self.rows)) * self.ROW_H)
        self.setMouseTracking(True)

    def _rebuild_rows(self):
        self.rows = [
            self.segments[i:i + self.SEGMENTS_PER_ROW]
            for i in range(0, len(self.segments), self.SEGMENTS_PER_ROW)
        ]
        if not self.rows:
            self.rows = [[]]
        self.row_ranges = []
        for row in self.rows:
            if row:
                start = row[0].start_time
                end = max(row[-1].end_time, start + 1000)
            else:
                start, end = 0, 1000
            self.row_ranges.append((start, end))

    def set_segments(self, segments: List[ASRDataSeg], duration_ms: Optional[int] = None):
        self.segments = list(segments)
        self._selected = [i for i in self._selected if i < len(self.segments)]
        if duration_ms:
            self.duration_ms = max(1, int(duration_ms))
        self._rebuild_rows()
        self.setMinimumHeight(max(1, len(self.rows)) * self.ROW_H)
        self.update()

    def set_multitrack(self, enabled: bool):
        enabled = bool(enabled)
        if enabled == self._multitrack:
            return
        self._multitrack = enabled
        self.update()

    def set_second_lines(self, lines, empty_text: str = ""):
        self._second_lines = list(lines or [])
        self._second_empty = empty_text or ""
        self.update()

    def set_second_editable(self, editable: bool):
        self._second_editable = bool(editable)

    def _block_height(self) -> int:
        return 46 if self._multitrack else self.BLOCK_H

    def _wave_height(self) -> int:
        return 62 if self._multitrack else self.WAVE_H

    def set_viewport_size(self, width: int, height: int):
        width = max(600, int(width))
        self.setMinimumWidth(width)
        self.setMinimumHeight(max(1, len(self.rows)) * self.ROW_H)
        self.resize(width, max(1, len(self.rows)) * self.ROW_H)
        self.update()

    def _peak_at(self, start_ms: int, end_ms: int) -> float:
        if not self._peaks:
            return 0.0
        i0 = max(0, int(start_ms / self._bucket_ms))
        i1 = max(i0 + 1, int(end_ms / self._bucket_ms))
        chunk = self._peaks[i0:i1]
        return max(chunk) if chunk else 0.0

    def set_position(self, ms: int):
        self.position_ms = max(0, int(ms))
        self._follow_position_if_zoomed()
        self.update()

    def _follow_position_if_zoomed(self):
        """放大后播放头不能跑出窗口：靠近边缘时把时间轴向中间推。"""
        if self.zoom <= self.MIN_ZOOM + 1e-6:
            return
        if self._head_dragging or self._panning or not self.row_ranges:
            return
        row = self.row_for_position(self.position_ms)
        begin, visible = self._row_window(row)
        margin = visible * 0.08
        if begin + margin <= self.position_ms <= begin + visible - margin:
            return
        start, end = self.row_ranges[row]
        span = max(1, end - start)
        max_offset = max(0.0, span - visible)
        if max_offset <= 0:
            return
        target_begin = self.position_ms - visible / 2
        self._h_offset = max(0.0, min(1.0, (target_begin - start) / max_offset))

    def _row_window(self, row_index: int):
        """当前缩放/横向偏移下，这一行实际显示的时间窗口。"""
        start, end = self.row_ranges[row_index]
        span = max(1, end - start)
        visible = span / max(1.0, self.zoom)
        max_offset = max(0.0, span - visible)
        begin = start + max(0.0, min(1.0, self._h_offset)) * max_offset
        return begin, max(1.0, visible)

    def _row_x(self, row_index: int, ms: int) -> int:
        begin, visible = self._row_window(row_index)
        return int((ms - begin) / visible * self.width())

    def _row_ms(self, row_index: int, x: int) -> int:
        begin, visible = self._row_window(row_index)
        ratio = max(0.0, min(1.0, x / max(1, self.width())))
        return int(begin + ratio * visible)

    def _row_at(self, y: int) -> int:
        return max(0, min(len(self.rows) - 1, (y - self.TOP) // self.ROW_H))

    def _block_at(self, row_index: int, x: int) -> int:
        base = row_index * self.SEGMENTS_PER_ROW
        for offset, seg in enumerate(self.rows[row_index]):
            x0 = self._row_x(row_index, seg.start_time)
            x1 = self._row_x(row_index, seg.end_time)
            if x0 - 3 <= x <= max(x0 + 3, x1):
                return base + offset
        return -1

    def _edge_at(self, x: int, y: int):
        row_index = self._row_at(y)
        row_y = self.TOP + row_index * self.ROW_H
        if not (row_y <= y <= row_y + self._block_height()):
            return None
        base = row_index * self.SEGMENTS_PER_ROW
        candidates = []
        for offset, seg in enumerate(self.rows[row_index]):
            x0 = self._row_x(row_index, seg.start_time)
            x1 = self._row_x(row_index, seg.end_time)
            for edge, ex in (("start", x0), ("end", x1)):
                distance = abs(x - ex)
                if distance > 10:
                    continue
                inside_block = 0 if x0 <= x <= x1 else 1
                outside = (
                    0
                    if (edge == "start" and x < x0)
                    or (edge == "end" and x > x1)
                    else 1
                )
                candidates.append(
                    (distance, inside_block, outside, base + offset, edge)
                )
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        return candidates[0][3], candidates[0][4]

    def _text_font(self) -> QFont:
        font = QFont("Microsoft YaHei UI")
        # 字幕随着横向放大一起变大，方便校对很短的句子；
        # 上限 20px，保证仍然塞得进 34px 高的字幕块和 5 行布局。
        size = int(round(13 * (max(1.0, self.zoom) ** 0.35)))
        font.setPixelSize(max(13, min(20, size)))
        return font

    def set_zoom(self, zoom: float, anchor_row: Optional[int] = None,
                 anchor_ratio: float = 0.5):
        """横向缩放时间轴，保持行布局不变。

        anchor_row/anchor_ratio 用来把鼠标（或播放头）下面的时间点钉住，
        避免缩放时波形整体乱跳。
        """
        if not self.row_ranges:
            return
        row = 0 if anchor_row is None else int(anchor_row)
        row = max(0, min(len(self.row_ranges) - 1, row))
        ratio = max(0.0, min(1.0, float(anchor_ratio)))
        try:
            anchor_ms = self._row_ms(row, int(ratio * self.width()))
        except Exception:
            anchor_ms = self.row_ranges[row][0]
        new_zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, float(zoom)))
        if abs(new_zoom - self.zoom) < 1e-4:
            return
        self.zoom = new_zoom
        if new_zoom <= self.MIN_ZOOM + 1e-6:
            self._h_offset = 0.0
        else:
            start, end = self.row_ranges[row]
            span = max(1, end - start)
            visible = span / new_zoom
            begin = anchor_ms - ratio * visible
            max_offset = max(0.0, span - visible)
            self._h_offset = (
                0.0 if max_offset <= 0
                else max(0.0, min(1.0, (begin - start) / max_offset))
            )
        self.update()
        self.zoomChanged.emit(self.zoom)

    def zoom_step(self, factor: float, anchor_row: Optional[int] = None,
                  anchor_ratio: float = 0.5):
        self.set_zoom(self.zoom * factor, anchor_row, anchor_ratio)

    def reset_zoom(self):
        self.set_zoom(1.0)

    def pan_by(self, delta: float):
        """Shift+滚轮：在当前缩放级别里左右平移。"""
        if self.zoom <= self.MIN_ZOOM + 1e-6:
            return
        self._h_offset = max(0.0, min(1.0, self._h_offset + float(delta)))
        self.update()

    def wheelEvent(self, event):
        if event.modifiers() & Qt.ControlModifier:
            delta = event.angleDelta().y()
            if delta:
                row = self._row_at(event.y())
                ratio = event.x() / max(1, self.width())
                self.zoom_step(1.25 if delta > 0 else 0.8, row, ratio)
            event.accept()
            return
        if event.modifiers() & Qt.ShiftModifier:
            delta = event.angleDelta().y() or event.angleDelta().x()
            if delta:
                self.pan_by(-0.06 if delta > 0 else 0.06)
            event.accept()
            return
        super().wheelEvent(event)

    def row_for_position(self, ms: int) -> int:
        for index, (start, end) in enumerate(self.row_ranges):
            if start <= ms <= end:
                return index
        # 落在行间空隙：返回最近的一行
        best = 0
        best_dist = None
        for index, (start, end) in enumerate(self.row_ranges):
            dist = 0 if start <= ms <= end else min(abs(ms - start), abs(ms - end))
            if best_dist is None or dist < best_dist:
                best, best_dist = index, dist
        return best

    def row_y(self, row_index: int) -> int:
        return self.TOP + max(0, row_index) * self.ROW_H

    # ------------------------------------------------------ 原地编辑字幕
    def edit_block(self, index: int, translated: bool = False):
        if not (0 <= index < len(self.segments)):
            return
        if translated and not (self._multitrack and self._second_editable):
            translated = False
        self._close_block_editor()
        row_index = index // self.SEGMENTS_PER_ROW
        if not (0 <= row_index < len(self.rows)):
            return
        seg = self.segments[index]
        block_h = self._block_height()
        if self._multitrack:
            half = block_h // 2
            text = (seg.translated_text if translated else seg.text) or ""
            height = half
            top = self.row_y(row_index) + (half if translated else 0)
        else:
            text = seg.text or ""
            height = block_h
            top = self.row_y(row_index)
        x0 = self._row_x(row_index, seg.start_time)
        x1 = self._row_x(row_index, seg.end_time)
        width = max(96, x1 - x0)
        x = max(0, min(x0, self.width() - width))
        width = min(width, max(96, self.width() - x))
        editor = QPlainTextEdit(self)
        editor.setPlainText(text)
        editor.setFrameStyle(0)
        editor.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        editor.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        editor.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        font = self._text_font()
        if self._multitrack:
            font.setPixelSize(min(font.pixelSize(), 15))
        editor.setFont(font)
        editor.document().setDefaultFont(font)
        option = editor.document().defaultTextOption()
        option.setAlignment(Qt.AlignCenter)
        editor.document().setDefaultTextOption(option)
        editor.setStyleSheet(
            "QPlainTextEdit{background:#4A3566;color:#FFFFFF;border:none;"
            "border-radius:4px;padding:%dpx 4px;margin:0px;"
            "selection-background-color:#28F08B;selection-color:#202020;}"
            % (2 if self._multitrack else 5)
        )
        editor.setGeometry(x, top, width, height)
        editor.installEventFilter(self)
        editor.show()
        editor.setFocus()
        editor.selectAll()
        self._editor = editor
        self._editor_index = index
        self._editor_translated = translated

    def _commit_block_editor(self):
        editor = self._editor
        index = self._editor_index
        if editor is None:
            return
        text = editor.toPlainText()
        translated = self._editor_translated
        self._editor = None
        self._editor_index = -1
        self._editor_translated = False
        try:
            editor.removeEventFilter(self)
            editor.deleteLater()
        except Exception:
            pass
        if 0 <= index < len(self.segments):
            if translated:
                self.blockTranslationEdited.emit(index, text)
            else:
                self.blockTextEdited.emit(index, text)

    def _close_block_editor(self):
        editor = self._editor
        self._editor = None
        self._editor_index = -1
        self._editor_translated = False
        if editor is not None:
            try:
                editor.removeEventFilter(self)
                editor.deleteLater()
            except Exception:
                pass

    def eventFilter(self, obj, event):
        if obj is self._editor:
            if event.type() in (
                QEvent.MouseButtonPress,
                QEvent.MouseButtonDblClick,
                QEvent.MouseButtonRelease,
            ):
                _forward_editor_margin_mouse(obj, event)
                return True
            if event.type() == QEvent.KeyPress:
                key = event.key()
                if key == Qt.Key_Escape:
                    self._close_block_editor()
                    return True
                if key in (Qt.Key_Return, Qt.Key_Enter):
                    mods = event.modifiers()
                    if mods & Qt.ShiftModifier:
                        index = self._editor_index
                        offset = (
                            self._editor.textCursor().position()
                            if self._editor is not None else 0
                        )
                        translated = self._editor_translated
                        self._commit_block_editor()
                        if not translated:
                            self.blockSplitRequested.emit(index, offset)
                        return True
                    if mods & Qt.AltModifier:
                        if self._editor is not None:
                            self._editor.textCursor().insertText("\n")
                        return True
                    self._commit_block_editor()
                    return True
            elif event.type() == QEvent.FocusOut:
                QTimer.singleShot(0, self._commit_block_editor)
        return super().eventFilter(obj, event)

    def mouseDoubleClickEvent(self, event):
        row_index = self._row_at(event.y())
        index = self._block_at(row_index, event.x())
        if index >= 0:
            translated = False
            if self._multitrack:
                half = self._block_height() // 2
                if event.y() > self.row_y(row_index) + half:
                    if not self._second_editable:
                        event.accept()
                        return
                    translated = True
            self.edit_block(index, translated=translated)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#1E1E1E"))

        font = self._text_font()
        painter.setFont(font)
        metrics = QFontMetrics(font)
        width = self.width()

        for row_index, row in enumerate(self.rows):
            y = self.TOP + row_index * self.ROW_H
            start, end = self.row_ranges[row_index]
            if self.zoom > self.MIN_ZOOM + 1e-6:
                begin, visible = self._row_window(row_index)
            else:
                begin, visible = start, max(1, end - start)
            block_h = self._block_height()
            wave_h = self._wave_height()
            wave_y = y + block_h + self.BLOCK_WAVE_GAP

            # 波形：与底部波形一致，加粗、像素对齐、关闭抗锯齿
            painter.fillRect(0, wave_y, width, wave_h, QColor("#242424"))
            if self._peaks:
                painter.setRenderHint(QPainter.Antialiasing, False)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#28F08B"))
                cy = wave_y + wave_h / 2
                step = 8
                bar_w = 4.0
                for x in range(0, width, step):
                    t0 = begin + x / max(1, width) * visible
                    t1 = begin + (x + step) / max(1, width) * visible
                    peak = self._peak_at(int(t0), max(int(t0) + 1, int(t1)))
                    half = max(1.5, float(peak * (wave_h - 6) / 2))
                    top = int(round(cy - half))
                    bar_h = max(3, int(round(half * 2)))
                    painter.drawRoundedRect(
                        QRectF(x, top, bar_w, bar_h),
                        bar_w / 2,
                        bar_w / 2,
                    )
            else:
                painter.setRenderHint(QPainter.Antialiasing, True)
                painter.setPen(QColor("#666666"))
                painter.drawText(
                    0, wave_y, width, wave_h,
                    Qt.AlignCenter, "波形生成中…",
                )
            painter.setRenderHint(QPainter.Antialiasing, True)

            # 这一行的字幕
            for offset, seg in enumerate(row):
                x0 = self._row_x(row_index, seg.start_time)
                x1 = self._row_x(row_index, seg.end_time)
                if x1 < -2 or x0 > width + 2:
                    continue
                block_w = max(2, x1 - x0)
                active = seg.start_time <= self.position_ms <= seg.end_time
                index = row_index * self.SEGMENTS_PER_ROW + offset
                selected = index in self._selected
                if selected:
                    brush_color = QColor("#2E6248")
                elif active:
                    brush_color = QColor("#6A4C93")
                else:
                    brush_color = QColor("#3B2F52")
                painter.setBrush(brush_color)
                painter.setPen(
                    QPen(
                        QColor("#28F08B")
                        if (selected or active)
                        else QColor("#6E5A94"),
                        2 if (selected or active) else 1,
                    )
                )
                painter.drawRoundedRect(x0, y, block_w, block_h, 5, 5)
                # 左右边缘抓手，和下方波形保持一致
                handle_w = 4
                handle_color = (
                    QColor("#28F08B")
                    if (selected or active)
                    else QColor("#D8C8F0")
                )
                painter.setPen(Qt.NoPen)
                painter.setBrush(handle_color)
                painter.drawRoundedRect(
                    QRectF(x0 + 1, y + 2, handle_w, block_h - 4),
                    2, 2,
                )
                painter.drawRoundedRect(
                    QRectF(
                        x0 + block_w - handle_w - 1, y + 2,
                        handle_w, block_h - 4,
                    ),
                    2, 2,
                )
                if block_w >= 40:
                    def _one_line(value):
                        value = (value or "").replace("\r\n", "\n")
                        value = value.replace("\r", "\n")
                        return " ".join(value.split("\n"))

                    if self._multitrack:
                        half = block_h // 2
                        first = _one_line(seg.text or "")
                        first = metrics.elidedText(
                            first, Qt.ElideRight, max(0, block_w - 20)
                        )
                        painter.setPen(QColor("#FFFFFF"))
                        painter.drawText(
                            QRect(x0 + 9, y, block_w - 18, half),
                            Qt.AlignVCenter | Qt.AlignLeft,
                            first,
                        )
                        second = (
                            self._second_lines[index]
                            if index < len(self._second_lines)
                            else ""
                        )
                        placeholder = not (second or "").strip()
                        if placeholder:
                            second = self._second_empty or "—"
                        second = _one_line(second)
                        second = metrics.elidedText(
                            second, Qt.ElideRight, max(0, block_w - 20)
                        )
                        painter.setPen(
                            QColor("#8E88A3")
                            if placeholder
                            else QColor("#D6CCEB")
                        )
                        painter.drawText(
                            QRect(
                                x0 + 9, y + half,
                                block_w - 18, block_h - half,
                            ),
                            Qt.AlignVCenter | Qt.AlignLeft,
                            second,
                        )
                    else:
                        text = seg.text or seg.translated_text or ""
                        text = _one_line(text)
                        text = metrics.elidedText(
                            text, Qt.ElideRight, max(0, block_w - 20)
                        )
                        painter.setPen(QColor("#FFFFFF"))
                        painter.drawText(
                            x0 + 9, y, block_w - 18, block_h,
                            Qt.AlignVCenter | Qt.AlignLeft, text,
                        )

            # 播放头只画在当前行（并且要在当前缩放窗口内）
            if start <= self.position_ms <= end:
                px = self._row_x(row_index, self.position_ms)
                if -1 <= px <= width + 1:
                    painter.setPen(QPen(QColor("#FF7A45"), 2))
                    painter.drawLine(px, y, px, y + self.ROW_H - 4)

        if self._box_selecting:
            box = QRect(self._box_start, self._box_end).normalized()
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setPen(QPen(QColor("#28F08B"), 1, Qt.DashLine))
            painter.setBrush(QColor(40, 240, 139, 40))
            painter.drawRect(box)

    def _segment_row(self, index: int) -> int:
        return max(0, index // self.SEGMENTS_PER_ROW)

    def set_selected_indices(self, indices):
        selected = sorted(
            {int(i) for i in (indices or []) if 0 <= int(i) < len(self.segments)}
        )
        if selected == self._selected:
            return
        self._selected = selected
        self.update()

    def selected_indices(self) -> List[int]:
        return list(self._selected)

    def _indices_in_box(self, box: QRect) -> List[int]:
        result = []
        for row_index in range(len(self.rows)):
            y = self.row_y(row_index)
            if y + self._block_height() < box.top() or y > box.bottom():
                continue
            base = row_index * self.SEGMENTS_PER_ROW
            for offset, seg in enumerate(self.rows[row_index]):
                x0 = self._row_x(row_index, seg.start_time)
                x1 = self._row_x(row_index, seg.end_time)
                if x1 >= box.left() and x0 <= box.right():
                    result.append(base + offset)
        return result

    def _toggle_selection(self, index: int):
        selected = list(self._selected)
        if index in selected:
            selected.remove(index)
        else:
            selected.append(index)
        if not selected:
            selected = [index]
        self._selected = sorted(selected)
        self._selection_anchor = index
        self.selectionChanged.emit(list(self._selected))
        self.update()

    def _extend_selection(self, index: int):
        anchor = self._selection_anchor
        if not (0 <= anchor < len(self.segments)):
            anchor = index
        lo, hi = sorted((anchor, index))
        self._selected = list(range(lo, hi + 1))
        self.selectionChanged.emit(list(self._selected))
        self.update()

    def _begin_box(self, event):
        self._head_dragging = False
        self._box_selecting = True
        self._box_start = event.pos()
        self._box_end = event.pos()
        self._selected = []
        self.selectionChanged.emit([])
        self.update()

    def mousePressEvent(self, event):
        row_index = self._row_at(event.y())
        if event.button() == Qt.RightButton:
            index = self._block_at(row_index, event.x())
            if index >= 0:
                self.contextMenuRequested.emit(index, event.globalPos())
            return
        if event.button() != Qt.LeftButton:
            return
        if self._editor is not None:
            self._commit_block_editor()
        # 让全屏弹窗继续接收空格/方向键，而不是焦点留在滚动区
        self.window().setFocus()
        # 全屏里点击字幕/波形：如果正在播放，先暂停，
        # 等用户再点播放才继续；不做声音试听。
        if self.page is not None and self.page._play_state:
            try:
                self.page._set_vlc_paused(True)
            except Exception:
                pass
            self.page._play_state = False

        index = self._block_at(row_index, event.x())
        modifiers = event.modifiers()
        in_band = event.y() <= self.row_y(row_index) + self._block_height()
        # Ctrl/Shift 多选；在字幕行空白处拖出选框也能多选
        if in_band and (modifiers & (Qt.ControlModifier | Qt.MetaModifier | Qt.ShiftModifier)):
            if index >= 0:
                if modifiers & Qt.ShiftModifier:
                    self._extend_selection(index)
                else:
                    self._toggle_selection(index)
            else:
                self._begin_box(event)
            return
        # 先判断有没有点到字幕块边缘，可以拖出入点
        edge = self._edge_at(event.x(), event.y())
        if edge is not None:
            self._drag_index, self._drag_edge = edge
            self._drag_press_x = event.x()
            self._drag_activated = False
            self.setCursor(Qt.SizeHorCursor)
            self.update()
            return

        # 播放头所在的这一行；点到播放头附近就拖播放头，
        # 点波形空白也直接定位并开始拖动，不用先精确点中那 2px 的线。
        active_row = self.row_for_position(self.position_ms)
        head_x = self._row_x(active_row, self.position_ms)
        row_top = self.row_y(active_row)
        in_head_band = row_top <= event.y() <= row_top + self.ROW_H
        if in_head_band and abs(event.x() - head_x) <= 8:
            # 拖播放头优先于“点字幕块跳中点”，否则块太宽永远拖不到头
            position = self._row_ms(active_row, event.x())
            self._head_dragging = True
            self._head_row = active_row
            self._head_start_ms = self.position_ms
            self.position_ms = position
            self.seekRequested.emit(position)
            self.update()
            return

        if index >= 0 and 0 <= index < len(self.segments):
            # 全屏里点字幕块也是点哪里跳哪里；按住拖动同样能移动位置
            position = self._row_ms(row_index, event.x())
            self._head_dragging = True
            self._head_row = row_index
            self._head_start_ms = self.position_ms
            self.position_ms = position
            self.seekRequested.emit(position)
            self.update()
            return

        # 字幕行里的空白：拖出选框批量选择
        if in_band:
            self._begin_box(event)
            return

        position = self._row_ms(row_index, event.x())
        self._head_dragging = True
        self._head_row = row_index
        self._head_start_ms = self.position_ms
        self.position_ms = position
        self.seekRequested.emit(position)
        self.update()

    def mouseMoveEvent(self, event):
        if self._box_selecting:
            self._box_end = event.pos()
            self._selected = self._indices_in_box(
                QRect(self._box_start, self._box_end).normalized()
            )
            self.update()
            return
        if not self._head_dragging and self._drag_index < 0:
            hit = self._edge_at(event.x(), event.y())
            self.setCursor(
                Qt.SizeHorCursor if hit is not None else Qt.ArrowCursor
            )
            return
        if self._head_dragging:
            row = max(0, min(len(self.rows) - 1, self._head_row))
            start, end = self.row_ranges[row]
            position = max(start, min(end, self._row_ms(row, event.x())))
            self.position_ms = position
            self.seekRequested.emit(position)
            self.update()
            return
        if self._drag_index >= 0 and 0 <= self._drag_index < len(self.segments):
            index = self._drag_index
            row = self._segment_row(index)
            if not (0 <= row < len(self.rows)):
                return
            if not self._drag_activated:
                if abs(event.x() - self._drag_press_x) < 3:
                    return
                self._drag_activated = True
            seg = self.segments[index]
            value = int(round(self._row_ms(row, event.x()) / 10.0) * 10)
            if self._drag_edge == "start":
                lower = 0 if index == 0 else self.segments[index - 1].end_time + 1
                seg.start_time = max(lower, min(value, seg.end_time - 100))
            else:
                upper = (
                    self.duration_ms
                    if index + 1 >= len(self.segments)
                    else self.segments[index + 1].start_time - 1
                )
                seg.end_time = min(upper, max(value, seg.start_time + 100))
            self.segmentTimesChanged.emit(index)
            self.update()

    def mouseReleaseEvent(self, event):
        if self._box_selecting:
            self._box_selecting = False
            box = QRect(self._box_start, self._box_end).normalized()
            if max(box.width(), box.height()) < 4:
                self._selected = []
                self._selection_anchor = -1
            else:
                self._selected = self._indices_in_box(box)
                self._selection_anchor = (
                    self._selected[0] if self._selected else -1
                )
            self.selectionChanged.emit(list(self._selected))
            self.update()
            return
        if self._head_dragging:
            self._head_dragging = False
            row = max(0, min(len(self.rows) - 1, self._head_row))
            start, end = self.row_ranges[row]
            # 拖到哪里就到哪里，拖出画布也不取消
            position = max(start, min(end, self._row_ms(row, event.x())))
            self.position_ms = position
            self.seekRequested.emit(position)
            self.update()
            return
        if self._drag_index >= 0:
            index = self._drag_index
            activated = self._drag_activated
            self._drag_index = -1
            self._drag_edge = ""
            self._drag_activated = False
            self.setCursor(Qt.ArrowCursor)
            if activated:
                # 时间改了，行的起止范围也要重算，否则下一句会跑到行外
                self._rebuild_rows()
                self.segmentTimesChanged.emit(index)
            self.update()
            return
        super().mouseReleaseEvent(event)


class FullscreenInspectorDialog(QDialog):
    """全屏波形对照弹窗：只有波形和字幕块。"""

    seekRequested = pyqtSignal(int)

    def __init__(self, segments: List[ASRDataSeg], duration_ms: int,
                 peaks: Optional[List[float]] = None, bucket_ms: int = 20,
                 parent=None, page=None):
        super().__init__(parent)
        self.page = page
        self.duration_ms = max(1, int(duration_ms or 1))
        self._slider_dragging = False
        self.setWindowTitle(self.tr("波形对照字幕"))
        self.setStyleSheet("QDialog{background-color:#1E1E1E;}")
        self.setModal(False)
        # 普通窗口，但要有最小化/最大化/关闭按钮
        self.setWindowFlags(
            Qt.Window
            | Qt.WindowTitleHint
            | Qt.WindowSystemMenuHint
            | Qt.WindowMinMaxButtonsHint
            | Qt.WindowCloseButtonHint
        )
        # 现在是普通窗口，不再全屏铺满；默认给一个适合校对的大小
        self.resize(1280, 820)
        # 最小高度保证纵向至少能看到 5 行（行高 130 + 顶栏/底栏），
        # 缩放只改时间轴，不会把行数或行高挤掉。
        self.setMinimumSize(900, 750)

        self.canvas = SubtitleTimelineCanvas(
            segments, duration_ms, peaks, bucket_ms, self
        )
        self.canvas.page = page
        self.canvas.seekRequested.connect(self.seekRequested.emit)
        self.canvas.zoomChanged.connect(self._on_zoom_changed)
        self._active_row = -1
        if page is not None:
            self.canvas.contextMenuRequested.connect(self._on_context_menu)
            self.canvas.blockTextEdited.connect(self._on_block_text_edited)
            self.canvas.blockTranslationEdited.connect(
                self._on_block_translation_edited
            )
            self.canvas.blockSplitRequested.connect(
                self._on_block_split_requested
            )
            self.canvas.segmentTimesChanged.connect(
                self._on_segment_times_changed
            )
            self.canvas.selectionChanged.connect(self._on_canvas_selection)
        self.setFocusPolicy(Qt.StrongFocus)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        top = QHBoxLayout()
        top.setContentsMargins(16, 8, 16, 8)
        title = QLabel(self.tr("波形对照字幕"), self)
        self.loop_title = title
        title.setStyleSheet("color: white; font-size: 16px; font-weight: 600;")
        top.addWidget(title)
        self.zoom_label = QLabel(self.tr("缩放 1.0×"), self)
        self.zoom_label.setStyleSheet(
            "color:#28F08B;background:transparent;font-size:13px;"
            "font-weight:600;margin-left:14px;"
        )
        top.addWidget(self.zoom_label)
        hint = QLabel(
            self.tr(
                "Ctrl + 滚轮 / Ctrl +/- 缩放波形 · Ctrl+0 还原 · Shift+滚轮 平移 · "
                "拖框/Ctrl 多选 · Del 删除"
            ),
            self,
        )
        hint.setStyleSheet(
            "color:rgba(255,255,255,0.5);background:transparent;font-size:12px;"
            "margin-left:12px;"
        )
        top.addWidget(hint)
        top.addStretch(1)
        close_button = PushButton(self.tr("关闭"), self, icon=FIF.CLOSE)
        close_button.clicked.connect(self.close)
        top.addWidget(close_button)

        header = QWidget(self)
        header.setLayout(top)
        header.setStyleSheet("background-color:#1E1E1E;")
        root.addWidget(header)

        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(False)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        # 深色细滚动条：和软件界面一致，不要 Windows 默认的浅色粗条
        self.scroll.setStyleSheet(
            "QScrollArea{background:#1E1E1E;border:none;}"
            "QScrollBar:vertical{background:transparent;width:6px;"
            "margin:2px 2px 2px 0;border:none;}"
            "QScrollBar::handle:vertical{background:#4A4A4A;"
            "border-radius:3px;min-height:40px;}"
            "QScrollBar::handle:vertical:hover{background:#6A6A6A;}"
            "QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{"
            "height:0px;width:0px;background:none;border:none;}"
            "QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical{"
            "background:transparent;}"
            "QScrollBar::up-arrow:vertical,QScrollBar::down-arrow:vertical{"
            "background:none;border:none;}"
        )
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.canvas)
        root.addWidget(self.scroll, 1)

        # 底部播放条：可拖动，也可从当前播放头位置试听
        bottom = QHBoxLayout()
        bottom.setContentsMargins(16, 6, 16, 10)
        bottom.setSpacing(10)
        self.play_button = PushButton(self.tr("播放"), self, icon=FIF.PLAY)
        self.play_button.clicked.connect(self._toggle_play)
        bottom.addWidget(self.play_button)
        self.slider = Slider(Qt.Horizontal, self)
        self.slider.setRange(0, self.duration_ms)
        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.slider.sliderMoved.connect(self._on_slider_moved)
        self.slider.sliderReleased.connect(self._on_slider_released)
        bottom.addWidget(self.slider, 1)
        self.time_label = QLabel("00:00:00,000", self)
        self.time_label.setStyleSheet(
            "color: rgba(255,255,255,0.65); background: transparent;"
        )
        bottom.addWidget(self.time_label)
        root.addLayout(bottom)

    def _toggle_play(self):
        if self.page is None:
            return
        self.page.toggle_play()
        self.play_button.setText(
            self.tr("暂停") if self.page._play_state else self.tr("播放")
        )

    def _on_slider_pressed(self):
        self._slider_dragging = True
        if self.page is not None:
            self.page._on_scrub_started(int(self.slider.value()))

    def _on_slider_moved(self, value: int):
        self.canvas.set_position(value)
        self.time_label.setText(_format_ms(value))
        if self.page is not None:
            self.page._on_scrub_moved(int(value))

    def _on_slider_released(self):
        self._slider_dragging = False
        if self.page is not None:
            self.page._on_scrub_ended()
        self.play_button.setText(
            self.tr("暂停") if self.page and self.page._play_state else self.tr("播放")
        )

    def _on_block_text_edited(self, index: int, text: str):
        if self.page is not None:
            self.page._on_wave_block_edited(index, text)
            self.refresh()

    def _on_block_translation_edited(self, index: int, text: str):
        if self.page is not None:
            self.page._on_wave_translation_edited(index, text)
            self.refresh()

    def _on_block_split_requested(self, index: int, offset: int):
        if self.page is not None:
            self.page._on_block_split_requested(index, offset)
            self.refresh()

    def _on_segment_times_changed(self, index: int):
        if self.page is not None:
            self.page._on_waveform_times_changed(index)

    def set_position(self, ms: int):
        self.canvas.set_position(ms)
        self.time_label.setText(_format_ms(ms))
        if self.page is not None:
            self.play_button.setText(
                self.tr("暂停") if self.page._play_state else self.tr("播放")
            )
        if not self._slider_dragging:
            self.slider.blockSignals(True)
            self.slider.setValue(max(0, min(self.duration_ms, int(ms))))
            self.slider.blockSignals(False)
        # 只有播放时才自动滚到当前行；暂停后手动点选/拖动不改变滚动位置
        if self.isVisible() and self.page is not None and self.page._play_state:
            row = self.canvas.row_for_position(int(ms))
            if row != self._active_row:
                self._active_row = row
                bar = self.scroll.verticalScrollBar()
                viewport_h = max(1, self.scroll.viewport().height())
                target = (
                    self.canvas.row_y(row)
                    + self.canvas.ROW_H // 2
                    - viewport_h // 2
                )
                bar.setValue(
                    max(bar.minimum(), min(bar.maximum(), int(target)))
                )

    def _on_zoom_changed(self, zoom: float):
        self.zoom_label.setText(self.tr("缩放 {:.1f}×").format(zoom))

    def _fit_canvas(self):
        self.canvas.set_viewport_size(
            self.scroll.viewport().width(),
            self.scroll.viewport().height(),
        )
        # 只允许纵向滚动；避免自动跟随把画布横向推偏，左边字幕被切掉
        self.scroll.horizontalScrollBar().setValue(0)

    def _on_context_menu(self, index: int, pos):
        if self.page is not None:
            self.page.show_block_menu(index, pos, parent=self, refresh=self.refresh)

    def _on_canvas_selection(self, rows):
        if self.page is not None:
            self.page.select_rows_from_waveform(rows)

    def refresh(self):
        if self.page is not None:
            self.canvas.set_segments(self.page.segments, self.page.waveform._duration_ms)
            self.page._sync_multitrack_widget(self.canvas)
            self.canvas.set_position(self.page.waveform._position_ms)
            self.canvas.set_selected_indices(self.page.selected_rows())
            self._active_row = -1
            self._fit_canvas()

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self._fit_canvas)
        QTimer.singleShot(0, self.setFocus)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        QTimer.singleShot(0, self._fit_canvas)

    def _zoom_from_keyboard(self, factor: float):
        """Ctrl +/- 缩放波形：以当前播放头（否则行中间）为锚点。"""
        canvas = self.canvas
        if not canvas.row_ranges:
            return
        position = int(canvas.position_ms)
        row = canvas.row_for_position(position)
        begin, visible = canvas._row_window(row)
        ratio = (position - begin) / max(1.0, visible)
        if not (0.0 <= ratio <= 1.0):
            ratio = 0.5
        canvas.zoom_step(factor, row, ratio)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close()
            return
        if (
            event.key() == Qt.Key_Delete
            and not event.modifiers()
            and self.page is not None
            and self.canvas._editor is None
            and not self.page._is_text_editing()
        ):
            self.page.delete_selected_rows()
            self.refresh()
            return
        if event.key() == Qt.Key_Z and event.modifiers() & Qt.ControlModifier and self.page is not None:
            self.page.undo()
            self.refresh()
            return
        if event.modifiers() & Qt.ControlModifier:
            if event.key() in (Qt.Key_Plus, Qt.Key_Equal):
                self._zoom_from_keyboard(1.25)
                return
            if event.key() in (Qt.Key_Minus, Qt.Key_Underscore):
                self._zoom_from_keyboard(0.8)
                return
            if event.key() == Qt.Key_0:
                self.canvas.reset_zoom()
                return
        if event.key() == Qt.Key_Space and not event.modifiers():
            self._toggle_play()
            return
        if (
            event.key() in (Qt.Key_Left, Qt.Key_Right)
            and not event.modifiers()
            and self.page is not None
        ):
            self.page.step_frame(-1 if event.key() == Qt.Key_Left else 1)
            return
        if (
            event.key() in (Qt.Key_Return, Qt.Key_Enter)
            and event.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier)
            and self.page is not None
        ):
            self.page.split_row_with_dialog(self.page.current_row)
            self.refresh()
            return
        super().keyPressEvent(event)


class TimelineAlignThread(QThread):
    """后台运行小型强制对齐模型，避免长时间卡住界面。"""

    progress = pyqtSignal(int, int, str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, segments, media_path: str, duration_ms: int, parent=None):
        super().__init__(parent)
        self._items = [
            (seg.text or "", int(seg.start_time), int(seg.end_time))
            for seg in segments
        ]
        self.media_path = media_path
        self.duration_ms = int(duration_ms or 0)
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            from videocaptioner.core.asr.asr_data import ASRDataSeg

            items = [
                ASRDataSeg(text, start, end)
                for text, start, end in self._items
            ]
            result = compute_model_alignment(
                items,
                self.media_path,
                duration_ms=self.duration_ms,
                progress=lambda done, total, msg: self.progress.emit(
                    done, total, msg
                ),
                cancel=lambda: self._cancelled,
            )
            self.done.emit(result)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class SemanticSplitThread(QThread):
    """后台运行语义拆分模型，避免界面卡住。"""

    progress = pyqtSignal(int, int, str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, texts: List[str], max_words: int, parent=None):
        super().__init__(parent)
        self._texts = list(texts)
        self.max_words = int(max_words)
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            from videocaptioner.core.asr.asr_data import ASRDataSeg

            segments = [
                ASRDataSeg(text or "", 0, 0) for text in self._texts
            ]
            result = split_subtitles_by_semantics(
                segments,
                self.max_words,
                progress=lambda done, total, msg: self.progress.emit(
                    done, total, msg
                ),
                cancel=lambda: self._cancelled,
            )
            self.done.emit(result)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class HallucinationDetectThread(QThread):
    """后台检测片尾疑似幻觉字幕；只分析副本，不改动检查页字幕。"""

    done = pyqtSignal(int, object)
    failed = pyqtSignal(int, str)

    def __init__(self, generation: int, segments, audio_path, parent=None):
        super().__init__(parent)
        self.generation = generation
        self._segments = [
            ASRDataSeg(seg.text or "", int(seg.start_time), int(seg.end_time))
            for seg in segments
        ]
        self.audio_path = audio_path

    def run(self):
        try:
            hits = detect_trailing_hallucinations(
                self._segments, audio_path=self.audio_path
            )
            self.done.emit(self.generation, hits)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(self.generation, f"{type(exc).__name__}: {exc}")


class RetranscribeThread(QThread):
    """提取波形选区音频并用当前转录设置重新识别。"""

    progress = pyqtSignal(int, str)
    done = pyqtSignal(int, int, object)
    failed = pyqtSignal(int, int, str)

    def __init__(self, media_path, start_ms, end_ms, config, parent=None):
        super().__init__(parent)
        self.media_path = str(media_path)
        self.start_ms = int(start_ms)
        self.end_ms = int(end_ms)
        self.config = config
        self._cancel_token = None

    def cancel(self):
        token = self._cancel_token
        if token is not None:
            token.cancel()

    def run(self):
        from videocaptioner.core.asr.transcribe import transcribe
        from videocaptioner.core.utils.cancellation import (
            CancelToken,
            CancelledError,
        )

        wav_path = None
        try:
            self._cancel_token = CancelToken()
            ffmpeg = ffmpeg_path()
            if not ffmpeg:
                raise RuntimeError("找不到 ffmpeg，无法提取选区音频")
            fd, wav_path = tempfile.mkstemp(
                suffix=".wav", prefix="vc_retranscribe_"
            )
            os.close(fd)
            duration = max(0.05, (self.end_ms - self.start_ms) / 1000.0)
            cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{self.start_ms / 1000.0:.3f}",
                "-t",
                f"{duration:.3f}",
                "-i",
                self.media_path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                wav_path,
            ]
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=creationflags,
                timeout=120,
            )
            if self._cancel_token.cancelled:
                raise CancelledError("任务已取消")
            if (
                proc.returncode != 0
                or not Path(wav_path).is_file()
                or Path(wav_path).stat().st_size <= 44
            ):
                detail = (proc.stderr or "").strip()[:200]
                raise RuntimeError("提取选区音频失败" + (f"：{detail}" if detail else ""))

            self.progress.emit(8, "正在识别选区语音…")

            def on_progress(value, message):
                self.progress.emit(
                    8 + int(max(0, min(100, value)) * 0.9),
                    message or "正在重新转录…",
                )

            data = transcribe(
                wav_path,
                self.config,
                callback=on_progress,
                cancel_token=self._cancel_token,
            )
            results = []
            for seg in data.segments:
                text = (seg.text or "").strip()
                if not text:
                    continue
                start = max(
                    self.start_ms,
                    min(self.end_ms, self.start_ms + int(seg.start_time)),
                )
                end = max(
                    self.start_ms,
                    min(self.end_ms, self.start_ms + int(seg.end_time)),
                )
                if end <= start:
                    end = min(self.end_ms, start + 100)
                if end <= start:
                    continue
                results.append((text, start, end))
            if not results:
                raise RuntimeError("选区内未识别到语音")
            results.sort(key=lambda item: (item[1], item[2]))
            self.progress.emit(100, "重新转录完成")
            self.done.emit(self.start_ms, self.end_ms, results)
        except CancelledError:
            self.failed.emit(self.start_ms, self.end_ms, "已取消")
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(
                self.start_ms, self.end_ms, str(exc) or type(exc).__name__
            )
        finally:
            try:
                if wav_path:
                    Path(wav_path).unlink(missing_ok=True)
            except Exception:
                pass


class RetranscribePreviewDialog(MessageBoxBase):
    """局部重转录预览：对比原字幕与重新识别结果，确认后才替换。"""

    def __init__(self, start_ms, end_ms, old_segments, new_segments, parent=None):
        super().__init__(parent)
        self.titleLabel = BodyLabel(self.tr("重新转录预览"), self)
        self.range_label = CaptionLabel(
            self.tr("选区：{0} → {1}").format(
                _format_ms(start_ms), _format_ms(end_ms)
            ),
            self,
        )
        self.range_label.setStyleSheet("color: rgba(128,128,128,0.9);")

        if old_segments:
            old_title = self.tr("原字幕（将替换 {0} 条）").format(
                len(old_segments)
            )
        else:
            old_title = self.tr("原字幕（选区内没有字幕，将插入新字幕）")
        self.old_title = BodyLabel(old_title, self)
        self.old_edit = PlainTextEdit(self)
        self.old_edit.setReadOnly(True)
        self.old_edit.setMinimumHeight(120)
        self.old_edit.setPlainText(
            "\n".join(
                "{0} → {1}  {2}".format(
                    _format_ms(seg.start_time),
                    _format_ms(seg.end_time),
                    seg.text or "",
                )
                for seg in old_segments
            )
            or self.tr("（无）")
        )

        self.new_title = BodyLabel(
            self.tr("重新转录结果（{0} 条）").format(len(new_segments)), self
        )
        self.new_edit = PlainTextEdit(self)
        self.new_edit.setReadOnly(True)
        self.new_edit.setMinimumHeight(120)
        self.new_edit.setPlainText(
            "\n".join(
                "{0} → {1}  {2}".format(
                    _format_ms(seg.start_time),
                    _format_ms(seg.end_time),
                    seg.text or "",
                )
                for seg in new_segments
            )
            or self.tr("（无）")
        )

        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self.range_label)
        self.viewLayout.addWidget(self.old_title)
        self.viewLayout.addWidget(self.old_edit)
        self.viewLayout.addWidget(self.new_title)
        self.viewLayout.addWidget(self.new_edit)
        hint = CaptionLabel(
            self.tr("确认后会用识别结果替换选区内的字幕并清空对应译文；可用 Ctrl+Z 撤回。"),
            self,
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: rgba(128,128,128,0.9);")
        self.viewLayout.addWidget(hint)
        self.viewLayout.setSpacing(8)
        self.widget.setMinimumWidth(620)
        self.yesButton.setText(
            self.tr("替换字幕") if old_segments else self.tr("插入字幕")
        )
        self.cancelButton.setText(self.tr("取消"))


class SubtitleInspectorPage(QWidget):
    """主窗口内的精准检查页面（不是弹窗）。"""

    backRequested = pyqtSignal()
    positionChanged = pyqtSignal(int)

    def __init__(self, subtitle_path: Optional[str] = None,
                 video_path: Optional[str] = None, parent=None):
        super().__init__(parent)
        self.subtitle_path = str(subtitle_path) if subtitle_path else ""
        self.video_path = video_path if video_path and Path(video_path).is_file() else None
        # 记住上次关窗时的播放位置，下次打开同一份素材直接回到那里
        self._resume_position_ms = self._load_resume_position()
        self.layout = cfg.subtitle_layout.value
        self.line_limit = int(cfg.max_line_length.value or 25)
        self._derived_from_words = False

        if self.subtitle_path and Path(self.subtitle_path).is_file():
            self.asr_data = self._read_subtitle(self.subtitle_path)
        else:
            self.asr_data = ASRData([])

        self.segments: List[ASRDataSeg] = self.asr_data.segments
        self.current_row = 0
        self._selected_rows: List[int] = []
        self._table_click_modifiers = Qt.NoModifier
        # 播放时当前字幕的缓存下标：正常播放时只往前/后挪一两步，
        # 不用每帧把几千条字幕全扫一遍。
        self._play_seg_index = -1
        self._highlighted_rows = set()
        self._banned_hits_by_row = {}
        self._hallucination_rows = {}
        self._hallucination_generation = 0
        # 多轨校对：双语（原文+译文）/ 参考轨（主轨+第二份只读字幕）
        try:
            self._multitrack = bool(cfg.inspector_multitrack.value)
        except Exception:
            self._multitrack = False
        try:
            self._multitrack_mode = int(cfg.inspector_multitrack_mode.value)
        except Exception:
            self._multitrack_mode = 0
        self._multitrack_mode = max(0, min(1, self._multitrack_mode))
        self._reference_path = ""
        self._reference_segments: List[ASRDataSeg] = []
        # 打开字幕时的初始状态，用于「恢复初始状态」
        self._initial_state: Optional[str] = None
        self._syncing = False
        self._dirty = False
        self._draft_timer = QTimer(self)
        self._draft_timer.setSingleShot(True)
        self._draft_timer.timeout.connect(self._write_draft)
        self._draft_due = None
        self._draft = InspectorDraft(self.subtitle_path, self.video_path)
        self._draft_pending = True
        self._loop_row = None
        self._loop_until = 0
        self._issue_timer = QTimer(self)
        self._issue_timer.setSingleShot(True)
        self._issue_timer.timeout.connect(self._refresh_issues)
        self._last_user_edit_time = 0.0
        self._history: List[str] = []
        self._last_history_time = 0.0
        self._wave_thread: Optional[WaveformThread] = None
        self._wave_cache_path: Optional[Path] = None
        self._peaks: List[float] = []
        self._bucket_ms = 20
        self._semantic_gap_sec: float = 0.8
        self._semantic_gap_list: List[tuple] = []
        self._fullscreen_dialog: Optional[FullscreenInspectorDialog] = None
        self.video = None
        self._video_primed = False
        self._priming = False
        self._prime_target_ms = 0
        self._play_state = False
        self._reverse_playing = False
        self._last_reverse_seek = 0.0
        self._pause_muted_by_us = False
        self._overlay_suppressed = False
        self._overlay_current = None
        self._active_menu = None
        self.subtitle_overlay = None
        self._win_filter_installed = False
        self._app_filter_installed = False
        self._preview_spu_id = -1
        self._last_ass_add = 0.0
        self._ass_reload_timer = QTimer(self)
        self._ass_reload_timer.setSingleShot(True)
        self._ass_reload_timer.setInterval(260)
        self._ass_reload_timer.timeout.connect(self._rebuild_preview_ass)
        self._scrubbing = False
        self._scrub_preview_enabled = True
        self._align_thread: Optional[TimelineAlignThread] = None
        self._semantic_split_thread: Optional[SemanticSplitThread] = None
        self._hallucination_thread: Optional[HallucinationDetectThread] = None
        self._retranscribe_thread: Optional[RetranscribeThread] = None
        self._retranscribe_range_mode = False
        self._retranscribe_preview_data = None
        self._scrub_was_playing = False
        self._scrub_target_ms = 0
        self._last_scrub_time = 0.0
        self._last_scrub_move = 0.0
        self._scrub_paused = False
        self._scrub_seek_pending = False
        self._last_scrub_seek_ms = -1
        self._scrub_audio_engine = ScrubAudioEngine(self)
        self._scrub_audio_process = None
        # 音频/画面 seek 节流：波形仍跟着每个鼠标事件走，
        # 但 QAudioOutput 和 VLC 不要每个事件都重启，否则快速拖动会卡。
        self._scrub_audio_pending = False
        self._scrub_audio_timer = QTimer(self)
        self._scrub_audio_timer.setInterval(30)
        self._scrub_audio_timer.timeout.connect(self._scrub_audio_tick)
        # PR 式拖动：按住期间每 40ms 回到鼠标所在位置，声音不会自己往后跑
        self._scrub_timer = QTimer(self)
        self._scrub_timer.setInterval(30)
        self._scrub_timer.timeout.connect(self._scrub_tick)
        # 播放时让字幕列表慢慢滚到当前句，而不是瞬间跳过去
        self._follow_scroll_target = None
        self._follow_scroll_timer = QTimer(self)
        self._follow_scroll_timer.setInterval(16)
        self._follow_scroll_timer.timeout.connect(self._follow_scroll_tick)
        # 窗口移动/最大化和视频区域变化时，让染色字幕窗跟着走
        self._overlay_timer = QTimer(self)
        self._overlay_timer.setInterval(120)
        self._overlay_timer.timeout.connect(self._sync_overlay_position)
        self._overlay_timer.start()
        # VLC 每 100ms 才报一次位置；这里按毫秒自己补间，波形和卡拉OK才丝滑
        self._vlc_position_ms = self._resume_position_ms
        self._vlc_time = time.monotonic()
        # 暂停/弹窗/切页时把播放器对齐到界面位置，短时间内忽略旧报点
        self._position_guard_until = 0.0
        # seek 后目标位置：播放器异步返回旧位置时忽略，直到真正到位
        self._seek_target_ms: Optional[int] = None
        self._play_clock = QTimer(self)
        self._play_clock.setTimerType(Qt.PreciseTimer)
        self._play_clock.setInterval(_screen_frame_interval())
        self._play_clock.timeout.connect(self._play_clock_tick)
        self._play_clock.start()
        # 窗口宽度变化后重新计算自动换行行高
        self._compact_time_columns = False
        self._fit_rows_timer = QTimer(self)
        self._fit_rows_timer.setSingleShot(True)
        self._fit_rows_timer.setInterval(160)
        self._fit_rows_timer.timeout.connect(self._on_resize_fit_rows)
        self.fps = get_video_fps(self.video_path) if self.video_path else 25.0

        self.setObjectName("SubtitleInspectorPage")
        self.setAttribute(Qt.WA_StyledBackground, True)
        from qfluentwidgets import qconfig
        self._apply_page_theme()
        qconfig.themeChangedFinished.connect(self._apply_page_theme)

        self.setAcceptDrops(True)
        self._build_ui()
        self._load_data()
        self._capture_initial_state()
        self._setup_video()
        self._start_waveform()
        if self.video_path:
            # 首次进入直接居中到播放头，不要从最左侧滑入
            self.waveform.set_position(self._resume_position_ms)
            if self._resume_position_ms > 0:
                # 等播放器初始化完成后再恢复画面和播放头
                QTimer.singleShot(900, self._restore_resume_position)
        self._update_empty_state()

    def _apply_page_theme(self):
        from qfluentwidgets import isDarkTheme

        dark = isDarkTheme()
        background = "#202020" if dark else "#f3f3f3"
        self._page_bg = background
        self._dim_text = (
            "rgba(255,255,255,0.45)" if dark else "rgba(0,0,0,0.45)"
        )
        self._dimmer_text = (
            "rgba(255,255,255,0.40)" if dark else "rgba(0,0,0,0.40)"
        )
        self.setStyleSheet(
            f"SubtitleInspectorPage{{background:{background};}}"
        )

        if not hasattr(self, "video_holder"):
            return
        for label in (self.path_label, self.reference_label, self.video_placeholder):
            label.setStyleSheet(f"color: {self._dim_text};")
        for label in (self.hint_label, self.multitrack_hint):
            label.setStyleSheet(f"color: {self._dimmer_text};")
        self.empty_label.setStyleSheet(
            f"color:{self._dim_text};background:transparent;font-size:15px;"
        )
        self.video_holder.setStyleSheet(f"background-color:{background};border:none;border-radius:0;")
        if self.video is not None:
            self.video.videoWidget.setStyleSheet(f"background:{background};border:none;outline:none;")

    def _resume_key(self) -> str:
        raw = f"{self.video_path or ''}|{self.subtitle_path or ''}"
        return "inspector/positions/" + hashlib.md5(
            raw.encode("utf-8")
        ).hexdigest()[:16]

    def _load_resume_position(self) -> int:
        try:
            value = QSettings(
                "VideoCaptioner", "SubtitleInspector"
            ).value(self._resume_key(), 0)
            return max(0, int(value or 0))
        except Exception:
            return 0

    def _save_resume_position(self):
        if not self.video_path or self.video is None:
            return
        try:
            position = int(getattr(self.waveform, "_position_ms", 0))
            settings = QSettings("VideoCaptioner", "SubtitleInspector")
            settings.setValue(self._resume_key(), position)
            settings.sync()
        except Exception:
            pass

    def _restore_resume_position(self):
        if self.video is None or self._resume_position_ms <= 0:
            return
        position = self._resume_position_ms
        try:
            duration = int(self.video.vlc_player.duration())
            if duration > 0:
                position = min(position, max(0, duration - 1))
        except Exception:
            pass
        self.seek_to(position)
        self.waveform.focus_on(position, position + 1000)
        for row, seg in enumerate(self.segments):
            if seg.start_time <= position <= seg.end_time:
                self.select_row(row, seek=False)
                break
        self._update_overlay(position)

    def _read_subtitle(self, path: str) -> ASRData:
        """读取字幕；逐词原始字幕会先按句合并。"""
        data = ASRData.from_subtitle_file(path)
        self._derived_from_words = False
        if len(data.segments) >= 20 and data.is_word_timestamp():
            try:
                from videocaptioner.core.split.split import SubtitleSplitter

                splitter = SubtitleSplitter(
                    thread_num=1,
                    model="",
                    max_word_count_cjk=self.line_limit,
                    max_word_count_english=self.line_limit,
                    rules_only=True,
                )
                merged = splitter.split_subtitle(data)
                if merged is not None and merged.segments:
                    data = merged
                    self._derived_from_words = True
            except Exception:
                self._derived_from_words = False
        return data

    # ------------------------------------------------------------------ 导入
    def import_subtitle(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("导入字幕"),
            "",
            self.tr("字幕文件 (*.srt *.ass *.vtt)"),
        )
        if path:
            self.load_subtitle(path)

    def import_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("导入视频"),
            "",
            self.tr("视频文件 (*.mp4 *.mkv *.mov *.avi *.webm *.flv)"),
        )
        if path:
            self._replace_video(path)

    def import_audio(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("导入音频"),
            "",
            self.tr("音频文件 (*.wav *.mp3 *.m4a *.flac *.aac *.ogg *.opus)"),
        )
        if path:
            self._replace_video(path)

    def import_media(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("导入视频或音频"),
            "",
            self.tr(
                "视频/音频 (*.mp4 *.mkv *.mov *.avi *.webm *.flv *.wav *.mp3 "
                "*.m4a *.flac *.aac *.ogg *.opus)"
            ),
        )
        if path:
            self._replace_video(path)

    def _position_empty_label(self):
        if not hasattr(self, "empty_label"):
            return
        vp = self.table.viewport()
        self.empty_label.setGeometry(0, 0, vp.width(), vp.height())
        self.empty_label.raise_()

    def _update_empty_state(self):
        has_subs = bool(self.segments)
        if hasattr(self, "empty_label"):
            self.empty_label.setVisible(not has_subs)
            if not has_subs:
                self._position_empty_label()
        if hasattr(self, "video_placeholder"):
            self.video_placeholder.setVisible(self.video is None)
            if self.video is None:
                self._fit_video_widget()

    def dragEnterEvent(self, event):
        if not event.mimeData().hasUrls():
            event.ignore()
            return
        allowed = (
            ".srt", ".ass", ".vtt",
            ".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv",
            ".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".opus",
        )
        for url in event.mimeData().urls():
            if Path(url.toLocalFile()).suffix.lower() in allowed:
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            suffix = Path(path).suffix.lower()
            if suffix in (".srt", ".ass", ".vtt"):
                self.load_subtitle(path)
            elif Path(path).is_file():
                self._replace_video(path)
        event.acceptProposedAction()

    def load_subtitle(self, path: str):
        self._finish_table_edit()
        self._flush_draft()
        self._reset_retranscribe_for_new_data()
        if self._draft_due is not None:
            return
        data = self._read_subtitle(str(path))
        self.subtitle_path = str(path)
        self.asr_data = data
        self._draft = InspectorDraft(self.subtitle_path, self.video_path)
        self._draft_pending = True
        self._last_history_time = 0
        self.title.setToolTip("")
        self.issue_filter.setCurrentIndex(0)
        self.segments = self.asr_data.segments
        self.current_row = 0
        self._selected_rows = []
        self._history.clear()
        self._dirty = False
        self._update_path_label()
        self._rebuild_all()
        self._capture_initial_state()
        if self.segments:
            self.select_row(0, seek=False)
        # 导入新字幕也从素材第一帧开始，不要沿用之前的播放位置
        self.seek_to(0)
        self._offer_draft()
        self._update_title()
        self._update_empty_state()
        if self._derived_from_words:
            InfoBar.info(
                self.tr("已按句合并"),
                self.tr("原始字幕是逐词时间戳，这里按句合并显示；保存后会写成句子级字幕。"),
                duration=5000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )

    def _replace_video(self, path: str):
        if getattr(self, "subtitle_overlay", None) is not None:
            try:
                self.subtitle_overlay.hide()
                self.subtitle_overlay.deleteLater()
            except Exception:
                pass
            self.subtitle_overlay = None
        if self.video is not None:
            try:
                self.video.stop()
            except Exception:
                pass
            self.video.setParent(None)
            self.video.deleteLater()
            self.video = None
        old_layout = self.video_holder.layout()
        if old_layout is not None:
            while old_layout.count():
                item = old_layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.setParent(None)
                    widget.deleteLater()
            old_layout.deleteLater()
        self.video_placeholder.show()
        self._stop_loop()
        self._reset_retranscribe_for_new_data()
        self._invalidate_hallucinations()
        for row in range(self.table.rowCount()):
            if row not in getattr(self, "_highlighted_rows", set()):
                self._reset_row_style(row)
        self.video_path = path if Path(path).is_file() else None
        if not self.subtitle_path and not self._dirty:
            self._draft = InspectorDraft(None, self.video_path)
            self._draft_pending = True
            QTimer.singleShot(0, self._offer_draft)
        self._video_primed = False
        self._play_state = False
        self.fps = get_video_fps(self.video_path) if self.video_path else 25.0
        self._overlay_current = None
        # 换视频/音频了，参考轨不再对应，清掉避免张冠李戴
        self._reference_path = ""
        self._reference_segments = []
        self._update_multitrack_bar()
        self._peaks = []
        self.waveform.set_peaks([], 20)
        self.waveform.set_duration(0)
        # 新导入的视频/音频从波形第一帧开始，不要沿用上一份素材的播放位置，
        # 也不要为了出第一帧自动跑到第一条字幕的位置。
        self.waveform.reset_view()
        self._vlc_position_ms = 0
        self._vlc_time = time.monotonic()
        self._prime_target_ms = 0
        self._resume_position_ms = 0
        self._setup_video()
        self._start_waveform()
        # 新素材时长就绪后立即把 0 秒放到播放头正中间
        self.waveform.set_position(0)
        self._update_empty_state()

    def _update_path_label(self):
        if not hasattr(self, "path_label"):
            return
        text = self.subtitle_path or self.tr("未加载字幕")
        width = max(20, self.path_label.width() - 2)
        elided = self.path_label.fontMetrics().elidedText(
            text, Qt.ElideMiddle, width
        )
        if self.path_label.text() != elided:
            self.path_label.setText(elided)
        self.path_label.setToolTip(self.subtitle_path or text)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        root = QVBoxLayout(self)
        self._review_layout = root
        root.setContentsMargins(24, 16, 24, 16)
        root.setSpacing(10)

        # 顶部：返回 + 标题 + 路径 + 全部操作/保存按钮同一行靠右
        top_bar = HeaderBar(self, 6, 6)
        self.top_bar = top_bar
        self.back_button = PushButton(self.tr("返回"), self, icon=FIF.RETURN)
        self.back_button.clicked.connect(self.maybe_back)
        top_bar.addLead(self.back_button)

        self.title = TitleLabel(self.tr("精准检查字幕"), self)
        top_bar.addLead(self.title)
        self.path_label = CaptionLabel(
            self.subtitle_path or self.tr("未加载字幕"), self
        )
        self.path_label.setStyleSheet(f"color: {self._dim_text};")
        self.path_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Preferred
        )
        self.path_label.setMinimumWidth(0)
        self.path_label.setToolTip(self.subtitle_path or "")
        top_bar.setPathLabel(self.path_label)

        self.align_button = PushButton(
            self.tr("校正时间轴"), self, icon=FIF.ALIGNMENT
        )
        self.align_button.setToolTip(
            self.tr(
                "用本地小型强制对齐模型（CavaAlign / TinyAligner）根据"
                "字幕文字和音频重新对齐每条字幕的时间（可用 Ctrl+Z 撤回）"
            )
        )
        self.align_button.clicked.connect(self.auto_align_timeline)
        top_bar.addButton(self.align_button)

        self.restore_button = PushButton(
            self.tr("恢复初始状态"), self, icon=FIF.HISTORY
        )
        self.restore_button.setToolTip(
            self.tr("把字幕恢复到刚打开时的状态（可用 Ctrl+Z 撤回这次恢复）")
        )
        self.restore_button.clicked.connect(self.restore_initial_state)
        top_bar.addButton(self.restore_button)

        self.import_button = PushButton(
            self.tr("导入字幕"), self, icon=FIF.DOCUMENT
        )
        self.import_button.setToolTip(self.tr("导入或更换当前校对的主字幕"))
        self.import_button.clicked.connect(self.import_subtitle)
        top_bar.addButton(self.import_button)

        self.multitrack_check = CheckBox(self.tr("多轨校对"), self)
        self.multitrack_check.setToolTip(
            self.tr("同一视频/音频上同时显示两行字幕，方便对照校对")
        )
        self.multitrack_check.setChecked(bool(self._multitrack))
        self.multitrack_check.toggled.connect(self._on_multitrack_toggled)
        top_bar.addButton(self.multitrack_check)

        self.view_combo = ComboBox(self)
        self.view_combo.addItems(
            [
                self.tr("三栏校对"),
                self.tr("文稿视图"),
                self.tr("列表视图"),
                self.tr("双栏校对"),
            ]
        )
        self.view_combo.setMaxVisibleItems(4)
        self.view_combo.setMinimumWidth(130)
        self.view_combo.currentIndexChanged.connect(self._on_view_mode_changed)
        top_bar.addButton(self.view_combo)

        self.save_button = PrimaryPushButton(self.tr("保存"), self, icon=FIF.SAVE)
        self.save_button.clicked.connect(self.save_subtitle)
        top_bar.addButton(self.save_button)

        self.save_as_button = PushButton(
            self.tr("另存为"), self, icon=FIF.SAVE_AS
        )
        self.save_as_button.setToolTip(
            self.tr("把当前字幕另存到其他位置")
        )
        self.save_as_button.clicked.connect(self.save_subtitle_as)
        top_bar.addButton(self.save_as_button)

        self.fullscreen_button = PushButton(
            self.tr("全屏检查"), self, icon=FIF.FULL_SCREEN
        )
        self.fullscreen_button.clicked.connect(self.open_fullscreen)
        top_bar.addButton(self.fullscreen_button)
        top_bar.on_path_width_changed = self._update_path_label
        root.addWidget(top_bar)

        # 多轨校对的模式栏：只在开关打开时出现
        self.multitrack_bar = FlowBar(self, 8, 6)
        mt_layout = self.multitrack_bar
        mt_layout.addWidget(
            CaptionLabel(self.tr("多轨显示"), self.multitrack_bar)
        )
        self.multitrack_mode_combo = ComboBox(self.multitrack_bar)
        self.multitrack_mode_combo.addItems(
            [
                self.tr("双语（原文 + 译文）"),
                self.tr("参考轨（主轨 + 第二份字幕）"),
            ]
        )
        self.multitrack_mode_combo.setMinimumWidth(210)
        self.multitrack_mode_combo.setCurrentIndex(self._multitrack_mode)
        self.multitrack_mode_combo.currentIndexChanged.connect(
            self._on_multitrack_mode_changed
        )
        mt_layout.addWidget(self.multitrack_mode_combo)

        self.reference_button = PushButton(
            self.tr("导入参考字幕…"), self.multitrack_bar,
            icon=FIF.FOLDER_ADD,
        )
        self.reference_button.clicked.connect(self.import_reference_subtitle)
        mt_layout.addWidget(self.reference_button)

        self.reference_label = CaptionLabel(
            self.tr("未加载参考轨"), self.multitrack_bar
        )
        self.reference_label.setStyleSheet(f"color:{self._dim_text};")
        self.reference_label.setMaximumWidth(280)
        mt_layout.addWidget(self.reference_label)

        self.reference_clear_button = PushButton(
            self.tr("清除"), self.multitrack_bar
        )
        self.reference_clear_button.clicked.connect(
            self.clear_reference_subtitle
        )
        mt_layout.addWidget(self.reference_clear_button)

        self.multitrack_hint = CaptionLabel("", self.multitrack_bar)
        self.multitrack_hint.setStyleSheet(f"color: {self._dimmer_text};")
        mt_layout.addWidget(self.multitrack_hint)
        self.multitrack_bar.setVisible(self._multitrack)
        root.addWidget(self.multitrack_bar)
        self._update_multitrack_bar()

        # 搜索 / 替换
        search_bar = FlowBar(self, 6, 6)
        search_row = search_bar
        edit_actions_bar = FlowBar(self, 6, 6)
        self.edit_actions_bar = edit_actions_bar
        self.search_edit = LineEdit(self)
        self.search_edit.setPlaceholderText(self.tr("搜索字幕…"))
        self.search_edit.setToolTip(self.tr("搜索和替换均包含原文与译文，不区分大小写"))
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setMinimumWidth(140)
        self.search_edit.returnPressed.connect(self.find_next)
        search_row.addWidget(self.search_edit)

        self.prev_button = PushButton(self.tr("上一个"), self)
        self.prev_button.clicked.connect(lambda: self.find_next(backward=True))
        search_row.addWidget(self.prev_button)

        self.next_button = PushButton(self.tr("下一个"), self)
        self.next_button.clicked.connect(self.find_next)
        search_row.addWidget(self.next_button)

        self.replace_edit = LineEdit(self)
        self.replace_edit.setPlaceholderText(self.tr("替换为…"))
        self.replace_edit.setMinimumWidth(100)
        search_row.addWidget(self.replace_edit)

        self.replace_button = PushButton(self.tr("替换"), self)
        self.replace_button.clicked.connect(self.replace_current)
        search_row.addWidget(self.replace_button)

        self.replace_all_button = PushButton(self.tr("全部替换"), self)
        self.replace_all_button.clicked.connect(self.replace_all)
        search_row.addWidget(self.replace_all_button)
        search_row.addStretch(1)

        self.add_empty_button = PushButton(self.tr("加空字幕"), self, icon=FIF.ADD)
        self.add_empty_button.clicked.connect(self.insert_empty_row)
        edit_actions_bar.addWidget(self.add_empty_button)

        self.split_button = PushButton(self.tr("拆分…"), self, icon=FIF.ADD)
        self.split_button.clicked.connect(
            lambda: self.split_row_with_dialog(self.current_row)
        )
        edit_actions_bar.addWidget(self.split_button)

        self.semantic_split_button = PushButton(
            self.tr("语义拆分"), self, icon=FIF.ALIGNMENT
        )
        self.semantic_split_button.setToolTip(
            self.tr(
                "根据语义把过长的字幕拆成多条，可设置每条字幕最大词数"
                "（可用 Ctrl+Z 撤回）"
            )
        )
        self.semantic_split_button.clicked.connect(
            self.semantic_split_with_dialog
        )
        edit_actions_bar.addWidget(self.semantic_split_button)

        self.retranscribe_button = PushButton(
            self.tr("局部重转录"), self, icon=FIF.MICROPHONE
        )
        self.retranscribe_button.setToolTip(
            self.tr(
                "在波形上拖动框选一段时间，使用当前转录设置重新识别该范围，"
                "先预览再确认替换"
            )
        )
        self.retranscribe_button.clicked.connect(self.toggle_retranscribe_range_mode)
        search_row.addWidget(self.retranscribe_button)

        self.banned_button = PushButton(
            self.tr("违禁词"), self, icon=FIF.FLAG
        )
        self.banned_button.setToolTip(
            self.tr(
                "检查字幕中的 YouTube / TikTok 违禁与风险词"
                "（支持英语、德语、法语、日语、西班牙语等）"
            )
        )
        self.banned_button.clicked.connect(self.check_banned_words)
        search_row.addWidget(self.banned_button)

        self.hallucination_button = PushButton(
            self.tr("检测幻觉字幕"), self, icon=FIF.SEARCH
        )
        self.hallucination_button.setToolTip(
            self.tr(
                "检查片尾静音里疑似重复前文的幻觉字幕并高亮标记；"
                "不会修改或删除任何字幕"
            )
        )
        self.hallucination_button.clicked.connect(self.check_hallucinations)
        search_row.addWidget(self.hallucination_button)

        self.undo_button = PushButton(self.tr("撤销"), self, icon=FIF.RETURN)
        self.undo_button.clicked.connect(self.undo)
        search_row.addWidget(self.undo_button)

        self.overlong_label = CaptionLabel("", self)
        self.overlong_label.setStyleSheet("color: #F0A020;")
        search_row.addWidget(self.overlong_label)
        root.addWidget(search_bar)
        root.addWidget(edit_actions_bar)

        # 三栏主体
        self.splitter = QSplitter(Qt.Horizontal, self)
        self.splitter.setChildrenCollapsible(False)
        # 去掉默认的白色分隔条
        self.splitter.setHandleWidth(2)
        self.splitter.setStyleSheet(
            "QSplitter{background:transparent;border:none;}"
            "QSplitter::handle{background:transparent;border:none;image:none;}"
            "QSplitter::handle:horizontal{background:transparent;border:none;"
            "image:none;width:2px;margin:0px;}"
        )

        # 左：文稿视图
        self.script_pane = QWidget(self)
        script_layout = QVBoxLayout(self.script_pane)
        script_layout.setContentsMargins(0, 0, 0, 0)
        script_layout.setSpacing(6)
        script_layout.addWidget(BodyLabel(self.tr("文稿视图"), self.script_pane))
        self.script_edit = PlainTextEdit(self.script_pane)
        script_font = QFont("Microsoft YaHei UI")
        script_font.setPixelSize(14)
        self.script_edit.setFont(script_font)
        self.script_edit.document().setDefaultFont(script_font)
        self.script_edit.setPlaceholderText(self.tr("这里一条字幕一行，可直接修改文字"))
        self.script_edit.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self.script_edit.setTabChangesFocus(False)
        self.script_edit.textChanged.connect(self._on_script_changed)
        self.script_edit.cursorPositionChanged.connect(self._on_script_cursor)
        # 文稿框里 Shift+回车 也要能拆分，不能让它只插入换行
        self.script_edit.installEventFilter(self)
        script_layout.addWidget(self.script_edit, 1)
        self.script_pane.setMinimumWidth(100)
        self.splitter.addWidget(self.script_pane)

        # 中：字幕列表
        self.table_pane = QWidget(self)
        table_layout = QVBoxLayout(self.table_pane)
        table_layout.setContentsMargins(0, 0, 0, 0)
        table_layout.setSpacing(6)
        heading = QHBoxLayout()
        self.table_title = BodyLabel(self.tr("字幕列表"), self.table_pane)
        self.table_title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        heading.addWidget(self.table_title, 1)
        self.issue_filter = ComboBox(self.table_pane)
        self.issue_filter.setFixedWidth(150)
        self.issue_names = [self.tr("全部"), self.tr("重叠"), self.tr("超长"),
                            self.tr("空字幕"), self.tr("时长异常")]
        self.issue_filter.addItems(self.issue_names)
        self.issue_filter.setToolTip(self.tr("查找替换仅作用于筛选结果，保存仍包含全部字幕。时长异常：少于 0.3 秒或超过 10 秒。"))
        self.issue_filter.currentIndexChanged.connect(self._refresh_issues)
        heading.addWidget(self.issue_filter)
        heading.setContentsMargins(0, 0, 6, 0)
        table_layout.addLayout(heading)
        self.table = InspectorTable(self, self.table_pane)
        self.table.setItemDelegate(UnifiedTableItemDelegate(self.table))
        self.table.setBorderVisible(False)
        self.table.setBorderRadius(0)
        self.table.setWordWrap(True)
        self.table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.verticalHeader().setDefaultSectionSize(44)
        self._apply_table_columns()
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.cellClicked.connect(self._on_cell_clicked)
        self.table.setAcceptDrops(False)
        self.table.viewport().setAcceptDrops(False)
        self.empty_label = ClickableLabel(
            self.tr("把字幕文件拖到这里\n或点击导入字幕"), self.table.viewport()
        )
        self.empty_label.setAlignment(Qt.AlignCenter)
        self.empty_label.setWordWrap(True)
        self.empty_label.setStyleSheet(
            f"color:{self._dim_text};background:transparent;font-size:15px;"
        )
        self.empty_label.clicked.connect(self.import_subtitle)
        self.empty_label.hide()
        table_layout.addWidget(self.table, 1)
        self.table_pane.setMinimumWidth(160)
        self.table.setMinimumWidth(160)
        self.splitter.addWidget(self.table_pane)

        # 右：视频预览
        self.video_pane = QWidget(self)
        video_layout = QVBoxLayout(self.video_pane)
        video_layout.setContentsMargins(0, 0, 0, 0)
        video_layout.setSpacing(6)
        preview_title = BodyLabel(self.tr("视频预览"), self.video_pane)
        preview_title.setFixedHeight(self.issue_filter.sizeHint().height())
        video_layout.addWidget(preview_title)
        self.video_holder = QWidget(self.video_pane)
        self.video_holder.setMinimumWidth(160)
        self.video_holder.setAttribute(Qt.WA_StyledBackground, True)
        self.video_holder.setStyleSheet(
            "background-color:%s;border:none;border-radius:0;"
            % self._page_bg
        )
        self.video_placeholder = ClickableLabel(
            self.tr("拖动或点击来导入视频或音频"), self.video_holder
        )
        self.video_placeholder.setAlignment(Qt.AlignCenter)
        self.video_placeholder.setStyleSheet(f"color: {self._dim_text};")
        self.video_placeholder.setGeometry(0, 0, 360, 240)
        self.video_placeholder.clicked.connect(self.import_media)
        video_layout.addWidget(self.video_holder, 1)
        self.video_pane.setMinimumWidth(180)
        self.splitter.addWidget(self.video_pane)

        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 4)
        self.splitter.setStretchFactor(2, 3)
        self.splitter.setSizes([420, 560, 480])
        # QSplitterHandle 自己会用调色板的 Window 颜色刷一条浅色竖线，
        # 在深色主题下就是刺眼的白边；逐个把手改成全透明。
        for i in range(1, self.splitter.count()):
            handle = self.splitter.handle(i)
            handle.setAutoFillBackground(False)
            pal = handle.palette()
            pal.setColor(QPalette.Window, QColor(0, 0, 0, 0))
            pal.setColor(QPalette.Base, QColor(0, 0, 0, 0))
            handle.setPalette(pal)
            handle.setStyleSheet("background:transparent;border:none;")
        root.addWidget(self.splitter, 1)

        # 底部波形 + 状态
        self.waveform = WaveformWidget(self)
        self.waveform.seekRequested.connect(self.seek_to)
        self.waveform.segmentSelected.connect(self.select_row)
        self.waveform.selectionChanged.connect(self._on_wave_selection)
        self.waveform.rangeSelected.connect(
            self._on_retranscribe_range_selected
        )
        self.waveform.segmentTimesChanged.connect(
            self._on_waveform_times_changed
        )
        self.waveform.viewChanged.connect(self._on_wave_view_changed)
        self.waveform.contextMenuRequested.connect(self.show_block_menu)
        self.waveform.scrubStarted.connect(self._on_scrub_started)
        self.waveform.scrubMoved.connect(self._on_scrub_moved)
        self.waveform.scrubEnded.connect(self._on_scrub_ended)
        # 双击波形字幕块 → 直接在波形上改，不再跳去表格
        self.waveform.blockTextEdited.connect(self._on_wave_block_edited)
        self.waveform.blockTranslationEdited.connect(
            self._on_wave_translation_edited
        )
        self.waveform.blockSplitRequested.connect(
            self._on_block_split_requested
        )
        self.waveform.interactionStarted.connect(self._finish_table_edit)
        self.waveform.blockMoveStarted.connect(self._on_wave_block_move_started)
        root.addWidget(self.waveform)

        self.wave_scroll = QScrollBar(Qt.Horizontal, self)
        self.wave_scroll.setFixedHeight(12)
        self.wave_scroll.setStyleSheet(
            "QScrollBar:horizontal{background:transparent;height:10px;margin:0;}"
            "QScrollBar::handle:horizontal{background:rgba(128,128,128,0.4);"
            "border-radius:5px;min-width:30px;}"
            "QScrollBar::add-line:horizontal,QScrollBar::sub-line:horizontal"
            "{width:0;}"
            "QScrollBar::add-page:horizontal,QScrollBar::sub-page:horizontal"
            "{background:transparent;}"
        )
        self.wave_scroll.valueChanged.connect(self._on_wave_scroll)
        root.addWidget(self.wave_scroll)

        bottom_bar = FlowBar(self, 10, 6, center_items=True)
        bottom = bottom_bar
        self.status_label = CaptionLabel(self.tr("未选择字幕"), self)
        bottom.addWidget(self.status_label)

        self.fixed_playhead_check = CheckBox(
            self.tr("播放头固定居中"), self
        )
        self.fixed_playhead_check.setToolTip(
            self.tr(
                "勾选：播放头固定在中间，波形滚动；"
                "取消：播放头从左走到右，到右端后翻页"
            )
        )
        try:
            fixed_playhead = bool(cfg.inspector_fixed_playhead.value)
        except Exception:
            fixed_playhead = True
        self.fixed_playhead_check.setChecked(fixed_playhead)
        self.fixed_playhead_check.setSizePolicy(
            QSizePolicy.Fixed, QSizePolicy.Fixed
        )
        self.waveform.set_fixed_playhead(fixed_playhead)
        self.fixed_playhead_check.toggled.connect(
            self._on_fixed_playhead_changed
        )
        bottom.addWidget(self.fixed_playhead_check)

        self.drag_preview_check = CheckBox(self.tr("拖动实时预览"), self)
        self.drag_preview_check.setToolTip(
            self.tr(
                "勾选：拖动时间轴时实时预览画面和声音；"
                "取消：拖动时只移动播放头，松手后再定位，拖动更流畅"
            )
        )
        try:
            drag_preview = bool(cfg.inspector_drag_preview.value)
        except Exception:
            drag_preview = True
        self.drag_preview_check.setChecked(drag_preview)
        self.drag_preview_check.setSizePolicy(
            QSizePolicy.Fixed, QSizePolicy.Fixed
        )
        self.drag_preview_check.toggled.connect(
            self._on_drag_preview_changed
        )
        bottom.addWidget(self.drag_preview_check)

        zoom_group = QWidget(self)
        zoom_row = QHBoxLayout(zoom_group)
        zoom_row.setContentsMargins(0, 0, 0, 0)
        zoom_row.setSpacing(5)
        zoom_row.addWidget(CaptionLabel(self.tr("波形"), zoom_group), 0, Qt.AlignVCenter)
        self.zoom_out_button = PushButton("−", zoom_group)
        self.zoom_out_button.setFixedWidth(32)
        self.zoom_out_button.clicked.connect(lambda: self._zoom_waveform(1.6))
        zoom_row.addWidget(self.zoom_out_button)
        self.zoom_label = CaptionLabel(self.tr("10 秒/屏"), zoom_group)
        self.zoom_label.setMinimumWidth(62)
        self.zoom_label.setAlignment(Qt.AlignCenter)
        zoom_row.addWidget(self.zoom_label)
        self._wave_bottom_ready = True
        self.zoom_in_button = PushButton("+", zoom_group)
        self.zoom_in_button.setFixedWidth(32)
        self.zoom_in_button.clicked.connect(lambda: self._zoom_waveform(0.625))
        zoom_row.addWidget(self.zoom_in_button)
        bottom.addWidget(zoom_group)

        self.loop_stop = PushButton(self.tr("停止循环"), self)
        self.loop_stop.clicked.connect(self._stop_loop)
        bottom.addWidget(self.loop_stop)
        self.loop_stop.hide()
        self.hint_label = CaptionLabel(
            self.tr("空格播放 · ←/→ 逐帧 · Del 删除"),
            self,
        )
        self.hint_label.setToolTip(
            self.tr(
                "完整快捷键：空格播放 · ←/→ 逐帧 · Shift+回车 拆分 · "
                "Ctrl+滚轮缩放 · 双击改字 · 拖字幕块移动 · 拖边缘改出入点 · "
                "拖框/Ctrl 多选 · Del 删除"
            )
        )
        self.hint_label.setStyleSheet(f"color: {self._dimmer_text};")
        bottom.addWidget(self.hint_label)
        root.addWidget(bottom_bar)

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(280)
        self._debounce.timeout.connect(self._apply_script_edits)

        # 空格播放/暂停，左右方向键逐帧。
        # 用 WidgetWithChildrenShortcut，焦点在表格/视频上也能用；
        # 正在输入文字时会跳过，避免空格打不出来。
        self._space_shortcut = QShortcut(QKeySequence(Qt.Key_Space), self)
        self._space_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._space_shortcut.activated.connect(self.toggle_play)
        # Ctrl+滚轮缩放后如果 Ctrl 还没松开，空格也要能播放/暂停
        self._ctrl_space_shortcut = QShortcut(
            QKeySequence("Ctrl+Space"), self
        )
        self._ctrl_space_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._ctrl_space_shortcut.activated.connect(self.toggle_play)
        self._left_shortcut = QShortcut(QKeySequence(Qt.Key_Left), self)
        self._left_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._left_shortcut.activated.connect(lambda: self.step_frame(-1))
        self._right_shortcut = QShortcut(QKeySequence(Qt.Key_Right), self)
        self._right_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._right_shortcut.activated.connect(lambda: self.step_frame(1))
        # 拆分字幕：主快捷键 Shift+回车（主键盘/小键盘都认），
        # Ctrl+回车保留为兼容别名。
        self._split_shortcuts = []
        for sequence in ("Shift+Return", "Shift+Enter", "Ctrl+Return"):
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(self._split_current_by_shortcut)
            self._split_shortcuts.append(shortcut)
        # 全局撤回，防止误触
        self._undo_shortcut = QShortcut(QKeySequence("Ctrl+Z"), self)
        self._undo_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._undo_shortcut.activated.connect(self.undo)
        # Del 删除选中的字幕（正在输入文字时不触发）
        self._delete_shortcut = QShortcut(QKeySequence(Qt.Key_Delete), self)
        self._delete_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._delete_shortcut.activated.connect(self.delete_selected_rows)

        # 默认双栏校对，并记住上次选择
        try:
            saved = int(cfg.inspector_view_mode.value)
        except Exception:
            saved = 3
        saved = max(0, min(3, saved))
        self.view_combo.blockSignals(True)
        self.view_combo.setCurrentIndex(saved)
        self.view_combo.blockSignals(False)
        self._apply_view_mode(saved)
        self._update_multitrack_lines()

    def _on_view_mode_changed(self, index: int):
        cfg.set(cfg.inspector_view_mode, int(index))
        self._apply_view_mode(index)

    # ------------------------------------------------------------- 多轨校对
    def _on_multitrack_toggled(self, checked: bool):
        self._multitrack = bool(checked)
        cfg.set(cfg.inspector_multitrack, self._multitrack)
        self.multitrack_bar.setVisible(self._multitrack)
        self._update_multitrack_bar()
        self._apply_multitrack()

    def _on_multitrack_mode_changed(self, index: int):
        self._multitrack_mode = max(0, min(1, int(index)))
        cfg.set(cfg.inspector_multitrack_mode, self._multitrack_mode)
        self._update_multitrack_bar()
        self._apply_multitrack()

    def _update_multitrack_bar(self):
        if not hasattr(self, "multitrack_mode_combo"):
            return
        is_reference = self._multitrack_mode == 1
        self.reference_button.setVisible(is_reference)
        self.reference_label.setVisible(is_reference)
        self.reference_clear_button.setVisible(
            is_reference and bool(self._reference_segments)
        )
        if is_reference:
            name = (
                Path(self._reference_path).name
                if self._reference_path
                else self.tr("未加载参考轨")
            )
            self.reference_label.setText(name)
            if self._reference_segments:
                self.multitrack_hint.setText(
                    self.tr("第二行为参考轨，只读，不会写入任何文件")
                )
            else:
                self.multitrack_hint.setText(
                    self.tr("请先导入参考字幕；第二行只读，不会写入任何文件")
                )
        else:
            self.multitrack_hint.setText(
                self.tr("上行原文、下行译文，两行都可直接修改")
            )

    def _apply_multitrack(self):
        # 先提交文稿区里还没落盘的编辑，避免切换时丢字
        self._apply_script_edits()
        self._syncing = True
        try:
            self._apply_table_columns()
        finally:
            self._syncing = False
        self._rebuild_all()
        if self.segments:
            self.select_row(
                min(self.current_row, len(self.segments) - 1), seek=False
            )
        try:
            self._update_overlay(self.waveform._position_ms)
        except Exception:
            pass

    def _sync_multitrack_widget(self, widget):
        widget.set_multitrack(self._multitrack)
        if self._multitrack:
            widget.set_second_lines(
                self._second_lines(), self._second_empty_text()
            )
        else:
            widget.set_second_lines([], "")
        widget.set_second_editable(self._multitrack_mode == 0)

    def _update_multitrack_lines(self):
        self._sync_multitrack_widget(self.waveform)
        if self._fullscreen_dialog is not None:
            try:
                self._sync_multitrack_widget(
                    self._fullscreen_dialog.canvas
                )
            except Exception:
                pass

    def import_reference_subtitle(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("导入参考字幕"),
            "",
            self.tr("字幕文件 (*.srt *.ass *.vtt)"),
        )
        if not path:
            return
        try:
            data = ASRData.from_subtitle_file(path)
        except Exception as e:
            InfoBar.error(
                self.tr("参考轨导入失败"),
                str(e),
                duration=4000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        self._reference_path = path
        self._reference_segments = list(data.segments)
        self._update_multitrack_bar()
        self._rebuild_all()
        if self.segments:
            self.select_row(
                min(self.current_row, len(self.segments) - 1), seek=False
            )
        InfoBar.success(
            self.tr("已加载参考轨"),
            self.tr("{0} · {1} 条（只读）").format(
                Path(path).name, len(data.segments)
            ),
            duration=3000,
            parent=self,
            position=InfoBarPosition.BOTTOM,
        )

    def clear_reference_subtitle(self):
        self._reference_path = ""
        self._reference_segments = []
        self._update_multitrack_bar()
        self._rebuild_all()
        if self.segments:
            self.select_row(
                min(self.current_row, len(self.segments) - 1), seek=False
            )

    def _load_data(self):
        self._highlighted_rows = set()
        self._banned_hits_by_row = {}
        self._invalidate_hallucinations()
        self._play_seg_index = -1
        self._syncing = True
        self.table.setRowCount(len(self.segments))
        for row, seg in enumerate(self.segments):
            self._set_row(row, seg)
        self.script_edit.setPlainText(
            "\n".join((seg.text or "").replace("\n", " ") for seg in self.segments)
        )
        self._syncing = False
        self._update_overlong()
        self._refresh_issues()
        if self.segments:
            self.select_row(0, seek=False)
        self._update_title()
        self._update_empty_state()
        if self._derived_from_words:
            InfoBar.info(
                self.tr("已按句合并"),
                self.tr("原始字幕是逐词时间戳，这里按句合并显示；保存后会写成句子级字幕。"),
                duration=5000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )

    def _apply_table_columns(self):
        """单轨 4 列（时间/时长/字数/文本）；多轨 5 列（再加第二行）。"""
        if self._multitrack:
            first = (
                self.tr("原文")
                if self._multitrack_mode == 0
                else self.tr("主轨")
            )
            second = (
                self.tr("译文")
                if self._multitrack_mode == 0
                else self.tr("参考轨")
            )
            headers = [
                self.tr("时间"),
                self.tr("时长"),
                self.tr("字数"),
                first,
                second,
            ]
        else:
            headers = [
                self.tr("时间"),
                self.tr("时长"),
                self.tr("字数"),
                self.tr("文本"),
            ]
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        header = self.table.horizontalHeader()
        for column in range(len(headers)):
            header.setSectionResizeMode(
                column,
                QHeaderView.Stretch if column >= 3 else QHeaderView.Fixed,
            )
        # 给文本列留足空间：小窗口下时间/时长/字数列更紧凑
        self.table.setColumnWidth(0, 198 if self._multitrack else 205)
        self.table.setColumnWidth(1, 66 if self._multitrack else 70)
        self.table.setColumnWidth(2, 36 if self._multitrack else 38)
        self.table.setItemDelegateForColumn(
            3, SubtitleTextDelegate(self, self.table)
        )
        if self._multitrack:
            self.table.setItemDelegateForColumn(
                4, SubtitleTextDelegate(self, self.table)
            )
        self._apply_compact_columns()

    def _time_display(self, seg: ASRDataSeg) -> str:
        start = _format_ms(seg.start_time)
        end = _format_ms(seg.end_time)
        if getattr(self, "_compact_time_columns", False):
            return f"{start}\n~ {end}"
        return f"{start} ~ {end}"

    def _apply_compact_columns(self):
        """表宽较窄时把时间列改成两行显示，给字幕文本留出空间。"""
        if not hasattr(self, "table"):
            return
        table_width = self.table.width() if self.table.isVisible() else 0
        if table_width <= 1:
            return
        compact = table_width < 520
        changed = compact != getattr(self, "_compact_time_columns", False)
        self._compact_time_columns = compact
        if compact:
            self.table.setColumnWidth(0, 140 if self._multitrack else 145)
            self.table.setColumnWidth(1, 72 if self._multitrack else 76)
            self.table.setColumnWidth(2, 36 if self._multitrack else 40)
        else:
            self.table.setColumnWidth(0, 215 if self._multitrack else 225)
            self.table.setColumnWidth(1, 68 if self._multitrack else 72)
            self.table.setColumnWidth(2, 38 if self._multitrack else 42)
        if changed:
            self._syncing = True
            try:
                for row, seg in enumerate(self.segments):
                    item = self.table.item(row, 0)
                    if item is not None:
                        item.setText(self._time_display(seg))
            finally:
                self._syncing = False
            self._fit_all_rows()

    def _reference_text_for(self, seg: ASRDataSeg) -> str:
        """在参考轨里找与主轨这句话时间重叠的文本。"""
        if not self._reference_segments:
            return ""
        pieces = []
        for ref in self._reference_segments:
            # 字幕文件按时间排序，越过后面的区间就能提前结束
            if ref.start_time >= seg.end_time:
                break
            if ref.end_time <= seg.start_time:
                continue
            text = (ref.text or ref.translated_text or "").strip()
            if text:
                pieces.append(text)
        return " ".join(pieces)

    def _second_line_text(self, seg: ASRDataSeg) -> str:
        if self._multitrack_mode == 0:
            return seg.translated_text or ""
        return self._reference_text_for(seg)

    def _second_lines(self) -> List[str]:
        if not self._multitrack:
            return []
        return [self._second_line_text(seg) for seg in self.segments]

    def _second_empty_text(self) -> str:
        return (
            self.tr("（未翻译）")
            if self._multitrack_mode == 0
            else self.tr("（无参考）")
        )

    def _set_row(self, row: int, seg: ASRDataSeg):
        time_item = QTableWidgetItem(self._time_display(seg))
        time_item.setFlags(
            Qt.ItemIsEditable | Qt.ItemIsEnabled | Qt.ItemIsSelectable
        )
        time_item.setTextAlignment(Qt.AlignCenter)
        duration_item = QTableWidgetItem(
            f"{max(0, seg.end_time - seg.start_time) / 1000:.2f}s"
        )
        count = count_words(seg.text or "")
        count_item = QTableWidgetItem(str(count))
        for item in (duration_item, count_item):
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            item.setTextAlignment(Qt.AlignCenter)
        text_item = QTableWidgetItem((seg.text or "").replace("\n", " "))
        text_item.setFlags(
            Qt.ItemIsEditable | Qt.ItemIsEnabled | Qt.ItemIsSelectable
        )
        if count > self.line_limit:
            text_item.setForeground(QColor("#F0A020"))
            text_item.setToolTip(
                self.tr("超出单行上限：{0}/{1}").format(count, self.line_limit)
            )
        self.table.setItem(row, 0, time_item)
        self.table.setItem(row, 1, duration_item)
        self.table.setItem(row, 2, count_item)
        self.table.setItem(row, 3, text_item)
        if self._multitrack:
            second_item = QTableWidgetItem(
                self._second_line_text(seg).replace("\n", " ")
            )
            if self._multitrack_mode == 0:
                second_item.setFlags(
                    Qt.ItemIsEditable | Qt.ItemIsEnabled | Qt.ItemIsSelectable
                )
            else:
                second_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                second_item.setToolTip(
                    self.tr("参考轨只读，不会写入任何文件")
                )
            self.table.setItem(row, 4, second_item)
        self._fit_row_height(row)
        self._reset_row_style(row)

    def _fit_row_height(self, row: int):
        """按文本实际换行行数撑高行，避免两行字幕被压掉。"""
        if not (0 <= row < len(self.segments)):
            return
        metrics = self.table.fontMetrics()

        def _text_height(value: str, width: int) -> int:
            value = (value or "").replace("\r\n", "\n").replace("\n", " ")
            if not value:
                return 0
            rect = metrics.boundingRect(
                0, 0, max(60, width - 24), 1000, Qt.TextWordWrap, value
            )
            return rect.height()

        first_h = _text_height(
            self.segments[row].text or "", self.table.columnWidth(3)
        )
        if getattr(self, "_compact_time_columns", False):
            first_h = max(
                first_h,
                _text_height(
                    self._time_display(self.segments[row]),
                    self.table.columnWidth(0),
                ),
            )
        second_h = 0
        if self._multitrack:
            second_h = _text_height(
                self._second_line_text(self.segments[row]),
                self.table.columnWidth(4),
            )
        self.table.setRowHeight(
            row, max(40, min(140, max(first_h, second_h) + 16))
        )

    def _fit_all_rows(self):
        for row in range(min(len(self.segments), self.table.rowCount())):
            self._fit_row_height(row)

    # ------------------------------------------------------------- 视频 / 波形
    def _setup_video(self):
        if not self.video_path:
            return
        fallback_duration = get_media_duration_ms(self.video_path)
        if fallback_duration:
            self.waveform.set_duration(fallback_duration)
        self._video_aspect = None
        self._video_size = (640, 360)
        try:
            from videocaptioner.core.utils.transcoder import probe_media

            info = probe_media(self.video_path)
            stream = info.video_streams[0] if info.video_streams else None
            if stream is not None and stream.width and stream.height:
                width, height = stream.width, stream.height
                # 手机竖屏视频常带 90° 旋转元数据，VLC 会自动转正，
                # 预览比例和回调缓冲也要跟着交换宽高，否则会压扁。
                if int(getattr(stream, "rotation", 0)) % 180 == 90:
                    width, height = height, width
                self._video_aspect = width / height
                self._video_size = (width, height)
        except Exception:
            self._video_aspect = None

        try:
            from videocaptioner.ui.components.MyVideoWidget import MyVideoWidget

            self.video = MyVideoWidget(self.video_holder, embedded=True)
            self.video.setStyleSheet("border:none;background:transparent;")
            self.video.vBoxLayout.setContentsMargins(0, 0, 0, 0)
            self.video.vBoxLayout.setSpacing(0)
            # 预览画布跟随主题，不要一整块黑色或白色
            self.video.setFocusPolicy(Qt.NoFocus)
            self.video.videoWidget.setFocusPolicy(Qt.NoFocus)
            self.video.videoWidget.setStyleSheet(
                "background:%s;border:none;outline:none;" % self._page_bg
            )
            # 播放条不要黑色底，跟页面主题一致
            self.video.playBar.setStyleSheet(
                "StandardMediaPlayBar{background:transparent;}"
                "QWidget{background:transparent;}"
                "QLabel{background:transparent;}"
                "QFrame{background:transparent;}"
            )
            self.video_holder.installEventFilter(self)
            self.video_placeholder.hide()
            self.video.vlc_player.disable_subtitles = True
            self.video.set_video_size(*self._video_size)
            self.video.setVideo(QUrl.fromLocalFile(self.video_path))
            try:
                media = self.video.vlc_player._media
                media.add_option(":no-sub-autodetect-file")
                media.add_option(":no-subtitles")
            except Exception:
                pass
            self.video.vlc_player.positionChanged.connect(self._on_position)
            self.video.vlc_player.durationChanged.connect(self._on_duration)
            self.video.vlc_player.mutedChanged.connect(self._on_muted_changed)
            # qfluentwidgets 自带按钮会先切换播放器、再根据 isPlaying() 设置图标，
            # 但 libVLC 的播放状态切换是异步的，读到的还是旧状态：
            # 暂停后图标还显示“暂停”，检查页也以为还在播放，波形继续走。
            # 这里断开自带处理，改由检查页按自己的播放状态统一切换。
            try:
                self.video.playBar.playButton.clicked.disconnect(
                    self.video.playBar.togglePlayState
                )
            except Exception:
                pass
            self.video.playBar.playButton.clicked.connect(
                self._on_playbar_clicked
            )
            # 拖播放条也要像拖播放头一样出声，并且画面跟着 PCM 位置走
            self.video.playBar.skipBackButton.clicked.connect(self._stop_loop)
            self.video.playBar.skipForwardButton.clicked.connect(self._stop_loop)
            slider = self.video.playBar.progressSlider
            slider.sliderPressed.connect(
                lambda: self._on_scrub_started(
                    int(self.video.vlc_player.position())
                )
            )
            slider.sliderMoved.connect(self._on_scrub_moved)
            slider.sliderReleased.connect(self._on_scrub_ended)
            # qfluentwidgets 的滑条点滑槽时只发 clicked，不发 sliderPressed，
            # 光靠按下/拖动/松开三个信号会漏掉“点一下就跳”的情况：
            # 播放器被 seek 了，界面播放头却还停在原处，再点播放又跳回去。
            # 这里把点击也当成一次完整的拖动。
            slider.clicked.connect(self._on_progress_clicked)
            # qfluentwidgets 只在按住圆点时发 sliderPressed/sliderReleased，
            # 直接在滑槽上拖动没有这两个信号。用事件过滤器保证松手一定能结束。
            try:
                slider.installEventFilter(self)
                getattr(slider, "handle", None) and slider.handle.installEventFilter(self)
            except Exception:
                pass
            self.video.playBar.reverseToggled.connect(
                self._on_reverse_toggled
            )
            self.video.vlc_player.playbackRateChanged.connect(
                self._on_playback_rate_changed
            )
            # 新建的子控件默认是隐藏的，必须显式 show，否则只有声音没有画面
            self.video.show()
            self.video.videoWidget.show()
            # 视频现在是 Qt 回调绘制，字幕直接作为它的子控件，真正嵌在画面里
            self.subtitle_overlay = KaraokeOverlay(self.video.videoWidget)
            self.subtitle_overlay.setAttribute(
                Qt.WA_TransparentForMouseEvents, True
            )
            self.subtitle_overlay.setAttribute(
                Qt.WA_NoSystemBackground, True
            )
            self.subtitle_overlay.setStyleSheet(
                "background:transparent;border:none;"
            )
            overlay_font = QFont("Microsoft YaHei UI")
            overlay_font.setPixelSize(26)
            self.subtitle_overlay.set_font(overlay_font)
            self.subtitle_overlay.hide()
            # 初始化解码器并停在第一帧，之后暂停状态下点字幕也能刷新画面
            QTimer.singleShot(250, self._prime_video)
            # 预解码 PCM：拖动播放头时用它做实时试听/倒放
            QTimer.singleShot(0, self._prepare_scrub_audio)
            self._fit_video_widget()
        except Exception as e:
            self.video_placeholder.show()
            self.video_placeholder.setText(
                self.tr("视频预览不可用：{0}").format(e)
            )

    def _prepare_scrub_audio(self):
        """把当前视频的音频预解码成 16k 单声道 PCM，供拖动试听使用。"""
        if not self.video_path:
            return
        try:
            stat = Path(self.video_path).stat()
            key = hashlib.md5(
                f"{Path(self.video_path).resolve()}|{stat.st_mtime_ns}|"
                f"{stat.st_size}|scrub-audio-v1".encode()
            ).hexdigest()[:16]
            cache = Path(CACHE_PATH) / "scrub_audio" / f"{key}.pcm"
        except Exception:
            return
        if self._scrub_audio_engine is not None:
            try:
                self._scrub_audio_engine.stop()
                self._scrub_audio_engine.deleteLater()
            except Exception:
                pass
        self._scrub_audio_engine = ScrubAudioEngine(self)
        if cache.is_file() and cache.stat().st_size >= 4:
            self._scrub_audio_engine.load(str(cache))
            return
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".part")
            if tmp.exists():
                tmp.unlink()
            if (
                self._scrub_audio_process is not None
                and self._scrub_audio_process.state()
                != QProcess.NotRunning
            ):
                self._scrub_audio_process.kill()
                self._scrub_audio_process.waitForFinished(1000)
            proc = QProcess(self)
            proc.setProgram(str(ffmpeg_path()))
            proc.setArguments(
                [
                    "-v", "error", "-y",
                    "-i", str(self.video_path),
                    "-vn", "-ac", "1", "-ar", "16000",
                    "-f", "s16le",
                    str(tmp),
                ]
            )

            def done(code, _status, tmp_path=tmp, cache_path=cache):
                try:
                    if code == 0 and tmp_path.is_file():
                        tmp_path.replace(cache_path)
                        self._scrub_audio_engine.load(str(cache_path))
                    elif tmp_path.exists():
                        tmp_path.unlink()
                except Exception:
                    pass

            proc.finished.connect(done)
            proc.start()
            self._scrub_audio_process = proc
        except Exception:
            pass

    def _fit_video_widget(self):
        """让预览铺满整个容器；视频按比例放大裁切，不留白边/黑边。"""
        self.video_placeholder.setGeometry(
            0, 0, self.video_holder.width(), self.video_holder.height()
        )
        if self.video is None:
            return
        width = max(1, self.video_holder.width())
        height = max(1, self.video_holder.height())
        bar = self.video.playBar
        compact = width < 340
        if compact != getattr(bar, "_compact_controls", False):
            bar._compact_controls = compact
            target = bar.timeLayout if compact else bar.rightButtonLayout
            target.insertWidget(1 if compact else 0, bar.fpsLabel, 0, Qt.AlignCenter)
            for layout in (bar.buttonLayout, bar.centerButtonLayout, bar.rightButtonLayout):
                layout.setSpacing(1 if compact else -1)
            bar.fpsLabel.setFixedHeight(16 if compact else 28)
        bar.skipBackButton.setVisible(width >= 246)
        bar.skipForwardButton.setVisible(width >= 246)
        bar.setFixedHeight(84 if height < 230 else 102)
        bar.vBoxLayout.setSpacing(2 if height < 230 else 6)
        self.video.setGeometry(0, 0, width, height)
        self.video.set_fill_mode(
            True, getattr(self, "_video_aspect", None) or (16 / 9)
        )
        if (
            getattr(self, "subtitle_overlay", None) is not None
            and self.subtitle_overlay.isVisible()
        ):
            # 预览区变窄时重新按新宽度换行，字幕不会冲出画面
            surface = self.video.videoWidget
            self.subtitle_overlay.set_max_width(
                max(160, surface.width() - 40)
            )
            self._position_overlay()

    def _start_waveform(self):
        self.waveform.set_segments(self.segments)
        if not self.video_path:
            self.waveform.set_placeholder(
                self.tr("拖入或点击导入视频/音频后显示波形")
            )
            return
        self.waveform.set_placeholder(self.tr("波形生成中…"))
        try:
            stat = Path(self.video_path).stat()
            key = hashlib.md5(
                f"{Path(self.video_path).resolve()}|{stat.st_mtime_ns}|"
                f"{stat.st_size}|peaks-v1".encode()
            ).hexdigest()[:16]
            cache_path = Path(CACHE_PATH) / "waveform" / f"{key}.pkl"
            self._wave_cache_path = cache_path
            if cache_path.is_file():
                with cache_path.open("rb") as f:
                    data = pickle.load(f)
                self._apply_peaks(data)
            else:
                self._wave_thread = WaveformThread(
                    self.video_path, cache_path, parent=self
                )
                self._wave_thread.done.connect(self._apply_peaks)
                self._wave_thread.start()
        except Exception:
            pass

    def _apply_peaks(self, data):
        if not isinstance(data, dict):
            return
        self._peaks = list(data.get("peaks") or [])
        self._bucket_ms = int(data.get("bucket_ms") or 20)
        duration = int(data.get("duration_ms") or 0)
        self.waveform.set_peaks(self._peaks, self._bucket_ms)
        if duration > 0:
            self.waveform.set_duration(duration)

    def _on_duration(self, duration_ms: int):
        if duration_ms > 0:
            self.waveform.set_duration(duration_ms)

    def _on_position(self, position_ms: int):
        try:
            if self.video is not None:
                if self.video.vlc_player._player.video_get_spu() != -1:
                    self._disable_vlc_subtitles()
        except Exception:
            pass
        if self._priming:
            # 初始化时为了让 VLC 出第一帧会短暂播放，这期间不要把
            # 播放头往前带；否则最小化恢复后会看起来“自动走了几帧”。
            return
        if self._scrubbing:
            # 拖动/试听期间以鼠标位置为准，VLC 的旧报点不能把波形拉回去
            return
        reported = max(0, int(position_ms))
        now = time.monotonic()
        if not self._play_state:
            # 暂停时界面位置是唯一基准：拖动、单步、点字幕都只走 seek_to，
            # 播放器异步返回的旧位置不再去改波形/播放头，避免来回抽搐。
            self._vlc_position_ms = reported
            self._vlc_time = now
            return
        if self._seek_target_ms is not None:
            target = self._seek_target_ms
            if abs(reported - target) <= 120:
                self._seek_target_ms = None
            elif now < self._position_guard_until:
                return
            else:
                self._seek_target_ms = None
        elif now < self._position_guard_until:
            # 刚把播放器对齐到界面位置，忽略这段时间内的旧位置报点
            return
        # 播放中由 16ms 的 _play_clock_tick 直接读音频时钟刷新界面；
        # 这里只记录报点，不再用另一套补间去和它抢位置。
        self._vlc_position_ms = reported
        self._vlc_time = now

    def _on_reverse_toggled(self, enabled: bool):
        if enabled:
            self._stop_loop()
        if self.video is None:
            return
        if not enabled:
            self._stop_reverse_playback()
            return
        if not self._scrub_audio_engine.available():
            try:
                self.video.playBar.reverseButton.blockSignals(True)
                self.video.playBar.reverseButton.setChecked(False)
                self.video.playBar.reverseButton.setText("倒放")
                self.video.playBar.reverseButton.blockSignals(False)
            except Exception:
                pass
            InfoBar.warning(
                title=self.tr("音频还在准备"),
                content=self.tr("预解码完成后才能倒放，请稍等几秒再试。"),
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP,
                duration=2600,
                parent=self,
            )
            return
        self._start_reverse_playback()

    def _start_reverse_playback(self):
        if self.video is None:
            return
        player = self.video.vlc_player
        position = int(player.position() or self.waveform._position_ms)
        duration = int(player.duration() or self.waveform._duration_ms)
        if duration and position >= duration - 100:
            position = max(0, duration - 500)
        # 停掉正向播放，mpv 只负责画面，声音由 PCM 倒放
        try:
            self._reverse_mute_before = bool(
                player._player.audio_get_mute()
            )
            player.setMuted(True)
        except Exception:
            self._reverse_mute_before = False
        self._set_vlc_paused(True)
        self._play_state = False
        self.seek_to(position)
        speed = max(0.25, min(4.0, float(player.playbackRate() or 1.0)))
        if not self._scrub_audio_engine.start_playback(
            position, reverse=True, speed=speed
        ):
            self._stop_reverse_playback()
            return
        self._reverse_playing = True
        self._play_state = True
        self._last_reverse_seek = 0.0
        self._vlc_position_ms = position
        self._vlc_time = time.monotonic()
        try:
            self.video.playBar.playButton.setPlay(True)
        except Exception:
            pass

    def _on_playback_rate_changed(self, rate: float):
        if not self._reverse_playing:
            return
        position = self._scrub_audio_engine.playback_position_ms()
        self._scrub_audio_engine.start_playback(
            position, reverse=True, speed=max(0.25, min(4.0, float(rate)))
        )
        self._last_reverse_seek = 0.0

    def _stop_reverse_playback(self, seek: bool = True):
        was_reversing = self._reverse_playing
        self._reverse_playing = False
        try:
            self._scrub_audio_engine.stop_playback()
        except Exception:
            pass
        self._play_state = False
        position = int(getattr(self.waveform, "_position_ms", 0))
        if seek and self.video is not None:
            try:
                self.video.vlc_player.setPosition(position)
            except Exception:
                pass
        if was_reversing and not getattr(self, "_reverse_mute_before", False):
            try:
                self.video.vlc_player.setMuted(False)
            except Exception:
                pass
        try:
            self.video.playBar.playButton.setPlay(False)
        except Exception:
            pass

    def _play_clock_tick(self):
        """直接读取音频时钟，画面/波形都跟着同一个时间走。"""
        if (
            not self._play_state
            or self._scrubbing
            or self._priming
            or self.video is None
        ):
            return
        if self._reverse_playing:
            position = self._scrub_audio_engine.playback_position_ms()
            now = time.monotonic()
            # 画面跟随倒放音频：mpv 保持暂停，按 PCM 时钟拉帧
            if now - self._last_reverse_seek >= 0.033:
                self._last_reverse_seek = now
                try:
                    self.video.vlc_player._player.set_time(position)
                except Exception:
                    pass
            self._vlc_position_ms = position
            self._vlc_time = now
            if position <= 0:
                self._stop_reverse_playback(seek=False)
                position = 0
            self._apply_position(position)
            return
        player = self.video.vlc_player
        now = time.monotonic()
        if self._seek_target_ms is not None:
            target = self._seek_target_ms
            current = int(player.position())
            if abs(current - target) <= 120:
                self._seek_target_ms = None
            elif now < self._position_guard_until:
                # seek 还没落位：不要用播放器返回的旧位置把播放头拉回去
                return
            else:
                self._seek_target_ms = None
        position = int(player.position())
        duration = self.waveform._duration_ms
        reverse = bool(getattr(player, "isReverse", lambda: False)())
        playing = bool(player.isPlaying())
        if self._loop_row is not None and position >= self._loop_until:
            self.seek_to(self.segments[self._loop_row].start_time)
            if not playing:
                self._set_vlc_paused(False)
            return
        finished = False
        if duration > 0:
            if reverse:
                if position <= 1 and not playing:
                    position = 0
                    finished = True
            elif position >= duration - 1 and not playing:
                position = duration
                finished = True
        if finished:
            self._vlc_position_ms = position
            self._vlc_time = time.monotonic()
            self._play_state = False
            try:
                player.pause()
                self.video.playBar.playButton.setPlay(False)
            except Exception:
                pass
        else:
            self._vlc_position_ms = position
            self._vlc_time = time.monotonic()
        self._apply_position(position)

    def _apply_position(self, position_ms: int):
        self.waveform.set_position(position_ms)
        self.positionChanged.emit(position_ms)
        self._update_overlay(position_ms)

    def _overlay_text(self, seg: ASRDataSeg) -> str:
        """多轨校对时，预览字幕也强制显示原文 + 译文两行。"""
        if self._multitrack and self._multitrack_mode == 0:
            original = (seg.text or "").strip()
            translated = (seg.translated_text or "").strip()
            if original and translated:
                if self.layout == SubtitleLayoutEnum.TRANSLATE_ON_TOP:
                    return translated + "\n" + original
                return original + "\n" + translated
            return original or translated
        return _current_text(seg, self.layout)

    def _segment_at(self, position_ms: int):
        """当前时间对应的字幕；利用上次下标做增量查找，O(1) 摊还。"""
        segments = self.segments
        total = len(segments)
        if self._loop_row is not None:
            seg = segments[self._loop_row]
            if seg.start_time <= position_ms < self._loop_until:
                return seg, self._loop_row
        if total == 0:
            self._play_seg_index = -1
            return None, -1
        index = self._play_seg_index
        if not (0 <= index < total):
            index = 0
        # 播放是单调的，通常只走 0~1 步；seek 时最多走一遍
        while (
            index + 1 < total
            and position_ms >= segments[index + 1].start_time
        ):
            index += 1
        while index > 0 and position_ms < segments[index].start_time:
            index -= 1
        self._play_seg_index = index
        seg = segments[index]
        if seg.start_time <= position_ms <= seg.end_time:
            return seg, index
        return None, -1

    def _update_overlay(self, position_ms: int):
        overlay = getattr(self, "subtitle_overlay", None)
        if not self.isVisible():
            if overlay is not None:
                overlay.hide()
            return
        current, current_index = self._segment_at(position_ms)
        if current is not None:
            # 播放头进入哪一句，字幕列表、文稿视图和波形就同步高亮/跟随。
            # 这一步不能依赖预览浮层是否存在或可用，否则没有浮层时列表不会动。
            if (
                (current_index != self.current_row and not self.table.isRowHidden(current_index))
                or current_index != self.waveform._current_index
            ):
                self._follow_playback(current_index)
        if self.video is None or overlay is None:
            return
        if self._overlay_suppressed:
            overlay.hide()
            return
        if current is not None:
            host = self.video.videoWidget
            if current is not self._overlay_current:
                self._overlay_current = current
                overlay.set_segment(
                    self._overlay_text(current),
                    current.start_time,
                    current.end_time,
                    position_ms,
                    max_width=max(160, host.width() - 40),
                )
            else:
                overlay.set_position(position_ms)
            self._position_overlay()
            if not overlay.isVisible():
                overlay.show()
                overlay.raise_()
        else:
            self._overlay_current = None
            overlay.hide()

    def _follow_playback(self, row: int):
        """播放头进入新字幕：同步列表高亮，必要时平滑滚动跟随。"""
        if not (0 <= row < len(self.segments)):
            return
        if (
            self._is_text_editing()
            and time.monotonic() - getattr(self, "_last_user_edit_time", 0.0)
            < 1.5
        ):
            # 正在改字时不要抢走编辑框/滚动位置；只是把光标留在输入框里、
            # 并没有输入时仍要跟随播放，不能因此卡住整个列表联动。
            return
        if self.table.isRowHidden(row):
            self.waveform.set_current_index(row)
            return
        self.current_row = row
        if len(self._selected_rows) > 1:
            # 用户正在多选时不破坏多选，只移动播放头/当前行
            self.waveform.set_current_index(row)
        else:
            self._syncing = True
            try:
                model = self.table.model()
                selection = self.table.selectionModel()
                selection.clearSelection()
                selection.select(
                    model.index(row, 0),
                    QItemSelectionModel.Select | QItemSelectionModel.Rows,
                )
                selection.setCurrentIndex(
                    model.index(row, 0), QItemSelectionModel.NoUpdate
                )
            finally:
                self._syncing = False
            self._selected_rows = [row]
            self._highlight_rows([row])
            self.waveform.set_selected_indices([row])
            self.waveform.set_current_index(row)
        # 同步左侧文稿视图的当前行，不抢输入焦点
        block = self.script_edit.document().findBlockByNumber(row)
        if block.isValid():
            cursor = self.script_edit.textCursor()
            if cursor.blockNumber() != row:
                cursor.setPosition(block.position())
                previous_syncing = self._syncing
                self._syncing = True
                try:
                    self.script_edit.setTextCursor(cursor)
                finally:
                    self._syncing = previous_syncing
            self.script_edit.ensureCursorVisible()
        seg = self.segments[row]
        self.status_label.setText(
            self.tr("第 {0}/{1} 条 · {2} → {3}").format(
                row + 1,
                len(self.segments),
                _format_ms(seg.start_time),
                _format_ms(seg.end_time),
            )
        )
        self._smooth_scroll_to_row(row)

    def _smooth_scroll_to_row(self, row: int):
        item = self.table.item(row, 0)
        if item is None:
            return
        rect = self.table.visualItemRect(item)
        viewport_h = max(1, self.table.viewport().height())
        margin = 4
        if rect.top() >= margin and rect.bottom() <= viewport_h - margin:
            return  # 已经在可视区域里，不用滚
        bar = self.table.verticalScrollBar()
        target = bar.value() + rect.center().y() - viewport_h // 2
        self._follow_scroll_target = max(
            bar.minimum(), min(bar.maximum(), int(target))
        )
        if not self._follow_scroll_timer.isActive():
            self._follow_scroll_timer.start()

    def _follow_scroll_tick(self):
        target = self._follow_scroll_target
        if target is None:
            self._follow_scroll_timer.stop()
            return
        bar = self.table.verticalScrollBar()
        current = bar.value()
        diff = target - current
        if abs(diff) <= 2:
            bar.setValue(target)
            self._follow_scroll_target = None
            self._follow_scroll_timer.stop()
            return
        step = int(diff * 0.28)
        if step == 0:
            step = 1 if diff > 0 else -1
        bar.setValue(current + step)

    def _app_is_foreground(self) -> bool:
        """Windows 下判断主窗口是否真的是前台窗口。

        isActiveWindow() 在窗口被别的程序盖住/最小化恢复后并不可靠，
        会导致字幕窗浮在别的软件上面。
        """
        window = self.window()
        if window is None or not window.isVisible() or window.isMinimized():
            return False
        try:
            import ctypes

            hwnd = int(window.winId())
            foreground = ctypes.windll.user32.GetForegroundWindow()
            if foreground == hwnd:
                return True
            root = ctypes.windll.user32.GetAncestor(foreground, 2)  # GA_ROOT
            return root == hwnd
        except Exception:
            return bool(window.isActiveWindow())

    def _sync_overlay_position(self):
        if self.video is None:
            return
        overlay = getattr(self, "subtitle_overlay", None)
        if overlay is None:
            return
        if not self.isVisible():
            if overlay.isVisible():
                overlay.hide()
            return
        if not overlay.isVisible() and not self._overlay_suppressed:
            # 从别的窗口切回来时，如果还停在字幕区间就重新显示
            self._update_overlay(self.waveform._position_ms)
        if overlay.isVisible():
            self._position_overlay()

    def _position_overlay(self):
        if getattr(self, "subtitle_overlay", None) is None or self.video is None:
            return
        host = self.video.videoWidget
        if not host.isVisible():
            return
        x = max(0, (host.width() - self.subtitle_overlay.width()) // 2)
        y = max(0, host.height() - self.subtitle_overlay.height() - 12)
        if self.subtitle_overlay.pos() != QPoint(x, y):
            self.subtitle_overlay.move(x, y)

    def seek_to(self, position_ms: int):
        self._check_loop_seek(position_ms)
        if self._reverse_playing:
            self._stop_reverse_playback(seek=False)
        position_ms = max(0, int(position_ms))
        self._vlc_position_ms = position_ms
        self._vlc_time = time.monotonic()
        if self.video is not None:
            self.video.vlc_player.setPosition(position_ms)
            if not self._video_primed:
                self._prime_video()
            self._update_overlay(position_ms)
        self.waveform.set_position(position_ms)
        # seek 之后的旧位置报点不要马上把播放头拉回去；
        # 用目标位置判断是否真正落位，长视频 seek 慢也不会在中途抖一下。
        self._seek_target_ms = position_ms
        self._position_guard_until = time.monotonic() + 2.5
        # 全屏弹窗/外部界面靠这个信号同步播放头
        self.positionChanged.emit(position_ms)

    def _prime_video(self):
        """libVLC 在从未播放过时 set_time 不会刷新画面。

        打开页面先静音播放一小段再暂停，之后点击字幕就能直接定位。
        """
        if self.video is None or self._video_primed:
            return
        self._video_primed = True
        self._priming = True
        # 记住初始化前的位置，播完这一小段后原样退回来
        self._prime_target_ms = int(self.waveform._position_ms)
        try:
            self.video.show()
            self.video.videoWidget.show()
            self.video.vlc_player.setMuted(True)
            self.video.play()
            QTimer.singleShot(250, self._disable_vlc_subtitles)
            self._vlc_position_ms = max(
                0, int(self.video.vlc_player.position())
            )
            self._vlc_time = time.monotonic()
            try:
                self.video.playBar.playButton.setPlay(True)
            except Exception:
                pass
            # VLC 真正开始播放需要一点时间，太早 pause 会没效果
            QTimer.singleShot(350, lambda: self._finish_prime(0))
        except Exception:
            pass

    def _finish_prime(self, attempt: int = 0):
        if self.video is None:
            return
        try:
            self.video.vlc_player.setMuted(False)
        except Exception:
            pass
        if not self._priming:
            # 用户已经主动点了播放/暂停，后面的预处理不能再抢控制权
            return
        if self._scrubbing:
            # 用户已经开始拖动了，不要在这里暂停/跳回旧位置
            self._priming = False
            return
        self._set_vlc_paused(True)
        self._play_state = False
        self._priming = False
        # 退回到初始化前的位置，不能停在“为了出第一帧多播的 350ms”上
        self.seek_to(self._prime_target_ms)
        self._rebuild_preview_ass()

    def _disable_vlc_subtitles(self):
        if self.video is None:
            return
        try:
            self.video.vlc_player._player.video_set_spu(-1)
        except Exception:
            pass

    def _select_preview_subtitle(self):
        self._disable_vlc_subtitles()

    def _schedule_preview_ass(self):
        # 字幕由卡拉 OK 覆盖窗绘制，不再生成 VLC 字幕轨
        return

    @staticmethod
    def _ass_time(ms: int) -> str:
        cs = max(0, int(round(ms / 10.0)))
        h, rem = divmod(cs, 360000)
        m, rem = divmod(rem, 6000)
        s, c = divmod(rem, 100)
        return f"{h}:{m:02d}:{s:02d}.{c:02d}"

    def _preview_ass_text(self) -> str:
        font = QApplication.font().family() or "Microsoft YaHei UI"
        header = (
            "[Script Info]\n"
            "ScriptType: v4.00+\n"
            "PlayResX: 1280\n"
            "PlayResY: 720\n"
            "WrapStyle: 2\n"
            "ScaledBorderAndShadow: yes\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Default,{font},54,&H008BF028,&H00FFFFFF,&H00000000,"
            "&H00000000,0,0,0,0,100,100,0,0,1,2,1,2,40,40,34,1\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
            "MarginV, Effect, Text\n"
        )
        lines = []
        for seg in self.segments:
            text = self._overlay_text(seg) or ""
            if not text.strip():
                continue
            total_cs = max(1, int(round((seg.end_time - seg.start_time) / 10)))
            chars = list(text.replace("\r", ""))
            per = max(1, total_cs // max(1, len(chars)))
            parts = [text.replace("\n", r"\N")]
            lines.append(
                f"Dialogue: 0,{self._ass_time(seg.start_time)},"
                f"{self._ass_time(seg.end_time)},Default,,0,0,0,,"
                + "".join(parts)
            )
        return header + "\n".join(lines) + "\n"

    def _rebuild_preview_ass(self):
        # 保留方法名给旧调用点，实际不再使用 VLC 字幕轨
        return

    def _select_latest_preview_subtitle(self):
        # add_slave(select=True) 会自动选中；不再枚举轨道，
        # python-vlc 多次枚举 SPU 描述在部分版本会原生崩溃。
        return

    def _on_playbar_clicked(self):
        """按检查页自己的状态切换播放/暂停，不依赖异步的 isPlaying()。"""
        if self.video is None:
            return
        if self.video.playBar.reverseButton.isChecked():
            if self._reverse_playing:
                self._stop_reverse_playback()
            else:
                self._start_reverse_playback()
            return
        if not self._video_primed:
            # 还没初始化过：直接开始播放，并取消“只为出第一帧”的预处理
            self._video_primed = True
            self._priming = False
            try:
                self.video.vlc_player.setMuted(False)
            except Exception:
                pass
            self.video.play()
            self._play_state = True
            self._vlc_position_ms = max(
                0, int(self.video.vlc_player.position())
            )
            self._vlc_time = time.monotonic()
            try:
                self.video.playBar.playButton.setPlay(True)
            except Exception:
                pass
            return
        want_play = not self._play_state
        if self._priming:
            # 初始化出帧还没结束，用户主动点了播放：不要在后面又被暂停
            self._priming = False
            want_play = True
        self._set_vlc_paused(not want_play)
        self._play_state = want_play
        self._vlc_position_ms = max(0, int(self.video.vlc_player.position()))
        self._vlc_time = time.monotonic()
        # 图标按“我们要的状态”设置，避免 libVLC 异步状态导致的图标错乱
        try:
            self.video.playBar.playButton.setPlay(want_play)
        except Exception:
            pass
        if not want_play:
            # 暂停后把波形对齐到播放器实际位置，不再停在补间超前的进度上
            self._sync_position_to_player()
            QTimer.singleShot(60, self._sync_position_to_player)

    def _sync_position_to_player(self):
        """暂停时只冻结界面位置，不要 seek 播放器。

        暂停瞬间再 set_time 会让 VLC 把缓冲里的声音播到新位置，
        听起来就是“暂停后声音又往前跑了一截”。等恢复播放时再对齐。
        """
        if self.video is None:
            return
        position = int(getattr(self.waveform, "_position_ms", 0))
        self._vlc_position_ms = position
        self._vlc_time = time.monotonic()
        self._position_guard_until = time.monotonic() + 0.35
        self.waveform.set_position(position)
        self.positionChanged.emit(position)
        self._update_overlay(position)

    def _is_text_editing(self) -> bool:
        focused = QApplication.focusWidget()
        if focused is None:
            focused = self.focusWidget()
        if isinstance(focused, (QLineEdit, QPlainTextEdit)):
            return True
        # 可编辑下拉框 / 数值框内部的输入控件也要让按键正常输入
        try:
            from PyQt5.QtWidgets import QAbstractSpinBox, QComboBox
            if isinstance(focused, QAbstractSpinBox):
                return True
            if isinstance(focused, QComboBox) and focused.isEditable():
                return True
        except Exception:
            pass
        return False

    def _on_muted_changed(self, muted: bool):
        # 用户自己点了静音/取消静音时，恢复播放不要擅自改他的选择
        self._pause_muted_by_us = False

    def _set_vlc_paused(self, paused: bool):
        """mpv 的暂停是幂等的；恢复前先把音频时钟对齐到界面位置。"""
        if self.video is None:
            return
        player = self.video.vlc_player
        if not paused and not self._play_state:
            # 以界面（波形）位置为准。播放条滑块的数值可能还是拖动前
            # 的旧值，曾经拿它兜底反而导致“从原位置开始播放”。
            target = int(getattr(self.waveform, "_position_ms", 0))
            try:
                player.setPosition(target)
            except Exception:
                pass
            self._vlc_position_ms = target
            self._vlc_time = time.monotonic()
            self._seek_target_ms = target
            self._position_guard_until = time.monotonic() + 2.5
        try:
            if paused:
                player.pause()
            else:
                player.play()
        except Exception:
            pass
        try:
            self.video.playBar.playButton.setPlay(not paused)
        except Exception:
            pass
        self._vlc_position_ms = max(0, int(player.position()))
        self._vlc_time = time.monotonic()

    def _on_scrub_started(self, position_ms: int):
        if self.video is None:
            return
        if self._reverse_playing:
            self._stop_reverse_playback(seek=False)
        self._scrubbing = True
        self._seek_target_ms = None
        self._scrub_preview_enabled = self._drag_preview_enabled()
        self._scrub_was_playing = self._play_state
        self._last_scrub_time = 0.0
        self._last_scrub_move = time.monotonic()
        self._scrub_paused = False
        self._scrub_seek_pending = False
        self._scrub_audio_pending = False
        self._scrub_audio_timer.stop()
        self._scrub_target_ms = max(0, int(position_ms))
        self._scrub_prev_ms = self._scrub_target_ms
        self._last_scrub_seek_ms = self._scrub_target_ms
        self._last_scrub_frame_time = 0.0
        if not self._video_primed:
            self._prime_video()
        if not self._scrub_preview_enabled:
            # 拖动实时预览关闭：拖动期间只暂停，不逐帧 seek、不出试听声，
            # 波形/播放头照常跟手；松手后一次性定位到目标位置。
            self._scrub_mute_before = True
            try:
                self._set_vlc_paused(True)
            except Exception:
                pass
            self._play_state = False
            self._scrub_paused = True
            self._vlc_position_ms = self._scrub_target_ms
            self._vlc_time = time.monotonic()
            self.waveform.set_position(self._scrub_target_ms)
            self.positionChanged.emit(self._scrub_target_ms)
            self._update_overlay(self._scrub_target_ms)
            return
        try:
            self.video.vlc_player.set_poll_paused(True)
        except Exception:
            pass
        # mpv 静音暂停，画面由单独 seek 跟随；声音走预解码 PCM。
        try:
            self._scrub_mute_before = bool(
                self.video.vlc_player._player.audio_get_mute()
            )
            self.video.vlc_player.setMuted(True)
        except Exception:
            self._scrub_mute_before = False
        self._set_vlc_paused(True)
        self._play_state = False
        self.seek_to(self._scrub_target_ms)
        self._scrub_paused = True
        try:
            self._scrub_audio_engine.start_scrub()
            self._scrub_audio_engine.set_position(
                self._scrub_target_ms, reverse=False, span_ms=90
            )
        except Exception:
            pass

    def _seek_scrub_frame(self, target_ms: int):
        """拖动时 mpv 保持暂停，只更新当前帧。"""
        if self.video is None:
            return
        try:
            # 拖动开始时已经暂停过，这里只 seek；不再每帧 set_pause
            # （libmpv 设置 pause 属性会阻塞约 50ms）。
            # 用播放器的精确 seek：直接写 time 属性会按关键帧跳，
            # 往回拖时画面容易停在旧位置或干脆不刷新。
            self.video.vlc_player.setPosition(int(target_ms))
        except Exception:
            pass

    def _scrub_audio_tick(self):
        """按最新鼠标位置更新画面和 PCM 试听，最多每 30ms 一次。"""
        if not self._scrubbing:
            self._scrub_audio_timer.stop()
            self._scrub_audio_pending = False
            return
        if not self._scrub_audio_pending:
            return
        self._scrub_audio_pending = False
        target = self._scrub_target_ms
        delta = target - self._last_scrub_seek_ms
        if abs(delta) < 8:
            return
        try:
            self.video.vlc_player.setPosition(int(target))
        except Exception:
            pass
        self._last_scrub_seek_ms = target

    def _scrub_tick(self):
        """按最新鼠标位置 seek，并对停住不动做静音处理。"""
        if not self._scrubbing or self.video is None:
            return
        if self._scrub_seek_pending:
            self._scrub_seek_pending = False
            delta = abs(self._scrub_target_ms - self._last_scrub_seek_ms)
            # 鼠标只抖了一两毫秒时不重新 seek，避免同一帧被反复播放
            if delta >= 8:
                try:
                    self.video.vlc_player.setMuted(False)
                    if self._scrub_paused:
                        self._set_vlc_paused(False)
                        self._scrub_paused = False
                    self._seek_scrub_frame(self._scrub_target_ms)
                    self._last_scrub_seek_ms = self._scrub_target_ms
                except Exception:
                    pass
        if not self._scrub_paused and (
            time.monotonic() - self._last_scrub_move > 0.18
        ):
            self._scrub_paused = True
            self._set_vlc_paused(True)

    def _on_scrub_moved(self, position_ms: int):
        self._check_loop_seek(position_ms)
        if self.video is None:
            return
        if not self._scrubbing:
            # 在滑槽上直接拖动时没有 sliderPressed，这里补一次开始，
            # 让界面播放头、波形和播放器一起跟手。
            self._on_scrub_started(int(position_ms))
        self._scrub_target_ms = max(0, int(position_ms))
        self._last_scrub_move = time.monotonic()
        self._vlc_position_ms = self._scrub_target_ms
        self._vlc_time = time.monotonic()
        # 波形/字幕/时间显示和视频画面都在同一次鼠标事件里立即更新，
        # 不再走 30ms 定时器节流；拖动时每一帧都跟着鼠标走。
        self.waveform.set_position(self._scrub_target_ms)
        self.positionChanged.emit(self._scrub_target_ms)
        self._update_overlay(self._scrub_target_ms)
        self._scrub_audio_pending = False
        self._scrub_audio_timer.stop()
        prev_ms = getattr(self, "_scrub_prev_ms", self._scrub_target_ms)
        self._scrub_prev_ms = self._scrub_target_ms
        if not getattr(self, "_scrub_preview_enabled", True):
            # 实时预览关闭：拖动中不 seek 视频也不出声，松手再定位。
            return
        # 拖到哪就放哪：预先解码的 PCM 从鼠标所在位置起播，
        # 往后拖正常播放，往回拖这一段倒放；鼠标一停就没有新片段。
        reverse = self._scrub_target_ms < prev_ms
        try:
            # 不再每个鼠标事件都重启 QAudioOutput，只替换待播片段。
            self._scrub_audio_engine.set_position(
                self._scrub_target_ms, reverse=reverse, span_ms=90
            )
        except Exception:
            pass
        now = time.monotonic()
        # 波形和 PCM 每个鼠标事件都立即跟手；mpv 的画面 seek 最高约 80Hz，
        # 避免高频 seek 排队把拖动拖慢。
        if (
            abs(self._scrub_target_ms - self._last_scrub_seek_ms) >= 4
            and now - getattr(self, "_last_scrub_frame_time", 0.0) >= 0.012
        ):
            self._last_scrub_frame_time = now
            self._seek_scrub_frame(self._scrub_target_ms)
            self._last_scrub_seek_ms = self._scrub_target_ms
        return

    def _on_progress_clicked(self, position_ms: int):
        """播放条点击跳转：当成一次完整的拖动，界面和播放器一起到位。"""
        if self.video is None or self._scrubbing:
            return
        position_ms = max(0, int(position_ms))
        self._on_scrub_started(position_ms)
        self._on_scrub_moved(position_ms)
        self._on_scrub_ended()

    def _on_scrub_ended(self):
        if self.video is None:
            self._scrub_timer.stop()
            self._scrubbing = False
            return
        if not self._scrubbing:
            # 已经结束过（例如松手事件和信号各来一次），不要重复 seek
            return
        self._scrub_timer.stop()
        self._scrub_audio_timer.stop()
        self._scrub_audio_pending = False
        self._scrub_audio_engine.stop()
        try:
            self.video.vlc_player.set_poll_paused(False)
        except Exception:
            pass
        self._vlc_position_ms = int(self._scrub_target_ms)
        self._vlc_time = time.monotonic()
        try:
            self.video.vlc_player.setPosition(int(self._scrub_target_ms))
            if not getattr(self, "_scrub_mute_before", False):
                self.video.vlc_player.setMuted(False)
        except Exception:
            pass
        # 精确 seek 是异步的，落位前播放器还会报几次旧位置。
        # 这段时间内忽略这些回报，否则波形会被拉回拖动前的位置，
        # 再点播放就从老位置开始。
        self._seek_target_ms = int(self._scrub_target_ms)
        self._position_guard_until = time.monotonic() + 2.5
        self._scrubbing = False
        self._scrub_paused = False
        self._scrub_seek_pending = False
        if self._scrub_was_playing:
            self._set_vlc_paused(False)
            self._play_state = True
        else:
            self._set_vlc_paused(True)
            self._play_state = False

    def toggle_play(self):
        if self._is_text_editing() or self.video is None:
            return
        if self.video.playBar.reverseButton.isChecked():
            if self._reverse_playing:
                self._stop_reverse_playback()
            else:
                self._start_reverse_playback()
            return
        if not self._video_primed:
            self._video_primed = True
            self._priming = False
            try:
                self.video.vlc_player.setMuted(False)
            except Exception:
                pass
            self.video.play()
            self._play_state = True
            return
        want_play = not self._play_state
        self._set_vlc_paused(not want_play)
        self._play_state = want_play
        if not want_play:
            self._sync_position_to_player()
            QTimer.singleShot(60, self._sync_position_to_player)

    def step_frame(self, direction: int):
        """左右方向键逐帧步进（不播放）。"""
        if self._is_text_editing() or self.video is None:
            return
        if self._reverse_playing:
            self._stop_reverse_playback(seek=False)
        if self._play_state:
            self._set_vlc_paused(True)
            self._play_state = False
        position = self.video.vlc_player.position() or self.waveform._position_ms
        step_ms = 1000.0 / max(1.0, self.fps)
        self.seek_to(int(max(0, position + direction * step_ms)))

    def _split_current_by_shortcut(self):
        focused = self.focusWidget()
        # 单元格/波形上的内联编辑框自己处理拆分；文稿编辑框里允许直接拆分
        if (
            isinstance(focused, (QLineEdit, QPlainTextEdit))
            and focused is not self.script_edit
        ):
            return
        # 文稿框里刚打的字先落盘，再打开拆分弹窗
        self._apply_script_edits()
        self.split_row_with_dialog(self.current_row)

    def _zoom_waveform(self, factor: float):
        self.waveform.zoom(factor)
        self.zoom_label.setText(
            self.tr("{0} 秒/屏").format(self.waveform.view_span_seconds())
        )

    # --------------------------------------------------------------- 表格联动
    def selected_rows(self) -> List[int]:
        return list(self._selected_rows)

    def select_row(self, row: int, seek: bool = True):
        self._set_selection([row], row, seek)

    def select_rows_from_waveform(self, rows):
        """波形框选/Ctrl 多选后同步到列表（不额外跳转播放位置）。"""
        self._set_selection(rows, rows[0] if rows else None, seek=False)

    def _set_selection(self, rows, primary=None, seek: bool = True):
        rows = sorted({int(r) for r in (rows or []) if 0 <= int(r) < len(self.segments)})
        if not rows:
            self._clear_selection()
            return
        primary = primary if primary in rows else rows[0]
        if self._loop_row is not None and primary != self._loop_row:
            self._stop_loop()
        if self.issue_filter.currentIndex() > 0 and any(self.table.isRowHidden(row) for row in rows):
            rows = [row for row in rows if not self.table.isRowHidden(row)]
            if not rows:
                self._clear_selection()
                return
            primary = primary if primary in rows else rows[0]
        self._syncing = True
        model = self.table.model()
        selection = self.table.selectionModel()
        selection.clearSelection()
        for row in rows:
            selection.select(
                model.index(row, 0),
                QItemSelectionModel.Select | QItemSelectionModel.Rows,
            )
        selection.setCurrentIndex(
            model.index(primary, 0), QItemSelectionModel.NoUpdate
        )
        self._highlight_rows(rows)
        self.table.scrollToItem(self.table.item(primary, 0))
        cursor = self.script_edit.textCursor()
        block = self.script_edit.document().findBlockByNumber(primary)
        if block.isValid():
            cursor.setPosition(block.position())
            self.script_edit.setTextCursor(cursor)
        self._syncing = False
        self.current_row = primary
        self._selected_rows = rows
        self.waveform.set_current_index(primary)
        self.waveform.set_selected_indices(rows)
        if self._fullscreen_dialog is not None:
            try:
                self._fullscreen_dialog.canvas.set_selected_indices(rows)
            except Exception:
                pass
        seg = self.segments[primary]
        if len(rows) > 1:
            self.status_label.setText(
                self.tr("已选 {0} 条 · 当前第 {1}/{2} 条").format(
                    len(rows), primary + 1, len(self.segments)
                )
            )
        else:
            self.status_label.setText(
                self.tr("第 {0}/{1} 条 · {2} → {3}").format(
                    primary + 1,
                    len(self.segments),
                    _format_ms(seg.start_time),
                    _format_ms(seg.end_time),
                )
            )
        # 定位到这句字幕的中间时刻：如果只跳到入点，视频里还没开始显示字幕。
        midpoint = seg.start_time + max(0, (seg.end_time - seg.start_time) // 2)
        if seek:
            self.seek_to(midpoint)
            self.waveform.focus_on(seg.start_time, seg.end_time)
            self._update_overlay(midpoint)
        else:
            # 首次加载/换字幕时播放位置还在 0，播放头必须对着 0 秒，
            # 不能把视野挪到第一句的中间，否则播放头会指错位置。
            self.waveform.set_position(self.waveform._position_ms)
            self._update_overlay(self.waveform._position_ms)
        self.zoom_label.setText(
            self.tr("{0} 秒/屏").format(self.waveform.view_span_seconds())
        )

    def _clear_selection(self):
        self._syncing = True
        try:
            self.table.clearSelection()
        finally:
            self._syncing = False
        self._selected_rows = []
        self.waveform.set_selected_indices([])
        if self._fullscreen_dialog is not None:
            try:
                self._fullscreen_dialog.canvas.set_selected_indices([])
            except Exception:
                pass

    def _banned_tooltip(self, hits) -> str:
        labels = []
        for hit in hits:
            label = f"{hit.matched}（{hit.categories_text}）"
            if label not in labels:
                labels.append(label)
        shown = "；".join(labels[:8])
        if len(labels) > 8:
            shown += self.tr(" 等 {0} 处").format(len(labels))
        return self.tr("违禁词：") + shown

    def _hallucination_tooltip(self, hit) -> str:
        source = getattr(hit, "matched_row", -1) + 1
        ratio = getattr(hit, "similarity", 0.0) * 100
        where = (
            self.tr("位于片尾静音区间")
            if getattr(hit, "silent", False)
            else self.tr("未校验静音，仅按文本判断")
        )
        return self.tr(
            "疑似幻觉字幕：与第 {0} 条字幕相似（{1:.0f}%），{2}；仅高亮，不会自动删除"
        ).format(source, ratio, where)

    def _reset_row_style(self, row: int):
        if not (0 <= row < self.table.rowCount()):
            return
        # 改样式会触发 itemChanged；样式不是用户编辑，不能让它反过来再清样式
        previous_syncing = self._syncing
        self._syncing = True
        try:
            overlong = False
            if 0 <= row < len(self.segments):
                overlong = (
                    count_words(self.segments[row].text or "")
                    > self.line_limit
                )
            banned = getattr(self, "_banned_hits_by_row", {}).get(row)
            hallucination = getattr(self, "_hallucination_rows", {}).get(row)
            for col in range(self.table.columnCount()):
                item = self.table.item(row, col)
                if item is None:
                    continue
                item.setData(Qt.BackgroundRole, None)
                item.setData(Qt.ForegroundRole, None)
            text_item = self.table.item(row, 3)
            overlong_tip = self.tr("超出单行上限：{0}/{1}").format(
                count_words(self.segments[row].text or "")
                if 0 <= row < len(self.segments)
                else 0,
                self.line_limit,
            )
            if banned:
                bg = QBrush(QColor(255, 82, 82, 42))
                for col in range(self.table.columnCount()):
                    item = self.table.item(row, col)
                    if item is not None:
                        item.setBackground(bg)
                for col in (3, 4):
                    item = self.table.item(row, col)
                    if item is not None:
                        item.setForeground(QColor("#FF6B6B"))
                if text_item is not None:
                    tip = self._banned_tooltip(banned)
                    if hallucination:
                        tip += "\n" + self._hallucination_tooltip(hallucination)
                    text_item.setToolTip(tip)
                return
            if hallucination:
                bg = QBrush(QColor(168, 85, 247, 52))
                for col in range(self.table.columnCount()):
                    item = self.table.item(row, col)
                    if item is not None:
                        item.setBackground(bg)
                if text_item is not None:
                    tip = self._hallucination_tooltip(hallucination)
                    if overlong:
                        text_item.setForeground(QColor("#F0A020"))
                        tip += "\n" + overlong_tip
                    text_item.setToolTip(tip)
                return
            if overlong:
                if text_item is not None:
                    text_item.setForeground(QColor("#F0A020"))
                    text_item.setToolTip(overlong_tip)
            elif text_item is not None:
                text_item.setToolTip("")
        finally:
            self._syncing = previous_syncing

    def _highlight_rows(self, rows):
        """选中行整行绿色；只改动差集，播放跟随时不重刷整张表。"""
        selected = set(rows)
        previous = getattr(self, "_highlighted_rows", set())
        if previous == selected:
            return
        green = QBrush(QColor("#28F08B"))
        dark_text = QColor("#102010")
        previous_syncing = self._syncing
        self._syncing = True
        try:
            # 先清掉不再选中的行（恢复超长提示色）
            for row in previous - selected:
                self._reset_row_style(row)
            # 再只给新选中的行上色
            for row in selected - previous:
                if not (0 <= row < self.table.rowCount()):
                    continue
                for col in range(self.table.columnCount()):
                    item = self.table.item(row, col)
                    if item is None:
                        continue
                    item.setBackground(green)
                    item.setForeground(dark_text)
        finally:
            self._syncing = previous_syncing
        self._highlighted_rows = selected

    def _highlight_row(self, selected: int):
        self._highlight_rows([selected])

    def _on_row_selected(self):
        if self._syncing:
            return
        rows = sorted(
            {i.row() for i in self.table.selectionModel().selectedRows()
             if not self.table.isRowHidden(i.row())}
        )
        if not rows:
            if self._selected_rows:
                self._selected_rows = []
                self.waveform.set_selected_indices([])
                if self._fullscreen_dialog is not None:
                    try:
                        self._fullscreen_dialog.canvas.set_selected_indices([])
                    except Exception:
                        pass
            return
        if rows == self._selected_rows:
            return
        current = self.table.currentRow()
        primary = current if current in rows else rows[0]
        self._set_selection(rows, primary, seek=True)

    def _on_cell_clicked(self, row: int, _col: int):
        # Ctrl/Shift 多选时单击其中一行，只移动当前行，不要把多选打散
        if self._syncing:
            return
        modifiers = getattr(self, "_table_click_modifiers", Qt.NoModifier)
        if modifiers & (Qt.ControlModifier | Qt.MetaModifier | Qt.ShiftModifier):
            # 选择集合已经由 itemSelectionChanged 同步过了
            return
        if row in self._selected_rows:
            self._set_selection(self._selected_rows, row, seek=True)
        else:
            self.select_row(row)

    def _on_wave_selection(self, rows):
        if not rows:
            self._clear_selection()
            return
        self._set_selection(rows, rows[0], seek=False)

    def _on_fixed_playhead_changed(self, checked: bool):
        cfg.set(cfg.inspector_fixed_playhead, bool(checked))
        self.waveform.set_fixed_playhead(bool(checked))

    def _drag_preview_enabled(self) -> bool:
        check = getattr(self, "drag_preview_check", None)
        if check is not None:
            return bool(check.isChecked())
        try:
            return bool(cfg.inspector_drag_preview.value)
        except Exception:
            return True

    def _on_drag_preview_changed(self, checked: bool):
        cfg.set(cfg.inspector_drag_preview, bool(checked))

    def _on_script_cursor(self):
        if self._syncing:
            return
        row = self.script_edit.textCursor().blockNumber()
        if 0 <= row < len(self.segments) and row != self.current_row:
            self.select_row(row)

    def _on_script_changed(self):
        if self._syncing:
            return
        self._last_user_edit_time = time.monotonic()
        self._debounce.start()

    def _apply_script_edits(self):
        if self._syncing:
            return
        self._snapshot()
        changed = False
        document = self.script_edit.document()
        self._syncing = True
        for row, seg in enumerate(self.segments):
            block = document.findBlockByNumber(row)
            if not block.isValid():
                continue
            text = block.text().replace("\n", " ").strip()
            if text != (seg.text or "").replace("\n", " ").strip():
                seg.text = text
                item = self.table.item(row, 3)
                if item is not None:
                    item.setText(text)
                self._refresh_row_meta(row)
                changed = True
        self._syncing = False
        if changed:
            self._mark_dirty()
            self._update_overlong()
            self._schedule_preview_ass()

    def _on_item_changed(self, item: QTableWidgetItem):
        if self._syncing:
            return
        self._last_user_edit_time = time.monotonic()
        row = item.row()
        column = item.column()
        if not (0 <= row < len(self.segments)):
            return
        self._snapshot()
        seg = self.segments[row]
        if column == 3:
            # 保留用户输入的换行；文稿区一行对应一条字幕，只显示单行
            seg.text = item.text().strip()
            display = seg.text.replace("\r\n", "\n").replace("\n", " ")
            self._syncing = True
            block = self.script_edit.document().findBlockByNumber(row)
            if block.isValid():
                cursor = self.script_edit.textCursor()
                cursor.setPosition(block.position())
                cursor.movePosition(cursor.EndOfBlock, cursor.KeepAnchor)
                cursor.insertText(display)
            self._syncing = False
        elif column == 4 and self._multitrack and self._multitrack_mode == 0:
            seg.translated_text = item.text().strip()
        elif column == 0:
            parts = re.split(
                r"\s*[~～]\s*", item.text().strip().replace("\n", " ")
            )
            if len(parts) != 2:
                parts = re.split(r"\s+-\s+", item.text().strip())
            parsed = (
                (_parse_ms(parts[0]), _parse_ms(parts[1]))
                if len(parts) == 2
                else (None, None)
            )
            if parsed[0] is None or parsed[1] is None:
                self._syncing = True
                item.setText(
                    f"{_format_ms(seg.start_time)} ~ {_format_ms(seg.end_time)}"
                )
                self._syncing = False
                return
            start, end = parsed
            seg.start_time = min(start, end - 1)
            seg.end_time = max(end, start + 1)
        if row in getattr(self, "_hallucination_rows", {}):
            self._hallucination_rows.pop(row, None)
        self._refresh_row_meta(row)
        self._update_multitrack_lines()
        self._mark_dirty()
        self._update_overlong()
        self._schedule_preview_ass()

    def _on_wave_block_edited(self, row: int, text: str):
        """波形上直接改完字。"""
        self._apply_editor_text(row, text)
        self.waveform.update()

    def _on_wave_translation_edited(self, row: int, text: str):
        """多轨模式下在波形第二行改译文。"""
        self._apply_editor_text(row, text, translated=True)
        self.waveform.update()

    def _on_block_split_requested(self, row: int, offset: int):
        """波形/全屏内联编辑框里按 Shift+回车拆分。"""
        if not (0 <= row < len(self.segments)):
            return
        self._split_segment(row, offset)

    def _finish_table_edit(self):
        """拖动/缩放波形前，先把字幕列表里正在编辑的单元格提交掉。"""
        if self.table.state() != QAbstractItemView.EditingState:
            return
        editor = self.table.viewport().findChild(QPlainTextEdit)
        if editor is not None:
            editor.clearFocus()
        self.table.setFocus()

    def _apply_editor_text(self, row: int, text: str, translated: bool = False):
        """编辑器提交：字幕内容保留原始换行，表格/文稿只做单行展示。"""
        if not (0 <= row < len(self.segments)):
            return
        self._snapshot()
        seg = self.segments[row]
        display = text.replace("\r\n", "\n").replace("\n", " ")
        self._syncing = True
        if translated:
            seg.translated_text = text
            item = self.table.item(row, 4)
            if item is not None:
                item.setText(display)
        else:
            seg.text = text
            item = self.table.item(row, 3)
            if item is not None:
                item.setText(display)
            block = self.script_edit.document().findBlockByNumber(row)
            if block.isValid():
                cursor = self.script_edit.textCursor()
                cursor.setPosition(block.position())
                cursor.movePosition(cursor.EndOfBlock, cursor.KeepAnchor)
                cursor.insertText(display)
        self._syncing = False
        self._overlay_current = None
        # 文本被改动后，该行旧的违禁词标记不再准确，先清掉
        if row in getattr(self, "_banned_hits_by_row", {}):
            self._banned_hits_by_row.pop(row, None)
        if row in getattr(self, "_hallucination_rows", {}):
            self._hallucination_rows.pop(row, None)
        self._refresh_row_meta(row)
        self._fit_row_height(row)
        self._update_multitrack_lines()
        self._mark_dirty()
        if not translated:
            self._update_overlong()
        self._schedule_preview_ass()

    def _refresh_row_meta(self, row: int):
        seg = self.segments[row]
        self._syncing = True
        self.table.item(row, 0).setText(self._time_display(seg))
        self.table.item(row, 1).setText(
            f"{max(0, seg.end_time - seg.start_time) / 1000:.2f}s"
        )
        count = count_words(seg.text or "")
        self.table.item(row, 2).setText(str(count))
        if self._multitrack:
            second_item = self.table.item(row, 4)
            if second_item is not None:
                second_item.setText(
                    self._second_line_text(seg).replace("\n", " ")
                )
        self._reset_row_style(row)
        self._syncing = False

    def _on_wave_view_changed(self, start_ms: int, span_ms: int):
        # 播放时这个回调每帧都会来；只有缩放/时长变了才动滚动条和文字，
        # 避免每秒上百次布局。
        # 波形可能在底部栏之前完成初始化，按范围初始化时也会先发一次信号。
        if not getattr(self, "_wave_bottom_ready", False):
            return
        label = self.tr("{0} 秒/屏").format(
            max(1, int(round(span_ms / 1000)))
        )
        if self.zoom_label.text() != label:
            self.zoom_label.setText(label)
        duration = self.waveform._duration_ms
        if duration <= 0:
            self.wave_scroll.setEnabled(False)
            return
        self.wave_scroll.setEnabled(True)
        last_duration = getattr(self, "_last_wave_duration", -1)
        last_span = getattr(self, "_last_wave_span", -1)
        self.wave_scroll.blockSignals(True)
        if int(duration) != last_duration:
            self.wave_scroll.setRange(0, max(1, int(duration)))
            self._last_wave_duration = int(duration)
        if int(span_ms) != last_span:
            self.wave_scroll.setPageStep(max(1, span_ms))
            self.wave_scroll.setSingleStep(max(100, span_ms // 10))
            self._last_wave_span = int(span_ms)
        if self.waveform.is_fixed_playhead():
            # 固定播放头：位置值 = view_start + 半屏，范围正好是 [0, duration]
            value = int(start_ms + span_ms // 2)
        else:
            # 非固定播放头：位置值就是视野左端
            value = int(start_ms)
        value = max(0, min(value, int(duration)))
        if self.wave_scroll.value() != value:
            self.wave_scroll.setValue(value)
        self.wave_scroll.blockSignals(False)

    def _on_wave_scroll(self, value: int):
        span = self.waveform._view_span_ms
        if self.waveform.is_fixed_playhead():
            value = value - span // 2
        self.waveform.set_view_start(value)

    def _on_wave_block_move_started(self, row: int):
        """拖动整条字幕前先存一份撤销快照。"""
        self._last_history_time = 0
        self._snapshot()

    def _on_waveform_times_changed(self, row: int):
        """在波形上拖动字幕出入点后，刷新列表和状态。"""
        if not (0 <= row < len(self.segments)):
            return
        if row not in self._selected_rows:
            # 拖出入点也算操作这一条：同步选中，但不要跳播放位置
            self._selected_rows = [row]
            self.waveform.set_selected_indices([row])
            self._syncing = True
            try:
                self.table.selectRow(row)
            finally:
                self._syncing = False
            self._highlight_rows([row])
        self.current_row = row
        if row in getattr(self, "_hallucination_rows", {}):
            self._hallucination_rows.pop(row, None)
        self._refresh_row_meta(row)
        self._mark_dirty()
        seg = self.segments[row]
        self.status_label.setText(
            self.tr("第 {0}/{1} 条 · {2} → {3}").format(
                row + 1,
                len(self.segments),
                _format_ms(seg.start_time),
                _format_ms(seg.end_time),
            )
        )
        self.waveform.set_current_index(row)
        self._schedule_preview_ass()

    def _update_overlong(self):
        over = sum(
            1 for seg in self.segments if count_words(seg.text or "") > self.line_limit
        )
        if over:
            self.overlong_label.setText(
                self.tr("超长 {0} 条（上限 {1}）").format(over, self.line_limit)
            )
        else:
            self.overlong_label.setText("")

    def _refresh_issues(self):
        self._issue_timer.stop()
        groups = issue_rows(self.segments, self.line_limit)
        counts = [len(self.segments)] + [len(rows) for rows in groups]
        for i, count in enumerate(counts):
            self.issue_filter.setItemText(i, f"{self.issue_names[i]} ({count})")
        mode = self.issue_filter.currentIndex()
        visible = groups[mode - 1] if mode > 0 else None
        if visible is None and not self.table.verticalHeader().hiddenSectionCount():
            return
        self._follow_scroll_timer.stop()
        old_syncing = self._syncing
        self._syncing = True
        try:
            for row in range(self.table.rowCount()):
                hide = visible is not None and row not in visible
                if self.table.isRowHidden(row) != hide:
                    self.table.setRowHidden(row, hide)
            if any(self.table.isRowHidden(row) for row in self._selected_rows):
                self._clear_selection()
        finally:
            self._syncing = old_syncing

    def check_banned_words(self):
        """检查 YouTube / TikTok 违禁与风险词，并高亮命中的字幕行。"""
        if not self.segments:
            InfoBar.info(
                self.tr("违禁词检查"),
                self.tr("当前没有字幕可检查"),
                duration=3000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        scanner = PlatformWordsScanner()
        if not scanner.available:
            InfoBar.warning(
                self.tr("违禁词检查"),
                self.tr("未找到违禁词词库文件"),
                duration=5000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return

        hits_by_row = {}
        all_hits = []
        for row, seg in enumerate(self.segments):
            pieces = []
            if (seg.text or "").strip():
                pieces.append(seg.text)
            if (seg.translated_text or "").strip():
                pieces.append(seg.translated_text)
            row_hits = scanner.scan_row(row, "\n".join(pieces))
            if row_hits:
                hits_by_row[row] = row_hits
                all_hits.extend(row_hits)

        self._banned_hits_by_row = hits_by_row
        for row in range(self.table.rowCount()):
            if row not in getattr(self, "_highlighted_rows", set()):
                self._reset_row_style(row)
        for row, row_hits in hits_by_row.items():
            item = self.table.item(row, 3)
            if item is not None:
                item.setToolTip(self._banned_tooltip(row_hits))

        if not all_hits:
            InfoBar.success(
                self.tr("违禁词检查"),
                self.tr("未发现常见 YouTube / TikTok 违禁或风险词"),
                duration=4000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return

        InfoBar.warning(
            self.tr("违禁词检查"),
            self.tr("发现 {0} 条字幕含风险词，已高亮标记").format(
                len(hits_by_row)
            ),
            duration=5000,
            parent=self,
            position=InfoBarPosition.BOTTOM,
        )
        dialog = BannedWordsDialog(all_hits, self.segments, self)
        dialog.exec_()

    def _invalidate_hallucinations(self):
        self._hallucination_generation = (
            getattr(self, "_hallucination_generation", 0) + 1
        )
        self._hallucination_rows = {}

    def _set_hallucination_busy(self, busy: bool):
        button = getattr(self, "hallucination_button", None)
        if button is not None:
            button.setEnabled(not busy)
            button.setText(
                self.tr("检测中…") if busy else self.tr("检测幻觉字幕")
            )

    def check_hallucinations(self):
        """检测片尾疑似幻觉字幕并高亮，不删除也不改写任何字幕。"""
        if not self.segments:
            InfoBar.info(
                self.tr("幻觉字幕检测"),
                self.tr("当前没有字幕可检测"),
                duration=3000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        thread = getattr(self, "_hallucination_thread", None)
        if thread is not None and thread.isRunning():
            return
        self._finish_table_edit()
        self._hallucination_rows = {}
        for row in range(self.table.rowCount()):
            if row not in getattr(self, "_highlighted_rows", set()):
                self._reset_row_style(row)
        thread = HallucinationDetectThread(
            self._hallucination_generation,
            self.segments,
            self.video_path,
            self,
        )
        thread.done.connect(self._on_hallucination_done)
        thread.failed.connect(self._on_hallucination_failed)
        thread.finished.connect(self._on_hallucination_finished)
        self._hallucination_thread = thread
        self._set_hallucination_busy(True)
        thread.start()

    def _on_hallucination_done(self, generation: int, hits):
        if generation != self._hallucination_generation:
            return
        self._hallucination_rows = dict(hits or {})
        for row in range(self.table.rowCount()):
            if row not in getattr(self, "_highlighted_rows", set()):
                self._reset_row_style(row)
        if not self._hallucination_rows:
            InfoBar.success(
                self.tr("幻觉字幕检测"),
                self.tr("未发现疑似幻觉字幕"),
                duration=4000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        count = len(self._hallucination_rows)
        if any(
            getattr(hit, "silent", False)
            for hit in self._hallucination_rows.values()
        ):
            message = self.tr(
                "发现 {0} 条疑似片尾幻觉字幕，已高亮标记（不会自动删除）"
            ).format(count)
        elif self.video_path:
            message = self.tr(
                "静音校验未完成，仅按文本重复判断；发现 {0} 条疑似幻觉字幕，"
                "已高亮标记（不会自动删除）"
            ).format(count)
        else:
            message = self.tr(
                "未导入音视频，仅按文本重复判断；发现 {0} 条疑似幻觉字幕，"
                "已高亮标记（不会自动删除）"
            ).format(count)
        InfoBar.warning(
            self.tr("幻觉字幕检测"),
            message,
            duration=6000,
            parent=self,
            position=InfoBarPosition.BOTTOM,
        )

    def _on_hallucination_failed(self, generation: int, error: str):
        if generation != self._hallucination_generation:
            return
        InfoBar.error(
            self.tr("幻觉字幕检测"),
            self.tr("检测失败：{0}").format(error),
            duration=5000,
            parent=self,
            position=InfoBarPosition.BOTTOM,
        )

    def _on_hallucination_finished(self):
        self._hallucination_thread = None
        self._set_hallucination_busy(False)

    # --------------------------------------------------------------- 编辑操作
    def _handle_app_key(self, event) -> bool:
        """窗口级兜底快捷键：焦点在按钮/表格/下拉框上时也不被控件吞掉。"""
        if (
            QApplication.activeModalWidget() is not None
            or QApplication.activePopupWidget() is not None
        ):
            return False
        if not self.isVisible():
            return False
        window = self.window()
        if window is None or not window.isVisible() or not window.isActiveWindow():
            return False
        try:
            active = QApplication.activeWindow()
            if active is not None and active is not window:
                return False
        except Exception:
            pass
        if self._is_text_editing():
            return False
        key = event.key()
        mods = event.modifiers() & ~Qt.KeypadModifier
        if key == Qt.Key_Space and mods in (Qt.NoModifier, Qt.ControlModifier):
            if event.isAutoRepeat():
                return True
            self.toggle_play()
            return True
        if key in (Qt.Key_Left, Qt.Key_Right) and mods == Qt.NoModifier:
            self.step_frame(-1 if key == Qt.Key_Left else 1)
            return True
        if key in (Qt.Key_Return, Qt.Key_Enter) and (
            mods & (Qt.ShiftModifier | Qt.ControlModifier)
        ) and not (mods & Qt.AltModifier):
            self._split_current_by_shortcut()
            return True
        if key == Qt.Key_Z and mods == Qt.ControlModifier:
            self.undo()
            return True
        if key == Qt.Key_Delete and mods == Qt.NoModifier:
            self.delete_selected_rows()
            return True
        return False

    def _release_text_focus_for_click(self, obj):
        """点击波形/视频/表格等非输入区域时，把焦点从文本框拿走。

        波形和视频控件默认不接受焦点；如果之前刚在文稿/搜索框里打过字，
        焦点会一直留在文本框里，之后按空格就变成输入空格而不是播放暂停。
        """
        if not self.isVisible():
            return
        focused = QApplication.focusWidget()
        if not isinstance(focused, (QLineEdit, QPlainTextEdit)):
            return
        target = obj if isinstance(obj, QWidget) else None
        while target is not None:
            if target is focused:
                return
            target = target.parentWidget()
        if focused is self.script_edit:
            try:
                self._apply_script_edits()
            except Exception:
                pass
        focused.clearFocus()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Resize and obj is getattr(self, "table_pane", None):
            self.table_title.setVisible(event.size().width() >= 226)
        if event.type() == QEvent.MouseButtonPress:
            try:
                # 应用级事件过滤器在 Windows 上会先收到 QWindow 级别的鼠标事件；
                # 此时 obj 不是 QWidget，无法判断点击的是不是编辑框内部，
                # 如果直接清焦点会把正在编辑的单元格/波形字幕框立刻关掉。
                # 只处理已经派发到具体 QWidget 的事件。
                if (
                    event.button() == Qt.LeftButton
                    and isinstance(obj, QWidget)
                ):
                    self._release_text_focus_for_click(obj)
            except Exception:
                pass
        if event.type() == QEvent.KeyPress and self._handle_app_key(event):
            return True
        # 播放条松手（无论按的是圆点还是滑槽）都要结束拖动，
        # 否则播放位置一直停在拖动开始时，点播放又回到老位置。
        if event.type() == QEvent.MouseButtonRelease:
            try:
                bar = getattr(getattr(self, "video", None), "playBar", None)
                slider = getattr(bar, "progressSlider", None)
                handle = getattr(slider, "handle", None)
                if slider is not None and (obj is slider or obj is handle):
                    if self._scrubbing:
                        self._on_scrub_ended()
            except Exception:
                pass
        if not hasattr(self, "table"):
            # 页面还在 _build_ui 里，表格等控件尚未创建
            return super().eventFilter(obj, event)
        if obj is self.script_edit and event.type() == QEvent.KeyPress:
            if event.key() in (Qt.Key_Return, Qt.Key_Enter) and (
                event.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier)
            ):
                self._split_current_by_shortcut()
                return True
        # 某些 qfluentwidgets 表格会吞掉 customContextMenuRequested，
        # 这里直接在 viewport 上兜底，保证右键一定能出菜单。
        if obj is self.table.viewport() and event.type() == QEvent.ContextMenu:
            self._show_context_menu(event.pos())
            return True
        if obj is self.video_holder and event.type() == QEvent.Resize:
            self._fit_video_widget()
        window = self.window()
        if obj is window:
            if event.type() == QEvent.WindowStateChange:
                if window.isMinimized():
                    if self.subtitle_overlay is not None:
                        self.subtitle_overlay.hide()
                    return False
            if event.type() in (QEvent.Move, QEvent.Resize, QEvent.WindowStateChange):
                # 窗口一动就立刻跟随，不等 120ms 同步定时器
                if (
                    self.subtitle_overlay is not None
                    and self.subtitle_overlay.isVisible()
                ):
                    self._position_overlay()
        return super().eventFilter(obj, event)

    def _show_context_menu(self, pos: QPoint):
        vp = self.table.viewport()
        # 不同 Qt/qfluentwidgets 版本给过来的 pos 可能带表头偏移，
        # 直接以鼠标真实位置为准，保证点到哪行就弹哪行。
        cursor_pos = vp.mapFromGlobal(QCursor.pos())
        if vp.rect().contains(cursor_pos):
            pos = cursor_pos
        global_pos = vp.mapToGlobal(pos)
        index = self.table.indexAt(pos)
        if index.isValid():
            row = index.row()
            if row not in self._selected_rows:
                self._set_selection([row], row, seek=False)
        else:
            rows = self._selected_rows or sorted(
                {i.row() for i in self.table.selectionModel().selectedRows()}
            )
            if not rows:
                return
            row = self.current_row if self.current_row in rows else rows[0]
        self.show_block_menu(
            row,
            global_pos,
            parent=self.table,
        )

    def show_block_menu(self, index: int, global_pos, parent=None, refresh=None):
        """列表、底部波形、全屏波形共用的右键菜单。"""
        from qfluentwidgets import RoundMenu

        if not (0 <= index < len(self.segments)):
            return
        # 右键点在多选范围内就保留多选，否则只选中这一条
        if self.table.isRowHidden(index):
            self.issue_filter.setCurrentIndex(0)
        if index not in self._selected_rows:
            self._set_selection([index], index, seek=False)
        target_rows = (
            list(self._selected_rows)
            if len(self._selected_rows) > 1
            else [index]
        )
        menu = RoundMenu(parent=parent or self)

        def run(action):
            action()
            if refresh is not None:
                refresh()

        # RoundMenu.addAction 只接受 Action 对象，传字符串会在建菜单时抛异常，
        # 菜单还没显示就没了（之前右键“没反应”的根因）。
        def add(text: str, icon=None) -> Action:
            action = Action(icon, text, menu) if icon is not None else Action(text, menu)
            menu.addAction(action)
            return action

        play_action = add(self.tr("播放本句"), FIF.PLAY)
        looping = self._loop_row == index
        loop_action = add(self.tr("停止循环") if looping else self.tr("单句循环"))
        loop_action.setEnabled(self.video is not None)
        loop_action.triggered.connect(self._stop_loop if looping else lambda: self._start_loop(index))
        menu.addSeparator()
        above_action = add(self.tr("向上插入空字幕"), FIF.ADD)
        below_action = add(self.tr("向下插入空字幕"), FIF.ADD)
        menu.addSeparator()
        merge_prev_action = add(self.tr("合并上一行"))
        merge_next_action = add(self.tr("合并下一行"))
        menu.addSeparator()
        split_action = add(self.tr("从这里拆分…"))
        delete_text = (
            self.tr("删除（{0} 条）").format(len(target_rows))
            if len(target_rows) > 1
            else self.tr("删除")
        )
        delete_action = add(delete_text, FIF.DELETE)
        menu.addSeparator()
        translate_action = add(self.tr("翻译…"))
        banned_action = add(self.tr("检查违禁词"), FIF.FLAG)
        hallucination_action = add(self.tr("检测幻觉字幕"), FIF.SEARCH)

        play_action.triggered.connect(lambda: run(lambda: self.play_row(index)))
        above_action.triggered.connect(
            lambda: run(lambda: self.insert_empty_relative(index, True))
        )
        below_action.triggered.connect(
            lambda: run(lambda: self.insert_empty_relative(index, False))
        )
        merge_prev_action.triggered.connect(
            lambda: run(lambda: self.merge_with_prev(index))
        )
        merge_next_action.triggered.connect(
            lambda: run(lambda: self.merge_with_next(index))
        )
        split_action.triggered.connect(
            lambda: run(lambda: self.split_row_with_dialog(index))
        )
        delete_action.triggered.connect(
            lambda: run(lambda: self.delete_rows(list(target_rows)))
        )
        translate_action.triggered.connect(
            lambda: run(lambda: self.translate_row(index, global_pos))
        )
        banned_action.triggered.connect(
            lambda: run(self.check_banned_words)
        )
        hallucination_action.triggered.connect(
            lambda: run(self.check_hallucinations)
        )
        merge_prev_action.setEnabled(index > 0)
        merge_next_action.setEnabled(index + 1 < len(self.segments))
        # qfluentwidgets 的 RoundMenu.exec() 是“显示后立即返回”，不是阻塞式。
        # 必须自己保留引用，否则函数一返回菜单就被回收，右键看起来毫无反应。
        self._active_menu = menu
        overlay = getattr(self, "subtitle_overlay", None)
        if overlay is not None:
            overlay.hide()
        menu.aboutToHide.connect(self._clear_active_menu)
        menu.exec(global_pos)

    def _clear_active_menu(self):
        self._active_menu = None
        self._update_overlay(self.waveform._position_ms)

    def insert_empty_relative(self, row: int, above: bool):
        """从当前字幕里抽 0.5 秒给空字幕，绝不和相邻字幕重叠。

        - 向下插入：抽当前字幕的最后 0.5 秒；
        - 向上插入：抽当前字幕的最开始 0.5 秒。
        """
        if not self.segments:
            self.segments.append(ASRDataSeg("", 0, 500))
            self._rebuild_all()
            self.select_row(0)
            self._begin_edit(0)
            self._mark_dirty()
            return
        if not (0 <= row < len(self.segments)):
            return
        seg = self.segments[row]
        duration = max(0, seg.end_time - seg.start_time)
        if duration < 2:
            return
        # 最多抽 0.5 秒，且至少给原字幕留一半时长
        take = min(500, max(1, duration // 2))
        if above:
            new_start = seg.start_time
            new_end = seg.start_time + take
            seg.start_time = new_end
            insert_at = row
        else:
            new_end = seg.end_time
            new_start = seg.end_time - take
            seg.end_time = new_start
            insert_at = row + 1
        self.segments.insert(
            insert_at, ASRDataSeg("", new_start, max(new_start + 1, new_end))
        )
        self._rebuild_all()
        self.select_row(insert_at)
        self._begin_edit(insert_at)
        self._mark_dirty()

    def merge_with_prev(self, row: int):
        if row > 0:
            self.merge_rows([row - 1, row])

    def merge_with_next(self, row: int):
        if row + 1 < len(self.segments):
            self.merge_rows([row, row + 1])

    def translate_row(self, row: int, global_pos):
        if not (0 <= row < len(self.segments)):
            return
        dialog = QuickTranslateDialog(self.segments[row], self)
        dialog.setGeometry(global_pos.x(), global_pos.y(), 460, 360)
        if dialog.exec():
            translated = dialog.result_text().strip()
            if translated:
                self.segments[row].translated_text = translated
                self._refresh_row_meta(row)
                self._update_multitrack_lines()
                self._mark_dirty()
                self._update_overlong()
                self._schedule_preview_ass()

    def _update_loop_status(self):
        looping = self._loop_row is not None
        self.loop_stop.setVisible(looping)
        if looping:
            self.loop_stop.setText(self.tr("停止循环 · 第 {0} 条").format(self._loop_row + 1))
        if self._fullscreen_dialog is not None:
            title = self.tr("波形对照字幕")
            if looping:
                title += self.tr(" · 第 {0} 条循环中").format(self._loop_row + 1)
            self._fullscreen_dialog.loop_title.setText(title)

    def _stop_loop(self):
        if self._loop_row is not None:
            self._loop_row = None
            self._update_loop_status()

    def _start_loop(self, row):
        if self.video is None or not 0 <= row < len(self.segments):
            return
        seg = self.segments[row]
        end = min(seg.end_time, self.waveform._duration_ms or seg.end_time)
        if end <= max(0, seg.start_time):
            InfoBar.warning(self.tr("无法循环"), self.tr("这一句没有可播放的时间区间"), parent=self)
            return
        self.video.playBar.reverseButton.setChecked(False)
        self.select_row(row, seek=False)
        self._loop_row = row
        self._loop_until = end
        self._update_loop_status()
        self.seek_to(seg.start_time)
        self._set_vlc_paused(False)
        self._play_state = True

    def _check_loop_seek(self, position):
        row = self._loop_row
        if row is not None and not self.segments[row].start_time <= position < self._loop_until:
            self._stop_loop()

    def play_row(self, row: int):
        self._stop_loop()
        if not (0 <= row < len(self.segments)):
            return
        seg = self.segments[row]
        if self.video is not None:
            self.seek_to(seg.start_time)
            self._set_vlc_paused(False)
            self._play_state = True
        else:
            self.seek_to(seg.start_time)

    def split_row(self, row: int):
        """按文稿光标拆分（保留原来的右键行为）。"""
        if not (0 <= row < len(self.segments)):
            return
        text = (self.segments[row].text or "").strip()
        offset = 0
        if row == self.script_edit.textCursor().blockNumber():
            offset = self.script_edit.textCursor().positionInBlock()
        if offset <= 0 or offset >= len(text):
            offset = len(text) // 2
        self._split_segment(row, offset)

    def split_row_with_dialog(self, row: int):
        """从字幕列表拆分：弹窗里选择具体断点，时间自动对齐附近停顿。"""
        if not (0 <= row < len(self.segments)):
            return
        dialog = SplitSubtitleDialog(self.segments[row], self)
        if not dialog.exec():
            return
        self._split_segment(row, dialog.cursor_offset())

    def _find_quiet_point(self, row: int, estimate_ms: int) -> int:
        """在估算点附近找能量最低的位置，作为新的字幕断点。"""
        seg = self.segments[row]
        if not self._peaks:
            return estimate_ms
        window_ms = 600
        i0 = max(0, int((estimate_ms - window_ms) / self._bucket_ms))
        i1 = min(
            len(self._peaks) - 1,
            int((estimate_ms + window_ms) / self._bucket_ms),
        )
        if i1 <= i0:
            return estimate_ms
        chunk = self._peaks[i0:i1 + 1]
        min_peak = min(chunk)
        avg_peak = sum(chunk) / len(chunk)
        if min_peak <= max(0.05, avg_peak * 0.45):
            index = i0 + chunk.index(min_peak)
            quiet = int(index * self._bucket_ms + self._bucket_ms / 2)
            quiet = max(seg.start_time + 100, min(seg.end_time - 100, quiet))
            return quiet
        return estimate_ms

    def _split_segment(self, row: int, offset: int):
        if not (0 <= row < len(self.segments)):
            return
        seg = self.segments[row]
        text = (seg.text or "").strip()
        if len(text) < 2:
            return
        offset = max(0, min(int(offset), len(text)))
        if offset <= 0 or offset >= len(text):
            offset = len(text) // 2
        left_text, right_text = text[:offset].strip(), text[offset:].strip()
        if not left_text or not right_text:
            return

        total = max(1, count_words(text))
        left_ratio = max(1, count_words(left_text)) / total
        estimate = seg.start_time + int(
            (seg.end_time - seg.start_time) * left_ratio
        )
        split_time = self._find_quiet_point(row, estimate)
        split_time = int(round(split_time / 10.0) * 10)
        split_time = max(
            seg.start_time + 100, min(seg.end_time - 100, split_time)
        )

        self._snapshot()
        translated = (seg.translated_text or "").strip()
        if translated:
            weights = [
                max(1, count_words(left_text)),
                max(1, count_words(right_text)),
            ]
            translated_pieces = split_translation_by_weights(
                translated, weights
            )
        else:
            translated_pieces = ["", ""]
        left = ASRDataSeg(
            left_text,
            seg.start_time,
            split_time,
            translated_text=(
                translated_pieces[0] if translated_pieces else ""
            ),
        )
        right = ASRDataSeg(
            right_text,
            split_time,
            seg.end_time,
            translated_text=(
                translated_pieces[1] if len(translated_pieces) > 1 else ""
            ),
        )
        self.segments[row:row + 1] = [left, right]
        self._rebuild_all()
        self.select_row(row)
        self._mark_dirty()

    def insert_empty_row(self):
        """工具栏「加空字幕」：默认在当前字幕后面抽 0.5 秒。"""
        self.insert_empty_relative(max(0, self.current_row), False)

    def edit_segment(self, row: int):
        """双击波形上的字幕条时，直接进入列表里对应行的编辑状态。"""
        if not (0 <= row < len(self.segments)):
            return
        self.select_row(row, seek=False)
        self.table.scrollToItem(self.table.item(row, 3))
        self._begin_edit(row)

    def _begin_edit(self, row: int):
        item = self.table.item(row, 3)
        if item is not None:
            QTimer.singleShot(0, lambda: self.table.editItem(item))

    def merge_rows(self, rows: List[int]):
        rows = [r for r in rows if 0 <= r < len(self.segments)]
        if len(rows) < 2:
            return
        rows.sort()
        first, last = self.segments[rows[0]], self.segments[rows[-1]]
        merged = ASRDataSeg(
            " ".join((self.segments[r].text or "").strip() for r in rows).strip(),
            first.start_time,
            last.end_time,
            translated_text=" ".join(
                (self.segments[r].translated_text or "").strip() for r in rows
            ).strip(),
        )
        self._snapshot()
        for r in reversed(rows):
            del self.segments[r]
        self.segments.insert(rows[0], merged)
        self._rebuild_all()
        self.select_row(rows[0])
        self._mark_dirty()

    def delete_rows(self, rows: List[int]):
        rows = sorted({r for r in rows if 0 <= r < len(self.segments)})
        if not rows:
            return
        self._snapshot()
        for r in reversed(rows):
            del self.segments[r]
        self._selected_rows = []
        self._rebuild_all()
        if self.segments:
            self.select_row(min(rows[0], len(self.segments) - 1))
        else:
            self._clear_selection()
            self.status_label.setText(self.tr("未选择字幕"))
        self._mark_dirty()

    def delete_selected_rows(self):
        """Del 快捷键：删除选中的一条或多条字幕。"""
        if self._is_text_editing():
            return
        rows = list(self._selected_rows)
        if not rows:
            return
        self.delete_rows(rows)

    def _rebuild_all(self):
        self._stop_loop()
        self.asr_data.segments = self.segments
        self._syncing = True
        self.table.setRowCount(0)
        self.table.setRowCount(len(self.segments))
        for row, seg in enumerate(self.segments):
            self._set_row(row, seg)
        self.script_edit.setPlainText(
            "\n".join((seg.text or "").replace("\n", " ") for seg in self.segments)
        )
        self._syncing = False
        self._overlay_current = None
        self._highlighted_rows = set()
        self._banned_hits_by_row = {}
        self._invalidate_hallucinations()
        self._play_seg_index = -1
        QTimer.singleShot(0, self._fit_all_rows)
        self.waveform.set_segments(self.segments)
        self._selected_rows = [
            r for r in self._selected_rows if r < len(self.segments)
        ]
        self.waveform.set_selected_indices(self._selected_rows)
        self.waveform.set_current_index(self.current_row)
        self._update_overlong()
        self._refresh_issues()
        self._update_empty_state()
        self._update_multitrack_lines()
        self._schedule_preview_ass()
        if self._fullscreen_dialog is not None:
            try:
                self._fullscreen_dialog.refresh()
            except Exception:
                pass

    # --------------------------------------------------------------- 搜索替换
    def find_next(self, backward: bool = False):
        if self._debounce.isActive():
            self._debounce.stop()
            self._apply_script_edits()
        query = self.search_edit.text()
        if not query:
            return
        total = len(self.segments)
        if total == 0:
            return
        pattern = re.compile(re.escape(query), re.IGNORECASE)
        step = -1 if backward else 1
        start = self.current_row
        for i in range(1, total + 1):
            row = (start + step * i) % total
            seg = self.segments[row]
            if self.table.isRowHidden(row):
                continue
            if pattern.search(seg.text or "") or pattern.search(seg.translated_text or ""):
                self.select_row(row)
                return
        InfoBar.info(
            self.tr("未找到"),
            self.tr("没有包含「{0}」的字幕").format(query),
            duration=2000,
            parent=self,
            position=InfoBarPosition.BOTTOM,
        )

    def _replace_matches(self, rows, single=False):
        query = self.search_edit.text()
        if not query:
            return 0
        if self._debounce.isActive():
            self._debounce.stop()
            self._apply_script_edits()
        pattern = re.compile(re.escape(query), re.IGNORECASE)
        replacement = self.replace_edit.text()
        count = 0
        for row in rows:
            if self.table.isRowHidden(row):
                continue
            seg = self.segments[row]
            for field in ("text", "translated_text"):
                text = getattr(seg, field) or ""
                # 替换框是纯文本，保留反斜杠和类似 \1 的输入。
                value, hits = pattern.subn(lambda _: replacement, text, count=int(single))
                if not hits:
                    continue
                if not count:
                    self._last_history_time = 0
                    self._snapshot()
                setattr(seg, field, value)
                count += hits
                if single:
                    break
        if count:
            self._rebuild_all()
            self._mark_dirty()
        return count

    def replace_current(self):
        if 0 <= self.current_row < len(self.segments):
            self._replace_matches([self.current_row], single=True)
            self.find_next()

    def replace_all(self):
        if not self.search_edit.text():
            return
        count = self._replace_matches(range(len(self.segments)))
        InfoBar.success(
            self.tr("替换完成"),
            self.tr("共替换 {0} 处").format(count),
            duration=2500,
            parent=self,
            position=InfoBarPosition.BOTTOM,
        )

    # ------------------------------------------------------------------ 保存
    def _mark_dirty(self):
        self._dirty = True
        self.title.setToolTip(self.tr("正在等待自动保存草稿"))
        self._stop_loop()
        self._issue_timer.start(160)
        if self._draft_due is None:
            self._draft_due = time.monotonic() + 10
        remaining = int((self._draft_due - time.monotonic()) * 1000)
        self._draft_timer.start(max(0, min(2000, remaining)))
        self._update_title()

    def _flush_draft(self):
        if self._debounce.isActive():
            self._debounce.stop()
            self._apply_script_edits()
        if self._draft_due is not None:
            self._write_draft()

    def _write_draft(self):
        self._draft_timer.stop()
        if not self._dirty:
            return
        try:
            self._draft.write(self._state_rows())
        except OSError as exc:
            InfoBar.warning(self.tr("无法保存草稿"), str(exc), parent=self)
            return
        self._draft_due = None
        self.title.setToolTip(self.tr("已保存本地草稿，原字幕尚未修改"))

    def _clear_draft(self):
        self._draft_timer.stop()
        self._draft_due = None
        self.title.setToolTip("")
        try:
            self._draft.clear()
        except OSError as exc:
            InfoBar.warning(self.tr("未能清除旧草稿"), str(exc), parent=self)
        self._draft = InspectorDraft(self.subtitle_path, self.video_path)

    def _offer_draft(self):
        if not self._draft_pending or not self.isVisible() or self._dirty:
            return
        self._draft_pending = False
        try:
            draft = self._draft.read()
        except (OSError, KeyError, TypeError, ValueError) as exc:
            InfoBar.warning(self.tr("无法读取本地草稿"), str(exc), parent=self)
            return
        if draft is None:
            return
        base, rows = draft
        label = Path(self.subtitle_path or self.video_path or self.tr("未命名字幕")).name
        detail = self.tr("{0} 有一份未保存的草稿（{1} 条）。恢复只会载入编辑器，不会改写原文件。").format(label, len(rows))
        if base != self._draft.base:
            detail += self.tr("\n原字幕已发生变化，建议恢复后另存为新文件。")
        dialog = MessageBox(self.tr("恢复字幕草稿？"), detail, self.window())
        dialog.yesButton.setText(self.tr("恢复草稿"))
        dialog.cancelButton.setText(self.tr("放弃草稿"))
        dialog.cancelButton.clicked.connect(self._clear_draft)
        if not dialog.exec():
            return
        self._snapshot()
        self._draft.base = base
        self.segments = rows
        self.current_row = 0
        self._selected_rows = []
        self._rebuild_all()
        if rows:
            self.select_row(0, seek=False)
        self._mark_dirty()

    def _confirm_overwrite(self, target):
        if not self._draft.source or Path(target).resolve() != self._draft.source.resolve():
            return True
        if self._draft.fingerprint() == self._draft.base:
            return True
        dialog = MessageBox(self.tr("原字幕已发生变化"),
                            self.tr("继续保存将覆盖外部修改。可取消后另存为新文件。"), self.window())
        dialog.yesButton.setText(self.tr("仍然覆盖"))
        dialog.cancelButton.setText(self.tr("取消"))
        return bool(dialog.exec())

    def _update_title(self):
        mark = " *" if self._dirty else ""
        self.title.setText(self.tr("精准检查字幕") + mark)

    def _state_rows(self):
        return [[seg.text, seg.translated_text, seg.start_time, seg.end_time]
                for seg in self.segments]

    def _state_json(self) -> str:
        return json.dumps(self._state_rows(), ensure_ascii=False)

    def _capture_initial_state(self):
        self._initial_state = self._state_json()

    def restore_initial_state(self):
        """把字幕恢复到刚打开时的状态（可以用 Ctrl+Z 撤回这次恢复）。"""
        if not self._initial_state:
            return
        try:
            state = json.loads(self._initial_state)
        except Exception:
            return
        if self._state_json() == self._initial_state:
            InfoBar.info(
                self.tr("无需恢复"),
                self.tr("字幕已经是打开时的初始状态。"),
                duration=2500,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        # 先把当前状态压进历史，恢复错了还能 Ctrl+Z 回来
        self._last_history_time = 0
        self._snapshot()
        restored = [
            ASRDataSeg(
                text=text,
                start_time=start,
                end_time=end,
                translated_text=translated,
            )
            for text, translated, start, end in state
        ]
        self.segments = restored
        self.asr_data.segments = restored
        self.current_row = 0
        self._selected_rows = []
        self._rebuild_all()
        if restored:
            self.select_row(0, seek=False)
        self._mark_dirty()
        InfoBar.success(
            self.tr("已恢复初始状态"),
            self.tr("字幕已恢复到刚打开时的内容，Ctrl+Z 可撤回。"),
            duration=3000,
            parent=self,
            position=InfoBarPosition.BOTTOM,
        )

    def auto_align_timeline(self):
        """用本地小模型校正时间轴（后台线程执行，可再次点击停止）。"""
        self._apply_script_edits()
        if (
            self._align_thread is not None
            and self._align_thread.isRunning()
        ):
            self._align_thread.cancel()
            self.status_label.setText(self.tr("正在停止校正…"))
            return
        if not self.segments:
            InfoBar.info(
                self.tr("没有字幕"),
                self.tr("请先导入字幕文件，再校正时间轴。"),
                duration=2500,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        if not self.video_path:
            InfoBar.warning(
                self.tr("没有视频或音频"),
                self.tr("请先导入对应的视频或音频，才能分析语音位置。"),
                duration=3500,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        if not models_available():
            InfoBar.warning(
                self.tr("对齐模型不可用"),
                self.tr("程序目录里的对齐模型文件不完整，请重新安装或更新。"),
                duration=4000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        try:
            duration = int(self.waveform._duration_ms or 0)
            if duration <= 0:
                duration = int(get_media_duration_ms(self.video_path) or 0)
        except Exception:
            duration = 0
        thread = TimelineAlignThread(
            list(self.segments), self.video_path, duration, self
        )
        thread.progress.connect(self._on_align_progress)
        thread.done.connect(self._on_align_done)
        thread.failed.connect(self._on_align_failed)
        self._align_thread = thread
        self.align_button.setText(self.tr("停止校正"))
        self.status_label.setText(self.tr("正在校正时间轴…"))
        thread.start()

    def _on_align_progress(self, done: int, total: int, message: str):
        if self._align_thread is None:
            return
        if message:
            self.status_label.setText(message)
        try:
            percent = int(done / max(1, total) * 100)
            self.align_button.setText(
                self.tr("停止校正 {0}%").format(min(100, max(0, percent)))
            )
        except Exception:
            pass

    def _finish_align_button(self):
        self.align_button.setText(self.tr("校正时间轴"))
        self.align_button.setEnabled(True)

    def _on_align_done(self, result):
        self._align_thread = None
        self._finish_align_button()
        message = getattr(result, "message", "") or ""
        if message == "已取消":
            self.status_label.setText(self.tr("已取消校正"))
            InfoBar.info(
                self.tr("已取消"),
                self.tr("已停止校正时间轴，字幕保持不变。"),
                duration=2500,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        changes = dict(getattr(result, "changes", {}) or {})
        if not changes:
            blocked = (
                "字幕语言" in message
                or "不稳定" in message
                or "不可靠" in message
            )
            title = (
                self.tr("未修改时间轴")
                if blocked
                else self.tr("时间轴无需校正")
            )
            self.status_label.setText(title)
            if blocked:
                InfoBar.warning(
                    title,
                    message,
                    duration=5000,
                    parent=self,
                    position=InfoBarPosition.BOTTOM,
                )
            else:
                InfoBar.info(
                    title,
                    message
                    or self.tr(
                        "所有字幕都已经对齐到语音位置，没有做任何修改。"
                    ),
                    duration=3500,
                    parent=self,
                    position=InfoBarPosition.BOTTOM,
                )
            return
        self._last_history_time = 0
        self._snapshot()
        applied = 0
        for idx, (new_start, new_end, _engine, _conf) in changes.items():
            if 0 <= idx < len(self.segments):
                self.segments[idx].start_time = int(new_start)
                self.segments[idx].end_time = int(new_end)
                applied += 1
        if applied <= 0:
            self._history.pop()
            return
        self._rebuild_all()
        if self.segments:
            self.select_row(
                min(self.current_row, len(self.segments) - 1), seek=False
            )
        self._mark_dirty()
        self.status_label.setText(
            self.tr("已校正 {0} 条字幕").format(applied)
        )
        engines = " / ".join(
            sorted((getattr(result, "engine_counts", {}) or {}).keys())
        )
        detail = (
            self.tr("已修正 {0} 条偏移字幕").format(applied)
            + (f"（{engines}）" if engines else "")
            + self.tr("，其余字幕保持不变；Ctrl+Z 可撤回。")
        )
        InfoBar.success(
            self.tr("时间轴已校正"),
            detail,
            duration=4500,
            parent=self,
            position=InfoBarPosition.BOTTOM,
        )

    def _on_align_failed(self, error: str):
        self._align_thread = None
        self._finish_align_button()
        self.status_label.setText(self.tr("校正失败"))
        InfoBar.error(
            self.tr("校正失败"),
            error,
            duration=5000,
            parent=self,
            position=InfoBarPosition.BOTTOM,
        )

    def _cancel_timeline_align(self):
        thread = getattr(self, "_align_thread", None)
        if thread is not None and thread.isRunning():
            thread.cancel()

    # ------------------------------------------------------------ 语义拆分字幕
    def _prepare_audio_gap_splits(self, gap_sec: float) -> int:
        """设置音频停顿断开的阈值（毫秒）。"""
        gap_ms = max(200, int(round(float(gap_sec) * 1000)))
        self._semantic_gap_list = []
        return gap_ms

    def _segment_gap_cuts(self, start: int, end: int, gap_ms: int):
        """找出字幕内部超过阈值的安静间隔（返回中心毫秒，间隔毫秒）。"""
        duration = int(end) - int(start)
        if (
            duration < 240
            or not self._peaks
            or self._bucket_ms <= 0
            or gap_ms <= 0
        ):
            return []
        bucket = self._bucket_ms
        i0 = max(0, int(round(start / bucket)))
        i1 = min(len(self._peaks), int(round(end / bucket)))
        chunk = self._peaks[i0:i1]
        if len(chunk) < 3:
            return []
        ordered = sorted(chunk)
        speech_level = float(ordered[int(len(ordered) * 0.90)])
        if speech_level <= 0.0005:
            return []
        # 以本段语音电平为参照：低于语音峰值约 -18dB 持续超过阈值即视为停顿。
        # 不依赖整条音频的静音占比，长视频里只有少数几处停顿也能检测到。
        threshold = speech_level * 0.12
        min_silent = max(1, int(round(gap_ms / bucket)))
        min_part = max(80, min(200, duration // 4))
        cuts = []
        index = 0
        n = len(chunk)
        while index < n:
            if chunk[index] >= threshold:
                index += 1
                continue
            run_start = index
            while index < n and chunk[index] < threshold:
                index += 1
            run_end = index
            if run_end - run_start < min_silent:
                continue
            # 必须夹在字幕中间，且两侧都还有语音，才适合作为断点
            if run_start <= 0 or run_end >= n:
                continue
            gap_start = start + run_start * bucket
            gap_end = start + run_end * bucket
            if gap_start <= start + min_part or gap_end >= end - min_part:
                continue
            cuts.append(
                ((gap_start + gap_end) // 2, (run_end - run_start) * bucket)
            )
        return cuts

    def _speech_threshold_for_range(self, start: int, end: int):
        """取该时间范围内的人声电平阈值（与停顿检测一致），用于估算有效语音时长。"""
        if not self._peaks or self._bucket_ms <= 0:
            return None
        bucket = self._bucket_ms
        i0 = max(0, int(round(start / bucket)))
        i1 = min(len(self._peaks), int(round(end / bucket)))
        chunk = self._peaks[i0:i1]
        if len(chunk) < 3:
            return None
        ordered = sorted(chunk)
        speech_level = float(ordered[int(len(ordered) * 0.90)])
        if speech_level <= 0.0005:
            return None
        return speech_level * 0.12

    def _active_speech_ms(self, start: int, end: int, threshold) -> int:
        if threshold is None or not self._peaks or self._bucket_ms <= 0:
            return max(1, int(end) - int(start))
        bucket = self._bucket_ms
        i0 = max(0, int(round(start / bucket)))
        i1 = min(len(self._peaks), int(round(end / bucket)))
        if i1 <= i0:
            return max(1, int(end) - int(start))
        active = 0
        for value in self._peaks[i0:i1]:
            if value >= threshold:
                active += 1
        if active <= 0:
            return 1
        return max(1, active * bucket)

    def _split_segment_at_gaps(self, seg: ASRDataSeg, gap_ms: int):
        """把跨过大段语音停顿的一条字幕拆成多条。"""
        text = (seg.text or "").strip()
        if len(text) < 2:
            return [seg]
        start, end = int(seg.start_time), int(seg.end_time)
        cuts = self._segment_gap_cuts(start, end, gap_ms)
        if not cuts:
            return [seg]
        word_count = max(1, count_words(text))
        # 每条至少保留 MIN_PIECE_WORDS 个词，避免拆出一个词或只有标点的碎片
        max_parts = min(word_count // MIN_PIECE_WORDS, len(text))
        if max_parts < 2:
            return [seg]
        if len(cuts) > max_parts - 1:
            # 停顿比文本能拆的段数还多时，优先保留最长的停顿
            cuts = sorted(cuts, key=lambda item: item[1], reverse=True)
            cuts = sorted(cuts[: max_parts - 1])
        bounds = [start] + [cut[0] for cut in cuts] + [end]
        # 保证每段至少 60ms，避免极短残片
        for i in range(1, len(bounds) - 1):
            bounds[i] = max(bounds[i], bounds[i - 1] + 60)
        for i in range(len(bounds) - 2, 0, -1):
            bounds[i] = min(bounds[i], bounds[i + 1] - 60)
        if any(bounds[i + 1] - bounds[i] < 40 for i in range(len(bounds) - 1)):
            return [seg]
        # 按每段里的“有效语音时长”分配文字，而不是把停顿/首尾静音也算进去；
        # 否则一边只有一两个词、另一边很长时，词会被错误分到短的一边。
        threshold = self._speech_threshold_for_range(start, end)
        weights = [
            self._active_speech_ms(bounds[i], bounds[i + 1], threshold)
            for i in range(len(bounds) - 1)
        ]
        if sum(weights) <= len(weights):
            weights = [
                max(1, bounds[i + 1] - bounds[i])
                for i in range(len(bounds) - 1)
            ]
        pieces = split_translation_by_weights(text, weights)
        if len(pieces) != len(weights) or any(not p.strip() for p in pieces):
            return [seg]
        if any(count_words(piece) < MIN_PIECE_WORDS for piece in pieces):
            return [seg]
        translated = (seg.translated_text or "").strip()
        if translated:
            piece_weights = [max(1, count_words(piece)) for piece in pieces]
            translated_pieces = split_translation_by_weights(
                translated, piece_weights
            )
        else:
            translated_pieces = [""] * len(pieces)
        return [
            ASRDataSeg(
                piece.strip(),
                bounds[i],
                max(bounds[i] + 1, bounds[i + 1]),
                translated_text=(
                    translated_pieces[i]
                    if i < len(translated_pieces)
                    else ""
                ),
            )
            for i, piece in enumerate(pieces)
        ]

    def semantic_split_with_dialog(self):
        """根据语义把超过最大词数的字幕拆成多条字幕。"""
        self._apply_script_edits()
        if not self.segments:
            InfoBar.info(
                self.tr("没有字幕"),
                self.tr("请先导入字幕文件，再按语义拆分。"),
                duration=2500,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        if (
            self._semantic_split_thread is not None
            and self._semantic_split_thread.isRunning()
        ):
            return
        dialog = SemanticSplitDialog(self.window())
        if not dialog.exec_():
            return
        max_words = int(cfg.inspector_semantic_split_max_words.value or 12)
        gap_sec = float(cfg.inspector_semantic_split_gap_sec.value or 0.8)
        gap_sec = max(0.2, min(5.0, gap_sec))
        self._semantic_gap_sec = gap_sec
        gap_ms = self._prepare_audio_gap_splits(gap_sec)
        has_overlong = any(
            count_words(seg.text or "") > max_words for seg in self.segments
        )
        has_gap = any(
            count_words(seg.text or "") >= MIN_PIECE_WORDS * 2
            and self._segment_gap_cuts(
                int(seg.start_time), int(seg.end_time), gap_ms
            )
            and len((seg.text or "").strip()) >= 2
            for seg in self.segments
        )
        if not has_overlong and not has_gap:
            InfoBar.info(
                self.tr("无需拆分"),
                self.tr(
                    "没有超过 {0} 个词、也没有跨过 {1:.1f} 秒音频停顿的字幕。"
                ).format(max_words, gap_sec),
                duration=3000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        if not semantic_split_model_available():
            InfoBar.info(
                self.tr("语义模型不可用"),
                self.tr("将使用本地规则按词数拆分。"),
                duration=3000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
        thread = SemanticSplitThread(
            [seg.text or "" for seg in self.segments], max_words, self
        )
        thread.progress.connect(self._on_semantic_progress)
        thread.done.connect(self._on_semantic_done)
        thread.failed.connect(self._on_semantic_failed)
        self._semantic_split_thread = thread
        self.semantic_split_button.setEnabled(False)
        self.semantic_split_button.setText(self.tr("拆分中…"))
        self.status_label.setText(self.tr("正在按语义拆分…"))
        thread.start()

    def _on_semantic_progress(self, done: int, total: int, message: str):
        if self._semantic_split_thread is None:
            return
        if message:
            self.status_label.setText(message)
        try:
            percent = int(done / max(1, total) * 100)
            self.semantic_split_button.setText(
                self.tr("拆分中 {0}%").format(min(100, max(0, percent)))
            )
        except Exception:
            pass

    def _finish_semantic_button(self):
        self.semantic_split_button.setEnabled(True)
        self.semantic_split_button.setText(self.tr("语义拆分"))

    def _semantic_split_bounds(self, row: int, seg, weights: List[int]):
        pieces_count = len(weights)
        start, end = int(seg.start_time), int(seg.end_time)
        duration = max(1, end - start)
        if pieces_count <= 1:
            return [start, end]
        if duration < pieces_count * 60:
            return [
                start + int(duration * i / pieces_count)
                for i in range(pieces_count + 1)
            ]
        total = max(1, sum(weights))
        bounds = [start]
        acc = 0
        min_step = max(30, min(120, duration // (pieces_count * 2)))
        for k in range(pieces_count - 1):
            acc += max(1, weights[k])
            estimate = start + int(duration * acc / total)
            snapped = self._find_quiet_point(row, estimate)
            snapped = int(round(snapped / 10.0) * 10)
            remaining = pieces_count - 1 - k
            low = bounds[-1] + min_step
            high = end - min_step * remaining
            if low <= high:
                snapped = max(low, min(high, snapped))
            else:
                snapped = low
            bounds.append(snapped)
        bounds.append(end)
        # 兜底保证严格递增且不越界
        for i in range(1, len(bounds)):
            if bounds[i] <= bounds[i - 1]:
                bounds[i] = bounds[i - 1] + 10
        if bounds[-1] > end:
            bounds[-1] = max(end, start + pieces_count)
        return bounds

    def _on_semantic_done(self, result):
        self._semantic_split_thread = None
        self._finish_semantic_button()
        message = getattr(result, "message", "") or ""
        if message == "已取消":
            self.status_label.setText(self.tr("已取消语义拆分"))
            InfoBar.info(
                self.tr("已取消"),
                self.tr("已停止语义拆分，字幕保持不变。"),
                duration=2500,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        pieces_map = dict(getattr(result, "pieces", {}) or {})
        gap_ms = max(200, int(round(self._semantic_gap_sec * 1000)))
        old_count = len(self.segments)
        new_segments: List[ASRDataSeg] = []
        first_changed = None
        changed_rows = 0
        gap_split_count = 0
        for row, seg in enumerate(self.segments):
            pieces = pieces_map.get(row)
            intermediates: List[ASRDataSeg] = []
            if pieces and len(pieces) >= 2:
                weights = [max(1, count_words(piece)) for piece in pieces]
                bounds = self._semantic_split_bounds(row, seg, weights)
                translated_pieces = (
                    split_translation_by_weights(seg.translated_text, weights)
                    if (seg.translated_text or "").strip()
                    else [""] * len(pieces)
                )
                for k, piece in enumerate(pieces):
                    intermediates.append(
                        ASRDataSeg(
                            piece.strip(),
                            bounds[k],
                            max(bounds[k] + 1, bounds[k + 1]),
                            translated_text=(
                                translated_pieces[k]
                                if k < len(translated_pieces)
                                else ""
                            ),
                        )
                    )
            else:
                intermediates = [seg]

            expanded: List[ASRDataSeg] = []
            for mid in intermediates:
                parts = self._split_segment_at_gaps(mid, gap_ms)
                if len(parts) > 1:
                    gap_split_count += 1
                expanded.extend(parts)

            row_changed = (
                bool(pieces and len(pieces) >= 2)
                or len(expanded) != 1
                or expanded[0] is not seg
            )
            if row_changed:
                changed_rows += 1
                if first_changed is None:
                    first_changed = len(new_segments)
            new_segments.extend(expanded)

        unchanged = (
            len(new_segments) == len(self.segments)
            and all(a is b for a, b in zip(new_segments, self.segments))
        )
        if unchanged:
            self.status_label.setText(self.tr("没有需要拆分的字幕"))
            InfoBar.info(
                self.tr("无需拆分"),
                message or self.tr("没有需要拆分的字幕。"),
                duration=3000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        self._last_history_time = 0
        self._snapshot()
        self.segments = new_segments
        self.asr_data.segments = self.segments
        self._rebuild_all()
        if first_changed is not None and first_changed < len(self.segments):
            self.select_row(first_changed, seek=False)
        self._mark_dirty()
        self.status_label.setText(
            self.tr("已拆分为 {0} 条字幕").format(len(self.segments))
        )
        detail = self.tr(
            "已拆分 {0} 条字幕，共 {1} 条（原 {2} 条）"
        ).format(changed_rows, len(self.segments), old_count)
        if gap_split_count:
            detail += self.tr("，其中 {0} 处按音频停顿断开").format(
                gap_split_count
            )
        detail += self.tr("；Ctrl+Z 可撤回。")
        InfoBar.success(
            self.tr("拆分完成"),
            detail,
            duration=4500,
            parent=self,
            position=InfoBarPosition.BOTTOM,
        )

    def _on_semantic_failed(self, error: str):
        self._semantic_split_thread = None
        self._finish_semantic_button()
        self.status_label.setText(self.tr("语义拆分失败"))
        InfoBar.error(
            self.tr("语义拆分失败"),
            error,
            duration=5000,
            parent=self,
            position=InfoBarPosition.BOTTOM,
        )

    def _cancel_semantic_split(self):
        thread = getattr(self, "_semantic_split_thread", None)
        if thread is not None and thread.isRunning():
            thread.cancel()

    # ------------------------------------------------------------ 局部重新转录
    def _refresh_status_label_after_mode(self):
        if self._selected_rows and 0 <= self.current_row < len(self.segments):
            seg = self.segments[self.current_row]
            if len(self._selected_rows) > 1:
                self.status_label.setText(
                    self.tr("已选 {0} 条 · 当前第 {1}/{2} 条").format(
                        len(self._selected_rows),
                        self.current_row + 1,
                        len(self.segments),
                    )
                )
            else:
                self.status_label.setText(
                    self.tr("第 {0}/{1} 条 · {2} → {3}").format(
                        self.current_row + 1,
                        len(self.segments),
                        _format_ms(seg.start_time),
                        _format_ms(seg.end_time),
                    )
                )
        elif self.segments:
            row = max(0, min(self.current_row, len(self.segments) - 1))
            seg = self.segments[row]
            self.status_label.setText(
                self.tr("第 {0}/{1} 条 · {2} → {3}").format(
                    row + 1,
                    len(self.segments),
                    _format_ms(seg.start_time),
                    _format_ms(seg.end_time),
                )
            )
        else:
            self.status_label.setText(self.tr("未选择字幕"))

    def _reset_retranscribe_for_new_data(self):
        thread = getattr(self, "_retranscribe_thread", None)
        if thread is not None and thread.isRunning():
            thread.cancel()
        self._retranscribe_range_mode = False
        self._retranscribe_preview_data = None
        wave = getattr(self, "waveform", None)
        if wave is not None:
            wave.set_range_select_mode(False)
        btn = getattr(self, "retranscribe_button", None)
        if btn is not None:
            btn.setText(self.tr("局部重转录"))
            if thread is None or not thread.isRunning():
                btn.setEnabled(True)

    def _exit_retranscribe_range_mode(self, clear_range: bool = True):
        self._retranscribe_range_mode = False
        wave = getattr(self, "waveform", None)
        if wave is not None:
            wave.set_range_select_mode(False, clear_range=clear_range)
        btn = getattr(self, "retranscribe_button", None)
        if btn is not None:
            btn.setText(self.tr("局部重转录"))
            thread = getattr(self, "_retranscribe_thread", None)
            if thread is None or not thread.isRunning():
                btn.setEnabled(True)
        self._refresh_status_label_after_mode()

    def toggle_retranscribe_range_mode(self):
        thread = getattr(self, "_retranscribe_thread", None)
        if thread is not None and thread.isRunning():
            return
        if self._retranscribe_range_mode:
            self._exit_retranscribe_range_mode()
            return
        if not self.video_path:
            InfoBar.warning(
                self.tr("局部重转录"),
                self.tr("请先导入视频或音频，再在波形上框选时间范围重新转录。"),
                duration=3500,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        self._retranscribe_range_mode = True
        self.waveform.set_range_select_mode(True)
        self.retranscribe_button.setText(self.tr("取消框选"))
        self.status_label.setText(
            self.tr("局部重转录：在波形上拖动框选时间范围，松开后开始识别")
        )
        InfoBar.info(
            self.tr("局部重转录"),
            self.tr(
                "请在下方波形上拖动框选时间范围；松开后会先显示识别预览，"
                "确认后再替换或插入字幕。"
            ),
            duration=4500,
            parent=self,
            position=InfoBarPosition.BOTTOM,
        )

    def _on_retranscribe_range_selected(self, start_ms: int, end_ms: int):
        thread = getattr(self, "_retranscribe_thread", None)
        if thread is not None and thread.isRunning():
            return
        if not self.video_path:
            InfoBar.warning(
                self.tr("局部重转录"),
                self.tr("请先导入视频或音频，再框选时间范围重新转录。"),
                duration=3500,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            self._exit_retranscribe_range_mode()
            return
        self._finish_table_edit()
        start_ms, end_ms = sorted((int(start_ms), int(end_ms)))
        duration = int(self.waveform._duration_ms or 0)
        if duration > 0:
            start_ms = max(0, min(start_ms, duration))
            end_ms = max(start_ms, min(end_ms, duration))
        # 与选区有重叠的字幕整条纳入范围，避免只替换半句丢失前后文
        overlap_rows = [
            i
            for i, seg in enumerate(self.segments)
            if int(seg.start_time) < end_ms and int(seg.end_time) > start_ms
        ]
        if overlap_rows:
            start_ms = min(
                [start_ms]
                + [int(self.segments[i].start_time) for i in overlap_rows]
            )
            end_ms = max(
                [end_ms]
                + [int(self.segments[i].end_time) for i in overlap_rows]
            )
            start_ms = max(0, start_ms)
            if duration > 0:
                end_ms = min(end_ms, duration)
        if end_ms - start_ms < 300:
            InfoBar.warning(
                self.tr("选区太短"),
                self.tr("请至少框选 0.3 秒的时间范围。"),
                duration=3000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        self.waveform.set_retranscribe_range(start_ms, end_ms)
        try:
            from videocaptioner.ui.task_factory import TaskFactory

            task = TaskFactory.create_transcribe_task(
                self.video_path, need_next_task=False
            )
            config = task.transcribe_config
        except Exception as exc:  # noqa: BLE001
            InfoBar.error(
                self.tr("无法开始重新转录"),
                str(exc),
                duration=4500,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        worker = RetranscribeThread(
            self.video_path, start_ms, end_ms, config, self
        )
        worker.progress.connect(self._on_retranscribe_progress)
        worker.done.connect(self._on_retranscribe_done)
        worker.failed.connect(self._on_retranscribe_failed)
        worker.finished.connect(self._on_retranscribe_finished)
        self._retranscribe_thread = worker
        self.waveform.set_range_select_mode(False, clear_range=False)
        self.retranscribe_button.setEnabled(False)
        self.retranscribe_button.setText(self.tr("识别中…"))
        self.status_label.setText(
            self.tr("正在重新转录选区 {0} → {1}…").format(
                _format_ms(start_ms), _format_ms(end_ms)
            )
        )
        worker.start()

    def _on_retranscribe_progress(self, value: int, message: str):
        if self._retranscribe_thread is None:
            return
        if message:
            self.status_label.setText(message)
        try:
            percent = max(0, min(100, int(value)))
            self.retranscribe_button.setText(
                self.tr("识别中 {0}%").format(percent)
            )
        except Exception:
            pass

    def _on_retranscribe_done(self, start_ms: int, end_ms: int, results):
        if self._retranscribe_range_mode:
            self.status_label.setText(self.tr("重新转录完成，正在打开预览…"))
        self._retranscribe_preview_data = (
            int(start_ms),
            int(end_ms),
            list(results or []),
        )
        QTimer.singleShot(0, self._show_retranscribe_preview)

    def _show_retranscribe_preview(self):
        data = getattr(self, "_retranscribe_preview_data", None)
        self._retranscribe_preview_data = None
        if not data:
            return
        start_ms, end_ms, results = data
        new_segments = [
            ASRDataSeg(text, int(start), int(end))
            for text, start, end in results
            if (text or "").strip()
        ]
        if not new_segments:
            InfoBar.warning(
                self.tr("局部重转录"),
                self.tr("选区内未识别到可用字幕。"),
                duration=3500,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        old_segments = [
            seg
            for seg in self.segments
            if int(seg.start_time) < end_ms and int(seg.end_time) > start_ms
        ]
        dialog = RetranscribePreviewDialog(
            start_ms, end_ms, old_segments, new_segments, self.window()
        )
        if dialog.exec_():
            self._apply_retranscribe(start_ms, end_ms, new_segments)
        else:
            self._refresh_status_label_after_mode()

    def _on_retranscribe_failed(self, start_ms: int, end_ms: int, error: str):
        if error == "已取消":
            InfoBar.info(
                self.tr("局部重转录"),
                self.tr("已取消重新转录，字幕保持不变。"),
                duration=3000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
        else:
            InfoBar.error(
                self.tr("局部重转录失败"),
                error or self.tr("重新转录失败"),
                duration=5000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
        self._refresh_status_label_after_mode()

    def _on_retranscribe_finished(self):
        self._retranscribe_thread = None
        btn = getattr(self, "retranscribe_button", None)
        if btn is not None:
            btn.setEnabled(True)
            btn.setText(
                self.tr("取消框选")
                if self._retranscribe_range_mode
                else self.tr("局部重转录")
            )
        if self._retranscribe_range_mode:
            self.waveform.set_range_select_mode(True)

    def _apply_retranscribe(self, start_ms: int, end_ms: int, new_segments):
        old_rows = [
            i
            for i, seg in enumerate(self.segments)
            if int(seg.start_time) < end_ms and int(seg.end_time) > start_ms
        ]
        old_set = set(old_rows)
        remaining = [
            seg for i, seg in enumerate(self.segments) if i not in old_set
        ]
        insert_at = len(remaining)
        for index, seg in enumerate(remaining):
            if int(seg.start_time) >= start_ms:
                insert_at = index
                break
        self._last_history_time = 0
        self._snapshot()
        self.segments = (
            remaining[:insert_at] + list(new_segments) + remaining[insert_at:]
        )
        self.asr_data.segments = self.segments
        self._rebuild_all()
        self._exit_retranscribe_range_mode()
        if self.segments:
            self.select_row(
                min(insert_at, len(self.segments) - 1), seek=False
            )
        self._mark_dirty()
        action = self.tr("替换") if old_rows else self.tr("插入")
        InfoBar.success(
            self.tr("局部重转录完成"),
            self.tr("已{0} {1} 条字幕，Ctrl+Z 可撤回。").format(
                action, len(new_segments)
            ),
            duration=4000,
            parent=self,
            position=InfoBarPosition.BOTTOM,
        )

    def save_subtitle_as(self):
        """另存为：复制一份到新位置，当前仍然编辑原文件。"""
        self._finish_table_edit()
        self._flush_draft()
        start = "subtitle.srt"
        if self.subtitle_path:
            path = Path(self.subtitle_path)
            start = str(path.parent / path.name)
        path, _ = QFileDialog.getSaveFileName(
            self,
            self.tr("字幕另存为"),
            start,
            self.tr("字幕文件 (*.srt *.ass)"),
        )
        if not path:
            return
        if not path.lower().endswith((".srt", ".ass")):
            path += ".srt"
        if not self._confirm_overwrite(path):
            return
        try:
            self.asr_data.segments = self.segments
            self.asr_data.save(path, layout=self.layout)
        except Exception as e:
            InfoBar.error(
                self.tr("另存为失败"),
                str(e),
                duration=4000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        if not self.subtitle_path:
            # 本来没有可编辑的原文件，只能把新文件当作当前文件
            self.subtitle_path = path
            self._update_path_label()
            self._clear_draft()
            self._dirty = False
            self._update_title()
            InfoBar.success(
                self.tr("已保存"),
                path,
                duration=3000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        if Path(path).resolve() == Path(self.subtitle_path).resolve():
            # 选的就是原文件，等同于正常保存
            self._clear_draft()
            self._dirty = False
            self._update_title()
            InfoBar.success(
                self.tr("已保存"),
                path,
                duration=3000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        # 只是另存一份副本：编辑路径、未保存标记都保持原样
        InfoBar.success(
            self.tr("已另存为"),
            self.tr("{0}（当前仍在编辑原文件）").format(path),
            duration=3500,
            parent=self,
            position=InfoBarPosition.BOTTOM,
        )

    def save_subtitle(self):
        self._finish_table_edit()
        self._flush_draft()
        path = self.subtitle_path
        if not path:
            path, _ = QFileDialog.getSaveFileName(
                self,
                self.tr("保存字幕"),
                "subtitle.srt",
                self.tr("字幕文件 (*.srt)"),
            )
            if not path:
                return
        if not self._confirm_overwrite(path):
            return
        try:
            self.asr_data.segments = self.segments
            self.asr_data.save(
                path,
                layout=self.layout,
            )
        except Exception as e:
            InfoBar.error(
                self.tr("保存失败"),
                str(e),
                duration=4000,
                parent=self,
                position=InfoBarPosition.BOTTOM,
            )
            return
        self.subtitle_path = path
        self._update_path_label()
        self._clear_draft()
        self._dirty = False
        self._update_title()
        InfoBar.success(
            self.tr("已保存"),
            self.subtitle_path,
            duration=3000,
            parent=self,
            position=InfoBarPosition.BOTTOM,
        )

    # --------------------------------------------------------------- 撤销
    def _snapshot(self):
        now = time.monotonic()
        if now - self._last_history_time < 0.8 and self._history:
            return
        self._last_history_time = now
        state = self._state_json()
        if not self._history or self._history[-1] != state:
            self._history.append(state)
            if len(self._history) > 50:
                self._history.pop(0)

    def undo(self):
        if not self._history:
            return
        state = json.loads(self._history.pop())
        restored = [
            ASRDataSeg(
                text=text,
                start_time=start,
                end_time=end,
                translated_text=translated,
            )
            for text, translated, start, end in state
        ]
        self.segments = restored
        self.asr_data.segments = restored
        self._rebuild_all()
        if restored:
            self.select_row(min(self.current_row, len(restored) - 1))
        self._mark_dirty()

    # --------------------------------------------------------------- 全屏
    def open_fullscreen(self):
        """全屏弹窗：只显示波形和字幕块。"""
        self._apply_script_edits()
        duration = self.waveform._duration_ms
        if not duration and self.segments:
            duration = max(seg.end_time for seg in self.segments)
        dialog = FullscreenInspectorDialog(
            self.segments,
            duration,
            self._peaks,
            self._bucket_ms,
            self.window(),
            page=self,
        )
        dialog.seekRequested.connect(self.seek_to)
        self.positionChanged.connect(dialog.set_position)
        self._sync_multitrack_widget(dialog.canvas)
        dialog.canvas.set_selected_indices(self._selected_rows)
        dialog.set_position(self.waveform._position_ms)
        self._fullscreen_dialog = dialog
        self._update_loop_status()
        self._overlay_suppressed = True
        if hasattr(self, "subtitle_overlay") and self.subtitle_overlay is not None:
            self.subtitle_overlay.hide()
        dialog.finished.connect(self._resume_overlay)
        parent = self.window()
        if parent is not None:
            geo = parent.geometry()
            dialog.move(
                geo.center().x() - dialog.width() // 2,
                geo.center().y() - dialog.height() // 2,
            )
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _resume_overlay(self, *_):
        self._fullscreen_dialog = None
        self._overlay_suppressed = False
        self._update_overlay(self.waveform._position_ms)

    # --------------------------------------------------------------- 返回
    def _confirm_save_before_back(self) -> int:
        """软件内部遮罩弹窗：返回 1=保存，2=不保存，0=取消。

        不用顶层 QDialog，避免出现系统标题栏，也避免软件最小化/关闭时
        它还独立留在桌面上。这里是主窗口的子控件，会跟着窗口一起
        最小化、一起关闭。
        """
        window = self.window()
        if window is None:
            return 0
        dark = isDarkTheme()
        text_color = "#FFFFFF" if dark else "#1A1A1A"
        dim_color = (
            "rgba(255,255,255,0.72)" if dark else "rgba(0,0,0,0.68)"
        )

        overlay = QWidget(window)
        overlay.setObjectName("SaveConfirmOverlay")
        overlay.setAttribute(Qt.WA_StyledBackground, True)
        overlay.setStyleSheet(
            "QWidget#SaveConfirmOverlay{background:rgba(0,0,0,0.45);}"
        )
        overlay.setGeometry(window.rect())
        overlay.setFocusPolicy(Qt.StrongFocus)
        overlay.raise_()
        overlay.show()

        outer = QVBoxLayout(overlay)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addStretch(1)
        row = QHBoxLayout()
        row.addStretch(1)
        card = QFrame(overlay)
        card.setObjectName("SaveConfirmCard")
        card.setFixedWidth(470)
        card.setStyleSheet(
            "QFrame#SaveConfirmCard{background:%s;border:1px solid %s;"
            "border-radius:12px;}"
            % (
                "#2B2B2B" if dark else "#FFFFFF",
                "#3C3C3C" if dark else "#E4E4E4",
            )
        )
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(26, 22, 26, 20)
        card_layout.setSpacing(14)
        title = TitleLabel(self.tr("还有未保存的修改"), card)
        title.setStyleSheet("color:%s;" % text_color)
        card_layout.addWidget(title)
        label = BodyLabel(
            self.tr("字幕还有未保存的修改，返回前要保存吗？"), card
        )
        label.setWordWrap(True)
        label.setStyleSheet("color:%s;" % dim_color)
        card_layout.addWidget(label)
        button_row = QHBoxLayout()
        button_row.setSpacing(10)
        button_row.addStretch(1)
        cancel = PushButton(self.tr("取消"), card)
        discard = PushButton(self.tr("不保存"), card)
        save = PrimaryPushButton(self.tr("保存并返回"), card)
        button_row.addWidget(cancel)
        button_row.addWidget(discard)
        button_row.addWidget(save)
        card_layout.addLayout(button_row)
        row.addWidget(card)
        row.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(1)

        result = {"code": 0}
        finished = {"done": False}
        loop = QEventLoop()

        def finish(code: int):
            if finished["done"]:
                return
            finished["done"] = True
            result["code"] = int(code)
            loop.quit()

        cancel.clicked.connect(lambda: finish(0))
        discard.clicked.connect(lambda: finish(2))
        save.clicked.connect(lambda: finish(1))
        shortcut = QShortcut(QKeySequence(Qt.Key_Escape), overlay)
        shortcut.activated.connect(lambda: finish(0))
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(loop.quit)
        window.destroyed.connect(lambda *_: loop.quit())

        # 窗口拖动/缩放时遮罩跟着铺满
        def sync_geometry():
            try:
                if overlay.isVisible():
                    overlay.setGeometry(window.rect())
            except RuntimeError:
                pass

        sync_timer = QTimer(overlay)
        sync_timer.setInterval(100)
        sync_timer.timeout.connect(sync_geometry)
        sync_timer.start()

        overlay.setFocus()
        loop.exec_()
        try:
            if app is not None:
                app.aboutToQuit.disconnect(loop.quit)
        except Exception:
            pass
        try:
            overlay.deleteLater()
        except Exception:
            pass
        return result["code"]

    def _ask_save(self) -> int:
        # 只暂停，绝不 stop：stop 会把播放位置归零，弹窗一出现波形就跳回开头。
        # 弹窗现在是软件内部的子控件遮罩，也不需要隐藏视频。
        saved_position = int(getattr(self.waveform, "_position_ms", 0))
        if self.video is not None:
            try:
                self._set_vlc_paused(True)
            except Exception:
                try:
                    self.video.pause()
                except Exception:
                    pass
            self._play_state = False
            self._vlc_position_ms = saved_position
            self._vlc_time = time.monotonic()
            self._position_guard_until = time.monotonic() + 0.35
        if hasattr(self, "subtitle_overlay") and self.subtitle_overlay is not None:
            self.subtitle_overlay.hide()
        try:
            code = self._confirm_save_before_back()
        finally:
            if self.video is not None:
                self.video.show()
                self._vlc_position_ms = saved_position
                self._vlc_time = time.monotonic()
                self._position_guard_until = time.monotonic() + 0.35
                self.waveform.set_position(saved_position)
                self.positionChanged.emit(saved_position)
                self._update_overlay(saved_position)
        return code

    def confirm_leave(self) -> bool:
        """离开检查页前询问保存；返回 False 表示用户取消、不要离开。"""
        self._finish_table_edit()
        self._flush_draft()
        if not self._dirty:
            return True
        code = self._ask_save()
        if code == 0:
            return False
        if code == 1:
            self.save_subtitle()
            return not self._dirty
        self._clear_draft()
        self._dirty = False
        return True

    def maybe_back(self):
        if self.confirm_leave():
            self.backRequested.emit()

    def cleanup(self):
        self._stop_loop()
        self._finish_table_edit()
        self._flush_draft()
        self._save_resume_position()
        thread = getattr(self, "_retranscribe_thread", None)
        if thread is not None and thread.isRunning():
            thread.cancel()
            thread.wait(3000)
        try:
            if (
                self._scrub_audio_process is not None
                and self._scrub_audio_process.state()
                != QProcess.NotRunning
            ):
                self._scrub_audio_process.kill()
                self._scrub_audio_process.waitForFinished(1000)
        except Exception:
            pass
        try:
            self._scrub_audio_timer.stop()
            self._scrub_audio_engine.stop()
        except Exception:
            pass
        self._invalidate_hallucinations()
        if (
            self._hallucination_thread is not None
            and self._hallucination_thread.isRunning()
        ):
            self._hallucination_thread.wait(3000)
        if self._wave_thread is not None and self._wave_thread.isRunning():
            self._wave_thread.wait(2000)
        self._scrub_timer.stop()
        self._overlay_timer.stop()
        self._follow_scroll_timer.stop()
        if self._win_filter_installed:
            try:
                self.window().removeEventFilter(self)
            except Exception:
                pass
            self._win_filter_installed = False
        if self._app_filter_installed:
            try:
                QApplication.instance().removeEventFilter(self)
            except Exception:
                pass
            self._app_filter_installed = False
        if hasattr(self, "subtitle_overlay") and self.subtitle_overlay is not None:
            self.subtitle_overlay.hide()
            self.subtitle_overlay.deleteLater()
            self.subtitle_overlay = None
        if self.video is not None:
            # 先隐藏渲染目标再释放 libmpv，避免可见控件仍在绘制时
            # 渲染上下文被销毁导致进程退出崩溃。
            try:
                self.video.videoWidget._image = None
                self.video.hide()
                self.video.videoWidget.hide()
                QApplication.processEvents()
            except Exception:
                pass
            try:
                self.video.pause()
            except Exception:
                pass
            try:
                self.video.vlc_player.release()
            except Exception:
                pass

    def keyPressEvent(self, event):
        # 焦点在波形/画布等子控件上时，空格和左右键也要能控制播放
        if event.key() == Qt.Key_Escape and self._retranscribe_range_mode:
            self._exit_retranscribe_range_mode()
            event.accept()
            return
        if not self._is_text_editing():
            if event.key() == Qt.Key_Space:
                self.toggle_play()
                event.accept()
                return
            if event.key() == Qt.Key_Left:
                self.step_frame(-1)
                event.accept()
                return
            if event.key() == Qt.Key_Right:
                self.step_frame(1)
                event.accept()
                return
        super().keyPressEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = event.size().height() < 660
        self._review_layout.setSpacing(3 if compact else 10)
        margins = (12, 5, 12, 5) if compact else (24, 16, 24, 16)
        self._review_layout.setContentsMargins(*margins)
        self.waveform.setMinimumHeight(82 if compact else 120)
        self.fixed_playhead_check.setText(self.tr("固定居中") if compact else self.tr("播放头固定居中"))
        self.drag_preview_check.setText(self.tr("拖动预览") if compact else self.tr("拖动实时预览"))
        self.hint_label.setVisible(not compact)
        self.multitrack_hint.setVisible(not compact)
        self.overlong_label.setVisible(not compact)
        self._update_path_label()
        if hasattr(self, "_fit_rows_timer"):
            self._fit_rows_timer.start()

    def _on_resize_fit_rows(self):
        self._apply_compact_columns()
        self._fit_all_rows()

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self._offer_draft)
        # 监听主窗口移动/缩放/最小化，让字幕窗零延迟跟随
        window = self.window()
        if window is not None and not self._win_filter_installed:
            window.installEventFilter(self)
            self._win_filter_installed = True
        app = QApplication.instance()
        if app is not None and not self._app_filter_installed:
            app.installEventFilter(self)
            self._app_filter_installed = True
        self._play_clock.start()
        self._overlay_timer.start()
        QTimer.singleShot(0, self._fit_video_widget)
        QTimer.singleShot(0, self._fit_all_rows)
        # 首次打开才需要初始化出第一帧；从最小化/别的页面回来时
        # 播放器只是暂停，画面和位置都在，直接按原位置刷新即可。
        if self.video is not None and not self._video_primed:
            QTimer.singleShot(200, self._prime_video)
        elif self.video is not None:
            QTimer.singleShot(0, lambda: self.seek_to(self.waveform._position_ms))
        self._apply_playback_preset()

    def _apply_playback_preset(self):
        """检查字幕页的视频先保流畅：按视频帧率逐帧送画面。

        mpv 默认按 60Hz 定期重绘，而字幕页每帧要整块重画波形和字幕块
        面板，50/30 帧的视频在主线程上容易卡顿、出现丢帧。这里让画面
        跟视频原始帧率走，主线程每帧只做一次轻量绘制。
        """
        if self.video is None:
            return
        try:
            backend = self.video.vlc_player.backend
            backend.set_property("video-sync", "audio")
            fps = float(backend.get_double("container-fps", 0.0) or 0.0)
            if fps <= 0:
                fps = 30.0
            fps = max(24.0, min(60.0, fps))
            backend.command("set", "display-fps", f"{fps:.3f}")
        except Exception:
            pass

    def hideEvent(self, event):
        self._stop_loop()
        self._flush_draft()
        if self._app_filter_installed:
            try:
                QApplication.instance().removeEventFilter(self)
            except Exception:
                pass
            self._app_filter_installed = False
        self._cancel_timeline_align()
        self._cancel_semantic_split()
        self._scrub_timer.stop()
        self._play_clock.stop()
        self._follow_scroll_timer.stop()
        # 切走时把拖动试听用的 PCM 音频也停掉，避免隐藏页面继续出声
        self._scrubbing = False
        try:
            self._scrub_audio_timer.stop()
            self._scrub_audio_engine.stop()
        except Exception:
            pass
        try:
            process = self._scrub_audio_process
            if process is not None and process.state() != QProcess.NotRunning:
                process.kill()
                process.waitForFinished(500)
        except Exception:
            pass
        # 最小化/切页只暂停，并且把播放器对齐到界面当前的位置。
        # 绝不能反过来用播放器位置覆盖波形，否则界面会往后退。
        if self.video is not None:
            position = int(getattr(self.waveform, "_position_ms", 0))
            try:
                self._set_vlc_paused(True)
            except Exception:
                try:
                    self.video.pause()
                except Exception:
                    pass
            self._play_state = False
            self._vlc_position_ms = position
            self._vlc_time = time.monotonic()
            self._position_guard_until = time.monotonic() + 0.35
            self.waveform.set_position(position)
            self.positionChanged.emit(position)
        self._save_resume_position()
        if hasattr(self, "subtitle_overlay") and self.subtitle_overlay is not None:
            self.subtitle_overlay.hide()
        super().hideEvent(event)

    # --------------------------------------------------------------- 视图
    def _apply_view_mode(self, index: int):
        if index == 0:  # 三栏校对
            self.script_pane.setVisible(True)
            self.table_pane.setVisible(True)
            self.video_pane.setVisible(True)
            self.splitter.setSizes([420, 560, 480])
        elif index == 1:  # 文稿视图
            self.script_pane.setVisible(True)
            self.table_pane.setVisible(False)
            self.video_pane.setVisible(True)
            self.splitter.setSizes([820, 0, 480])
        elif index == 2:  # 列表视图
            self.script_pane.setVisible(False)
            self.table_pane.setVisible(True)
            self.video_pane.setVisible(True)
            self.splitter.setSizes([0, 900, 480])
        else:  # 双栏对照：字幕列表 + 视频，不显示文稿
            self.script_pane.setVisible(False)
            self.table_pane.setVisible(True)
            self.video_pane.setVisible(True)
            self.splitter.setSizes([0, 780, 520])


class BannedWordsDialog(MessageBoxBase):
    """YouTube / TikTok 违禁词检查结果列表。"""

    _SEVERITY_LABELS = {"high": "高", "medium": "中", "low": "低"}

    def __init__(self, hits, segments, parent=None):
        super().__init__(parent)
        self._hits = hits
        self._segments = segments
        self._parent_page = parent

        title = BodyLabel(
            self.tr("YouTube / TikTok 违禁词检查结果"), self
        )
        rows_count = len({hit.row for hit in hits})
        summary = CaptionLabel(
            self.tr(
                "共发现 {0} 条字幕、{1} 处风险词。点击条目可定位到对应字幕；"
                "词库为常见风险词参考，平台审核以官方为准。"
            ).format(rows_count, len(hits)),
            self,
        )
        summary.setWordWrap(True)
        summary.setStyleSheet("color: rgba(128,128,128,0.9);")

        self.list = _FluentListWidget(self)
        self.list.setMinimumHeight(280)
        self.list.setMaximumHeight(360)
        self.list.setWordWrap(True)
        for hit in hits:
            row = hit.row
            time_text = ""
            if 0 <= row < len(segments):
                time_text = _format_ms(segments[row].start_time)
            severity = self._SEVERITY_LABELS.get(hit.severity, hit.severity)
            snippet = (hit.snippet or "").replace("\n", " ")
            text = (
                f"第 {row + 1} 条 · {time_text} · "
                f"[{severity}] {hit.matched} · {hit.categories_text}\n"
                f"{hit.families_text} · {snippet}"
            )
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, row)
            item.setSizeHint(QSize(0, 54))
            item.setToolTip(self.tr("点击定位到第 {0} 条字幕").format(row + 1))
            self.list.addItem(item)
        self.list.itemClicked.connect(self._on_item_clicked)

        self.viewLayout.addWidget(title)
        self.viewLayout.addWidget(summary)
        self.viewLayout.addWidget(self.list)
        self.widget.setMinimumWidth(720)
        self.yesButton.setText(self.tr("关闭"))
        self.cancelButton.hide()

    def _on_item_clicked(self, item):
        row = item.data(Qt.UserRole)
        if self._parent_page is not None and isinstance(row, int):
            try:
                self._parent_page.select_row(row)
            except Exception:
                pass
        self.done(QDialog.Accepted)


class SemanticSplitDialog(MessageBoxBase):
    """按语义拆分字幕：设置每条字幕的最大词数和音频停顿阈值。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.titleLabel = BodyLabel(self.tr("根据语义拆分字幕"), self)
        self.max_words_card = SpinBoxSettingCard(
            cfg.inspector_semantic_split_max_words,
            FIF.ALIGNMENT,
            self.tr("每条字幕最大词数"),
            self.tr("中文按字、其他语言按词计算（默认 12）"),
            minimum=4,
            maximum=60,
            parent=self,
        )
        self.gap_card = DoubleSpinBoxSettingCard(
            cfg.inspector_semantic_split_gap_sec,
            FIF.CUT,
            self.tr("音频停顿断开阈值（秒）"),
            self.tr("句内声音间隔超过该值且字幕仍连着时断开（默认 0.8 秒）"),
            minimum=0.2,
            maximum=5.0,
            decimals=1,
            step=0.1,
            parent=self,
        )
        hint = CaptionLabel(
            self.tr(
                "超过上限的字幕会用小型语义模型自动找断点拆成多条，"
                "每条至少保留 3 个词（中文按字、标点不计）；"
                "跨过音频长停顿的字幕也会按停顿断开，但不会拆出不足 3 个词"
                "或只有标点的碎片。可用 Ctrl+Z 撤回。"
            ),
            self,
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: rgba(128,128,128,0.9);")
        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self.max_words_card)
        self.viewLayout.addWidget(self.gap_card)
        self.viewLayout.addWidget(hint)
        self.widget.setMinimumWidth(520)
        self.yesButton.setText(self.tr("开始拆分"))
        self.cancelButton.setText(self.tr("取消"))


class SplitSubtitleDialog(QDialog):
    """从列表拆分字幕：在文本里点一下，确定从哪里断开。"""

    def __init__(self, seg: ASRDataSeg, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("拆分字幕"))
        self.setMinimumWidth(520)
        self.setStyleSheet("QDialog{background-color:#202020;}")

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        root.addWidget(BodyLabel(self.tr("在要断开的位置点一下，再点「从这里拆分」"), self))
        self.editor = PlainTextEdit(self)
        self.editor.setPlainText((seg.text or "").strip())
        self.editor.setMinimumHeight(110)
        root.addWidget(self.editor)

        info = CaptionLabel(
            self.tr("时间码会按文字比例估算，并自动吸附到附近能量最低的停顿处。"),
            self,
        )
        info.setStyleSheet("color: rgba(255,255,255,0.45);")
        root.addWidget(info)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = PushButton(self.tr("取消"), self)
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        ok = PrimaryPushButton(self.tr("从这里拆分"), self)
        ok.clicked.connect(self.accept)
        buttons.addWidget(ok)
        root.addLayout(buttons)

        cursor = self.editor.textCursor()
        cursor.setPosition(max(0, len(self.editor.toPlainText()) // 2))
        self.editor.setTextCursor(cursor)
        self.editor.setFocus()

    def cursor_offset(self) -> int:
        return self.editor.textCursor().position()


def _llm_credentials():
    """读取当前大模型服务的地址/密钥/模型，公益模型返回 None。"""
    from videocaptioner.core.entities import LLMServiceEnum

    service = cfg.llm_service.value
    if service == LLMServiceEnum.PUBLIC_FREE:
        return None
    mapping = {
        LLMServiceEnum.OPENAI: (
            cfg.openai_api_base.value,
            cfg.openai_api_key.value,
            cfg.openai_model.value,
        ),
        LLMServiceEnum.SILICON_CLOUD: (
            cfg.silicon_cloud_api_base.value,
            cfg.silicon_cloud_api_key.value,
            cfg.silicon_cloud_model.value,
        ),
        LLMServiceEnum.DEEPSEEK: (
            cfg.deepseek_api_base.value,
            cfg.deepseek_api_key.value,
            cfg.deepseek_model.value,
        ),
        LLMServiceEnum.OLLAMA: (
            cfg.ollama_api_base.value,
            cfg.ollama_api_key.value,
            cfg.ollama_model.value,
        ),
        LLMServiceEnum.LM_STUDIO: (
            cfg.lm_studio_api_base.value,
            cfg.lm_studio_api_key.value,
            cfg.lm_studio_model.value,
        ),
        LLMServiceEnum.GEMINI: (
            cfg.gemini_api_base.value,
            cfg.gemini_api_key.value,
            cfg.gemini_model.value,
        ),
        LLMServiceEnum.CHATGLM: (
            cfg.chatglm_api_base.value,
            cfg.chatglm_api_key.value,
            cfg.chatglm_model.value,
        ),
    }
    base, key, model = mapping.get(service, ("", "", ""))
    if not (base and key and model):
        return None
    return base, key, model


class QuickTranslateThread(QThread):
    done = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, text: str, source_key: str,
                 target_language, parent=None):
        super().__init__(parent)
        self.text = text
        self.source_key = source_key
        self.target_language = target_language

    def run(self):
        try:
            import os

            from videocaptioner.core.translate.factory import TranslatorFactory
            from videocaptioner.core.translate.types import TranslatorType

            if self.source_key == "llm":
                credentials = _llm_credentials()
                if credentials is None:
                    from videocaptioner.core.entities import LLMServiceEnum

                    if cfg.llm_service.value == LLMServiceEnum.PUBLIC_FREE:
                        translator = TranslatorFactory.create_translator(
                            TranslatorType.GOOGLE,
                            thread_num=1,
                            batch_num=1,
                            target_language=self.target_language,
                        )
                    else:
                        raise RuntimeError(
                            "当前没有配置可用的大模型（公益模型不含大模型）"
                        )
                else:
                    base, key, model = credentials
                    os.environ["OPENAI_BASE_URL"] = base
                    os.environ["OPENAI_API_KEY"] = key
                    translator = TranslatorFactory.create_translator(
                        TranslatorType.OPENAI,
                        thread_num=1,
                        batch_num=1,
                        target_language=self.target_language,
                        model=model,
                    )
            elif self.source_key == "google":
                translator = TranslatorFactory.create_translator(
                    TranslatorType.GOOGLE,
                    thread_num=1,
                    batch_num=1,
                    target_language=self.target_language,
                )
            else:
                translator = TranslatorFactory.create_translator(
                    TranslatorType.BING,
                    thread_num=1,
                    batch_num=1,
                    target_language=self.target_language,
                )

            data = ASRData([ASRDataSeg(self.text, 0, 1)])
            result = translator.translate_subtitle(data)
            translated = result.segments[0].translated_text or ""
            self.done.emit(translated)
        except Exception as e:
            self.failed.emit(str(e))


class QuickTranslateDialog(QDialog):
    """字幕旁边的快速翻译小弹窗，可切换翻译源和目标语言。"""

    def __init__(self, seg: ASRDataSeg, parent=None):
        super().__init__(parent)
        from videocaptioner.core.translate.types import TargetLanguage

        self.seg = seg
        self._thread = None
        self.setWindowTitle(self.tr("快速翻译"))
        self.setMinimumWidth(460)
        self.setStyleSheet("QDialog{background-color:#202020;}")

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        root.addWidget(BodyLabel(self.tr("原文"), self))
        self.source_edit = PlainTextEdit(self)
        self.source_edit.setPlainText(seg.text or "")
        self.source_edit.setReadOnly(True)
        self.source_edit.setMaximumHeight(84)
        root.addWidget(self.source_edit)

        row = QHBoxLayout()
        self.translator_combo = ComboBox(self)
        from videocaptioner.core.entities import LLMServiceEnum

        is_public = cfg.llm_service.value == LLMServiceEnum.PUBLIC_FREE
        if is_public:
            # 公益模型没有大模型密钥，只提供免 API 的免费翻译
            items = [(self.tr("谷歌翻译"), "google"), (self.tr("微软翻译"), "bing")]
            default_source = "google"
        else:
            items = [
                (self.tr("微软翻译"), "bing"),
                (self.tr("谷歌翻译"), "google"),
                (self.tr("大模型"), "llm"),
            ]
            default_source = "bing"
        self.translator_combo.addItems([label for label, _ in items])
        self.translator_data = [key for _, key in items]
        saved_source = str(cfg.inspector_translator.value or default_source)
        if saved_source not in self.translator_data:
            saved_source = default_source
        self.translator_combo.setCurrentIndex(
            self.translator_data.index(saved_source)
        )
        row.addWidget(self.translator_combo)

        self.language_combo = ComboBox(self)
        self.language_items = list(TargetLanguage)
        self.language_combo.addItems([x.value for x in self.language_items])
        saved_lang = str(cfg.inspector_target_language.value or "简体中文")
        for index, lang in enumerate(self.language_items):
            if lang.value == saved_lang:
                self.language_combo.setCurrentIndex(index)
                break
        row.addWidget(self.language_combo)
        root.addLayout(row)

        self.translate_button = PrimaryPushButton(self.tr("翻译"), self)
        self.translate_button.clicked.connect(self.start_translate)
        root.addWidget(self.translate_button)

        root.addWidget(BodyLabel(self.tr("译文（可直接修改）"), self))
        self.result_edit = PlainTextEdit(self)
        self.result_edit.setMinimumHeight(100)
        self.result_edit.setPlainText(seg.translated_text or "")
        root.addWidget(self.result_edit)

        self.status_label = CaptionLabel("", self)
        self.status_label.setStyleSheet("color: rgba(255,255,255,0.5);")
        root.addWidget(self.status_label)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = PushButton(self.tr("取消"), self)
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        save = PrimaryPushButton(self.tr("保存译文"), self)
        save.clicked.connect(self.accept)
        buttons.addWidget(save)
        root.addLayout(buttons)

    def _current_source(self) -> str:
        return self.translator_data[self.translator_combo.currentIndex()]

    def _current_language(self):
        return self.language_items[self.language_combo.currentIndex()]

    def start_translate(self):
        self.translate_button.setEnabled(False)
        self.status_label.setText(self.tr("翻译中…"))
        self._thread = QuickTranslateThread(
            self.seg.text or "", self._current_source(),
            self._current_language(), self
        )
        self._thread.done.connect(self._on_done)
        self._thread.failed.connect(self._on_failed)
        self._thread.start()

    def _on_done(self, text: str):
        self.result_edit.setPlainText(text)
        self.status_label.setText(self.tr("翻译完成"))
        self.translate_button.setEnabled(True)

    def _on_failed(self, error: str):
        self.status_label.setText(self.tr("翻译失败：{0}").format(error))
        self.translate_button.setEnabled(True)

    def accept(self):
        cfg.set(cfg.inspector_translator, self._current_source())
        cfg.set(cfg.inspector_target_language, self._current_language().value)
        super().accept()

    def result_text(self) -> str:
        return self.result_edit.toPlainText()
