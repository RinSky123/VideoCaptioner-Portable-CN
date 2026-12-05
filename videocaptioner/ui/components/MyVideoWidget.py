# coding:utf-8
import ctypes
import time
import sys
from enum import Enum
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import (
    QObject,
    QPoint,
    QRect,
    QRectF,
    Qt,
    QTimer,
    QUrl,
    pyqtSignal,
)
from PyQt5.QtGui import (
    QColor,
    QFont,
    QIcon,
    QImage,
    QOpenGLContext,
    QPainter,
    QPixmap,
    QSurfaceFormat,
    QTransform,
)
from qfluentwidgets import RoundMenu, Action, PushButton, isDarkTheme
from PyQt5.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QOpenGLWidget,
    QVBoxLayout,
    QWidget,
)

# from qfluentwidgets.multimedia.media_player import MediaPlayer, MediaPlayerBase
from qfluentwidgets.common.icon import FluentIcon
from qfluentwidgets.common.style_sheet import FluentStyleSheet
from qfluentwidgets.components.widgets.label import CaptionLabel
from qfluentwidgets.multimedia.media_play_bar import (
    MediaPlayBarBase,
    MediaPlayBarButton,
)

from videocaptioner.config import RESOURCE_PATH
from videocaptioner.ui.common.signal_bus import signalBus
from videocaptioner.ui.components.mpv_backend import (
    GL_GET_PROC_ADDRESS,
    MpvPlayer,
)


class MediaStatus(Enum):
    NoMedia = 0
    LoadingMedia = 1
    LoadedMedia = 2
    BufferingMedia = 3
    BufferedMedia = 4
    EndOfMedia = 5
    InvalidMedia = 6
    UnknownMediaStatus = 7


class PlaybackState(Enum):
    StoppedState = 0
    PlayingState = 1
    PausedState = 2


class MediaPlayerBase(QObject):
    """Media player base class"""

    mediaStatusChanged = pyqtSignal(MediaStatus)
    playbackRateChanged = pyqtSignal(float)
    positionChanged = pyqtSignal(int)
    durationChanged = pyqtSignal(int)
    sourceChanged = pyqtSignal(QUrl)
    volumeChanged = pyqtSignal(int)
    mutedChanged = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent=parent)

    def isPlaying(self):
        """Whether the media is playing"""
        raise NotImplementedError

    def mediaStatus(self) -> MediaStatus:
        """Return the status of the current media stream"""
        raise NotImplementedError

    def playbackState(self) -> PlaybackState:
        """Return the playback status of the current media stream"""
        raise NotImplementedError

    def duration(self):
        """Returns the duration of the current media in ms"""
        raise NotImplementedError

    def position(self):
        """Returns the current position inside the media being played back in ms"""
        raise NotImplementedError

    def volume(self):
        """Return the volume of player"""
        raise NotImplementedError

    def source(self) -> QUrl:
        """Return the active media source being used"""
        raise NotImplementedError

    def pause(self):
        """Pause playing the current source"""
        raise NotImplementedError

    def play(self):
        """Start or resume playing the current source"""
        raise NotImplementedError

    def stop(self):
        """Stop playing, and reset the play position to the beginning"""
        raise NotImplementedError

    def playbackRate(self) -> float:
        """Return the playback rate of the current media"""
        raise NotImplementedError

    def setPosition(self, position: int):
        """Sets the position of media in ms"""
        raise NotImplementedError

    def setSource(self, media: QUrl):
        """Sets the current source"""
        raise NotImplementedError

    def setPlaybackRate(self, rate: float):
        """Sets the playback rate of player"""
        raise NotImplementedError

    def setVolume(self, volume: int):
        """Sets the volume of player"""
        raise NotImplementedError

    def setMuted(self, isMuted: bool):
        raise NotImplementedError

    def videoOutput(self) -> QObject:
        """Return the video output to be used by the media player"""
        raise NotImplementedError

    def setVideoOutput(self, output: QObject) -> None:
        """Sets the video output to be used by the media player"""
        raise NotImplementedError


class _CompatMedia:
    """兼容旧代码里对 VLC media 对象的两三个调用。"""

    def add_option(self, *_args, **_kwargs):
        return None


class _CompatPlayer:
    """让检查页里残留的 ``vlc_player._player.xxx`` 调用继续可用。

    这些调用现在全部转发到 libmpv；名字保留是为了少改上层代码。
    """

    def __init__(self, owner: "MediaPlayer"):
        self._owner = owner

    # --- 位置 / 时长 -------------------------------------------------
    def set_time(self, position: int):
        self._owner._backend.seek(int(position))
        self._owner.positionChanged.emit(max(0, int(position)))

    def get_time(self):
        return self._owner._backend.time_ms()

    def get_length(self):
        return self._owner.duration()

    def position(self):
        return self._owner._backend.time_ms()

    # --- 播放状态 -----------------------------------------------------
    def set_pause(self, value):
        self._owner._backend.set_paused(bool(value))

    def is_playing(self):
        return self._owner._backend.is_playing()

    def play(self):
        self._owner._backend.play()

    def stop(self):
        self._owner._backend.command("stop")

    def set_rate(self, rate):
        self._owner._backend.set_rate(rate)

    # --- 声音 ---------------------------------------------------------
    def audio_get_mute(self):
        return 1 if self._owner._backend.get_mute() else 0

    def audio_set_mute(self, muted):
        self._owner._backend.set_mute(bool(muted))

    def audio_get_volume(self):
        return self._owner._backend.get_volume()

    def audio_set_volume(self, volume):
        self._owner._backend.set_volume(volume)

    # --- 字幕（检查页用独立自绘字幕，始终关闭内嵌字幕） ----------------
    def video_get_spu(self):
        return -1

    def video_set_spu(self, _track):
        return 0

    def video_get_spu_count(self):
        return 0

    def video_get_spu_description(self):
        return []

    def add_slave(self, *_args, **_kwargs):
        return -1

    # --- 无用但旧代码可能调到的接口 -----------------------------------
    def set_media(self, _media):
        return None

    def set_hwnd(self, _hwnd):
        return None

    def event_manager(self):
        return _CompatEventManager()


class _CompatEventManager:
    def event_attach(self, *_args, **_kwargs):
        return None

    def event_detach(self, *_args, **_kwargs):
        return None


class MediaPlayer(MediaPlayerBase):
    """libmpv 播放器：音频为主时钟，软件渲染输出 QImage。"""

    frameReady = pyqtSignal(QImage)
    videoFpsChanged = pyqtSignal(float)

    def __init__(self, parent=None, render_mode: str = "sw"):
        super().__init__(parent)
        self.moveToThread(QApplication.instance().thread())
        self.render_mode = "gl" if render_mode == "gl" else "sw"
        self._source = None
        self._media = _CompatMedia()
        self._playback_rate = 1.0
        self._muted = False
        self._volume = 100
        self._reverse = False
        self.disable_subtitles = False
        self._last_position = 0
        self._last_duration = 0
        self._last_volume = 100
        self._last_fps = 0.0
        self._output = None
        self._render_w = 640
        self._render_h = 360
        self._segment_end_ms = 0
        self._poll_paused = False

        self._backend = MpvPlayer(
            self._render_w, self._render_h, render_mode=self.render_mode
        )
        self._player = _CompatPlayer(self)
        self._backend.set_volume(self._volume)

        # 渲染时钟：mpv 有新帧就画，不再重新采样。
        # OpenGL 模式由 QOpenGLWidget 自己拉帧，不需要软件渲染定时器。
        self._render_timer = QTimer(self)
        self._render_timer.setInterval(8)
        self._render_timer.timeout.connect(self._render_tick)
        if self.render_mode == "sw":
            self._render_timer.start()

        # 状态轮询：100ms 一次，上层用补间平滑
        self._update_timer = QTimer(self)
        self._update_timer.setInterval(100)
        self._update_timer.timeout.connect(self._on_timer_update)
        self._update_timer.start()

    @property
    def backend(self):
        return self._backend

    # -------------------------------------------------------------- 渲染
    def _render_tick(self):
        if self.render_mode != "sw":
            return
        image = self._backend.render_image()
        if image is not None and not image.isNull():
            self.frameReady.emit(image)

    def set_render_size(self, width: int, height: int):
        self._render_w = max(2, int(width))
        self._render_h = max(2, int(height))
        if self.render_mode != "sw":
            return
        try:
            self._backend.set_render_size(self._render_w, self._render_h)
        except Exception:
            pass

    def setVideoOutput(self, output: QObject) -> None:
        self._output = output
        if output is not None and hasattr(output, "_set_frame"):
            try:
                self.frameReady.connect(output._set_frame)
            except Exception:
                pass

    def videoOutput(self) -> Optional[QObject]:
        return self._output

    # -------------------------------------------------------------- 状态
    def set_poll_paused(self, paused: bool):
        """拖动时暂停属性轮询，避免和 seek 抢 libmpv 的锁。"""
        self._poll_paused = bool(paused)

    def _on_timer_update(self):
        if self._poll_paused:
            return
        backend = self._backend
        position = backend.time_ms()
        if position != self._last_position:
            self._last_position = position
            self.positionChanged.emit(position)
        if self._last_duration <= 0:
            duration = backend.duration_ms()
            if duration > 0:
                self._last_duration = duration
                self.durationChanged.emit(duration)
        volume = backend.get_volume()
        if volume != self._last_volume:
            self._last_volume = volume
            self.volumeChanged.emit(volume)
        fps = backend.get_double("estimated-vf-fps", 0.0)
        if fps <= 0:
            fps = backend.get_double("container-fps", 0.0)
        if fps > 0 and abs(fps - self._last_fps) > 0.01:
            self._last_fps = fps
            self.videoFpsChanged.emit(fps)
        if self._segment_end_ms and position >= self._segment_end_ms:
            self._segment_end_ms = 0
            self.pause()
            self.mediaStatusChanged.emit(MediaStatus.EndOfMedia)

    def isPlaying(self):
        return self._backend.is_playing()

    def mediaStatus(self) -> MediaStatus:
        duration = self._backend.duration_ms()
        if not duration:
            return MediaStatus.NoMedia
        if self._backend.get_flag("eof-reached", False):
            return MediaStatus.EndOfMedia
        if self._backend.is_playing():
            return MediaStatus.BufferedMedia
        return MediaStatus.BufferedMedia

    def playbackState(self) -> PlaybackState:
        if self._backend.is_playing():
            return PlaybackState.PlayingState
        if self._backend.is_paused():
            return PlaybackState.PausedState
        return PlaybackState.StoppedState

    def duration(self):
        # 拖动时不要每次读 libmpv 的 duration（会阻塞几十毫秒），
        # 用状态轮询时缓存的值即可。
        if self._last_duration > 0:
            return self._last_duration
        return self._backend.duration_ms()

    def position(self):
        return self._backend.time_ms()

    def volume(self):
        return self._backend.get_volume()

    def source(self) -> QUrl:
        return self._source

    def playbackRate(self) -> float:
        return self._playback_rate

    def isReverse(self) -> bool:
        return self._reverse

    # -------------------------------------------------------------- 控制
    def pause(self):
        self._backend.set_paused(True)

    def play(self):
        self._backend.play()

    def stop(self):
        self._segment_end_ms = 0
        self._backend.command("stop")

    def setPosition(self, position: int):
        self._backend.seek(position)
        self.positionChanged.emit(max(0, int(position)))

    def setSource(self, media: QUrl):
        path = media.toLocalFile() or media.toString()
        self._source = media
        self._last_position = 0
        self._last_duration = 0
        self._last_fps = 0.0
        self._segment_end_ms = 0
        self._reverse = False
        try:
            self._backend.set_reverse(False)
            self._backend.set_rate(self._playback_rate)
            self._backend.load(path, 0)
        except Exception:
            pass
        self.sourceChanged.emit(media)
        self.mediaStatusChanged.emit(self.mediaStatus())

    def setPlaybackRate(self, rate: float):
        self._playback_rate = max(0.05, float(rate))
        self._backend.set_rate(self._playback_rate)
        self.playbackRateChanged.emit(self._playback_rate)

    def setVolume(self, volume: int):
        self._volume = max(0, min(130, int(volume)))
        self._backend.set_volume(self._volume)
        self.volumeChanged.emit(self._volume)

    def setMuted(self, isMuted: bool):
        self._muted = bool(isMuted)
        self._backend.set_mute(self._muted)
        self.mutedChanged.emit(self._muted)

    def setReverse(self, reverse: bool):
        self._reverse = bool(reverse)
        self._backend.set_reverse(self._reverse)

    def hasMedia(self):
        return bool(self._source)

    def playSegment(self, start_time: int, end_time: int):
        if not self.hasMedia():
            return
        self.setPosition(start_time)
        self._segment_end_ms = max(start_time, end_time)
        self.play()

    def add_subtitle(self, subtitle_file: str) -> bool:
        # 检查页使用独立自绘字幕，mpv 不加载任何字幕
        return False

    def get_subtitle(self):
        return None

    def get_subtitle_tracks(self) -> list:
        return []

    def set_subtitle_track(self, track_id: int):
        return None

    def release(self):
        try:
            self._render_timer.stop()
            self._update_timer.stop()
        except Exception:
            pass
        try:
            self._backend.set_paused(True)
        except Exception:
            pass
        time.sleep(0.1)
        # OpenGL 渲染上下文必须在 GL 上下文 current 时释放，
        # 交给 OpenGLVideoWidget 在 aboutToBeDestroyed 里处理。
        if self.render_mode == "sw":
            self._backend.close()

    def closeEvent(self, event):
        self.release()
        super().closeEvent(event)


class StandardMediaPlayBar(MediaPlayBarBase):
    """Standard media play bar"""

    reverseToggled = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.vBoxLayout = QVBoxLayout(self)
        self.timeLayout = QHBoxLayout()
        self.buttonLayout = QHBoxLayout()
        self.leftButtonContainer = QWidget()
        self.centerButtonContainer = QWidget()
        self.rightButtonContainer = QWidget()
        self.leftButtonLayout = QHBoxLayout(self.leftButtonContainer)
        self.centerButtonLayout = QHBoxLayout(self.centerButtonContainer)
        self.rightButtonLayout = QHBoxLayout(self.rightButtonContainer)

        self.skipBackButton = MediaPlayBarButton(FluentIcon.SKIP_BACK, self)
        self.skipForwardButton = MediaPlayBarButton(FluentIcon.SKIP_FORWARD, self)
        # 左右都跳 10 秒；右按钮用镜像后的 10 秒箭头，
        # 再把镜像反了的数字重新写成正的 “10”。
        try:
            fg = QColor("#FFFFFF") if isDarkTheme() else QColor("#000000")

            def make_skip_icon(mirror: bool) -> QIcon:
                pixmap = FluentIcon.SKIP_BACK.icon().pixmap(64, 64)
                if mirror:
                    pixmap = pixmap.transformed(QTransform().scale(-1, 1))
                painter = QPainter(pixmap)
                painter.setRenderHint(QPainter.Antialiasing)
                # 旧图标自带 “10/30”，先整块擦掉数字区，左右按钮
                # 都用同一套字体和位置重新写 “10”，大小保持一致。
                painter.setCompositionMode(QPainter.CompositionMode_Clear)
                painter.fillRect(QRect(0, 24, 64, 40), Qt.transparent)
                painter.setCompositionMode(
                    QPainter.CompositionMode_SourceOver
                )
                font = QFont("Segoe UI", 18)
                font.setBold(True)
                painter.setFont(font)
                painter.setPen(fg)
                painter.drawText(
                    QRect(0, 27, 64, 36),
                    Qt.AlignHCenter | Qt.AlignTop,
                    "10",
                )
                painter.end()
                return QIcon(pixmap)

            self.skipBackButton.setIcon(make_skip_icon(False))
            self.skipForwardButton.setIcon(make_skip_icon(True))
        except Exception:
            pass
        self.skipBackButton.setToolTip("后退 10 秒")
        self.skipForwardButton.setToolTip("前进 10 秒")

        self.currentTimeLabel = CaptionLabel("0:00:00", self)
        self.remainTimeLabel = CaptionLabel("0:00:00", self)

        # 倒放 / 倍速：紧挨着音量按钮，配色跟随软件主题
        self.reverseButton = PushButton("倒放", self)
        self.reverseButton.setCheckable(True)
        self.reverseButton.setFixedSize(48, 28)
        self.reverseButton.setToolTip("倒放播放，再点一次恢复正放")
        self.speedButton = PushButton("1.0×", self)
        self.speedButton.setFixedSize(52, 28)
        self.speedButton.setToolTip("播放速度")
        # 源视频帧率标识（由 mpv 识别），例如 25 fps / 30 fps / 60 fps
        self.fpsLabel = CaptionLabel("— fps", self)
        self.fpsLabel.setFixedSize(54, 28)
        self.fpsLabel.setAlignment(Qt.AlignCenter)
        self.fpsLabel.setToolTip("视频原始帧率")
        self.fpsLabel.setStyleSheet(
            "background:transparent;color:%s;font-size:12px;"
            "font-weight:600;"
            % ("rgba(255,255,255,0.62)" if isDarkTheme() else "rgba(0,0,0,0.58)")
        )
        for button in (self.reverseButton, self.speedButton):
            button.setFont(QFont("Microsoft YaHei UI", 9))
            button.setStyleSheet(
                "PushButton{background:rgba(255,255,255,0.08);"
                "border:none;border-radius:6px;padding:0px;color:%s;}"
                "PushButton:hover{background:rgba(255,255,255,0.16);}"
                "PushButton:checked{background:#28F08B;color:#102010;}"
                % ("#FFFFFF" if isDarkTheme() else "#202020")
            )

        self.__initWidgets()

    def __initWidgets(self):
        self.setFixedHeight(102)
        self.vBoxLayout.setSpacing(6)
        self.vBoxLayout.setContentsMargins(5, 9, 5, 9)
        self.vBoxLayout.addWidget(self.progressSlider, 1, Qt.AlignTop)  # type: ignore

        self.vBoxLayout.addLayout(self.timeLayout)
        self.timeLayout.setContentsMargins(10, 0, 10, 0)
        self.timeLayout.addWidget(self.currentTimeLabel, 0, Qt.AlignLeft)  # type: ignore
        self.timeLayout.addWidget(self.remainTimeLabel, 0, Qt.AlignRight)  # type: ignore

        self.vBoxLayout.addStretch(1)
        self.vBoxLayout.addLayout(self.buttonLayout, 1)
        self.buttonLayout.setContentsMargins(0, 0, 0, 0)
        self.leftButtonLayout.setContentsMargins(4, 0, 0, 0)
        self.centerButtonLayout.setContentsMargins(0, 0, 0, 0)
        self.rightButtonLayout.setContentsMargins(0, 0, 4, 0)

        self.leftButtonLayout.addWidget(self.volumeButton, 0, Qt.AlignLeft)  # type: ignore
        self.centerButtonLayout.addWidget(self.skipBackButton)
        self.centerButtonLayout.addWidget(self.playButton)
        self.centerButtonLayout.addWidget(self.skipForwardButton)
        self.rightButtonLayout.addWidget(self.fpsLabel, 0, Qt.AlignRight)
        self.rightButtonLayout.addWidget(self.reverseButton, 0, Qt.AlignRight)
        self.rightButtonLayout.addWidget(self.speedButton, 0, Qt.AlignRight)

        self.buttonLayout.addWidget(self.leftButtonContainer, 0, Qt.AlignLeft)  # type: ignore
        self.buttonLayout.addWidget(self.centerButtonContainer, 0, Qt.AlignHCenter)  # type: ignore
        self.buttonLayout.addWidget(self.rightButtonContainer, 0, Qt.AlignRight)  # type: ignore

        self.skipBackButton.clicked.connect(lambda: self.skipBack(10000))
        self.skipForwardButton.clicked.connect(lambda: self.skipForward(10000))
        self.reverseButton.toggled.connect(self._onReverseToggled)
        self.speedButton.clicked.connect(self._showSpeedMenu)

    def skipBack(self, ms: int):
        """Back up for specified milliseconds"""
        self.player.setPosition(max(0, self.player.position() - ms))

    def skipForward(self, ms: int):
        """Fast forward specified milliseconds"""
        position = self.player.position() + ms
        duration = self.player.duration()
        if duration > 0:
            position = min(duration, position)
        self.player.setPosition(max(0, position))

    def set_fps(self, fps: float):
        try:
            fps = float(fps)
        except Exception:
            fps = 0.0
        if fps <= 0:
            self.fpsLabel.setText("— fps")
            return
        nearest = round(fps)
        if abs(fps - nearest) < 0.02:
            text = "%d fps" % int(nearest)
        elif abs(fps - 23.976) < 0.05:
            text = "23.98 fps"
        elif abs(fps - 29.97) < 0.03:
            text = "29.97 fps"
        elif abs(fps - 59.94) < 0.05:
            text = "59.94 fps"
        else:
            text = ("%.2f" % fps).rstrip("0").rstrip(".") + " fps"
        self.fpsLabel.setText(text)
        self.fpsLabel.setToolTip("视频原始帧率：%s" % text)

    def reset_fps(self):
        self.fpsLabel.setText("— fps")

    def _onReverseToggled(self, enabled: bool):
        self.reverseButton.setText("正放" if enabled else "倒放")
        self.reverseToggled.emit(enabled)

    def _showSpeedMenu(self):
        menu = RoundMenu(parent=self)
        current = self.player.playbackRate() if self.player else 1.0
        for rate in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0):
            label = "%g×" % rate
            if abs(rate - current) < 1e-6:
                label = "✓ " + label
            action = Action(label, self)
            action.triggered.connect(
                lambda _checked=False, value=rate: self._setPlaybackRate(value)
            )
            menu.addAction(action)
        menu.exec(self.speedButton.mapToGlobal(QPoint(-40, -350)))

    def _setPlaybackRate(self, rate: float):
        if self.player is not None:
            self.player.setPlaybackRate(rate)
        self.speedButton.setText("%g×" % rate)

    def _onPositionChanged(self, position: int):
        super()._onPositionChanged(position)
        self.currentTimeLabel.setText(self._formatTime(position))
        self.remainTimeLabel.setText(
            self._formatTime(self.player.duration() - position)
        )

    def _formatTime(self, time: int):
        time = int(time / 1000)
        s = time % 60
        m = (time // 60) % 60
        h = time // 3600
        return f"{h}:{m:02}:{s:02}"

    def closeEvent(self, event):
        self.release()
        super().closeEvent(event)


class CallbackVideoWidget(QWidget):
    """mpv 软件渲染出来的画面直接画到普通 Qt 控件里。

    字幕作为它的子控件，和画面共用同一个控件，不存在悬浮窗。
    """

    frameReady = pyqtSignal(QImage)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._w = 640
        self._h = 360
        self._image = None
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet("background:transparent;")
        self.frameReady.connect(self._set_frame)

    def configure(self, width: int, height: int):
        self._w = max(2, int(width))
        self._h = max(2, int(height))

    def attach(self, _player):
        # 保留旧调用点，mpv 走 frameReady 信号
        return

    def _set_frame(self, image: QImage):
        self._image = image
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        # 首帧之前也跟随主题，绝不出现刺眼的纯白或纯黑底
        painter.fillRect(
            self.rect(),
            QColor("#1E1E1E") if isDarkTheme() else QColor("#F3F3F3"),
        )
        if self._image is not None and not self._image.isNull():
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            iw, ih = self._image.width(), self._image.height()
            if iw > 0 and ih > 0:
                # 按比例铺满控件并裁掉溢出部分，绝不出现黑边/白边。
                scale = max(self.width() / iw, self.height() / ih)
                w = iw * scale
                h = ih * scale
                x = (self.width() - w) / 2
                y = (self.height() - h) / 2
                painter.drawImage(
                    QRectF(x, y, w, h), self._image
                )


_SCREEN_INTERVAL_CACHE = 0
_SCREEN_RATE_CACHE = 0.0


def _screen_refresh_rate() -> float:
    global _SCREEN_RATE_CACHE
    if _SCREEN_RATE_CACHE:
        return _SCREEN_RATE_CACHE
    try:
        from PyQt5.QtWidgets import QApplication

        screen = QApplication.primaryScreen()
        rate = screen.refreshRate() if screen is not None else 0.0
        _SCREEN_RATE_CACHE = float(rate) if rate and rate > 0 else 60.0
    except Exception:
        _SCREEN_RATE_CACHE = 60.0
    return _SCREEN_RATE_CACHE


def _screen_frame_interval() -> int:
    global _SCREEN_INTERVAL_CACHE
    if _SCREEN_INTERVAL_CACHE:
        return _SCREEN_INTERVAL_CACHE
    _SCREEN_INTERVAL_CACHE = max(1, int(round(1000.0 / _screen_refresh_rate())))
    return _SCREEN_INTERVAL_CACHE


class OpenGLVideoWidget(QOpenGLWidget):
    """libmpv OpenGL 渲染目标：解码/缩放/显示都走 GPU。

    字幕仍然作为它的子控件叠在画面上；如果显卡/驱动不支持，
    可以在设置里切回软件渲染（重启或重新进入检查页生效）。
    """

    frameReady = pyqtSignal(QImage)  # 兼容旧调用点，OpenGL 模式不用
    glReady = pyqtSignal()
    glFailed = pyqtSignal()
    glRecovered = pyqtSignal()

    GL_COLOR_BUFFER_BIT = 0x00004000

    def __init__(self, parent=None):
        super().__init__(parent)
        self._backend = None
        self._gl = None
        self._gl_ready = False
        self._gl_failed = False
        self._gl_proc = None
        self._force_render = True
        self._status_checked = False
        self._gl_ready_at = 0.0
        self._frame_presented = False
        self._w = 640
        self._h = 360
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet("background:transparent;")
        self.setUpdateBehavior(QOpenGLWidget.NoPartialUpdate)
        fmt = QSurfaceFormat()
        fmt.setRenderableType(QSurfaceFormat.OpenGL)
        fmt.setVersion(2, 1)
        fmt.setProfile(QSurfaceFormat.NoProfile)
        fmt.setDepthBufferSize(0)
        fmt.setStencilBufferSize(0)
        fmt.setSwapBehavior(QSurfaceFormat.DoubleBuffer)
        fmt.setSamples(0)
        self.setFormat(fmt)
        # 轮询 mpv 的新帧标记，有帧才触发 paintGL
        self._frame_timer = QTimer(self)
        self._frame_timer.setTimerType(Qt.PreciseTimer)
        # 有帧才重画；精确计时器保证 50/60 帧的视频不会因为定时器漂移
        # 出现一帧多画一帧少画，看起来一卡一卡。
        self._frame_timer.setInterval(_screen_frame_interval())
        self._frame_timer.timeout.connect(self._poll_frame)
        self._frame_timer.start()

    # 与 CallbackVideoWidget 保持同名接口
    def configure(self, width: int, height: int):
        self._w = max(2, int(width))
        self._h = max(2, int(height))

    def attach(self, _player):
        return

    def _set_frame(self, _image):
        return

    def set_mpv_backend(self, backend):
        self._backend = backend
        if self.isValid() and self.context() is not None:
            try:
                self.makeCurrent()
                self._init_gl()
            finally:
                self.doneCurrent()
        self.update()

    def initializeGL(self):
        context = self.context()
        if context is not None:
            try:
                context.aboutToBeDestroyed.connect(
                    self._cleanup_backend_gl
                )
            except Exception:
                pass
        self._init_gl()

    def _cleanup_backend_gl(self):
        # 此时 GL 上下文仍然 current，可以安全释放 mpv 的 GL 渲染上下文
        if self._backend is None:
            return
        try:
            self._backend.close()
        except Exception:
            pass
        self._gl_ready = False

    def _get_proc_address(self, _ctx, name):
        context = QOpenGLContext.currentContext()
        if context is None:
            return 0
        proc = context.getProcAddress(bytes(name))
        try:
            return int(proc)
        except Exception:
            return 0

    def _init_gl(self):
        if self._gl_ready or self._gl_failed or self._backend is None:
            return
        if self._gl_proc is None:
            self._gl_proc = GL_GET_PROC_ADDRESS(self._get_proc_address)
        if self._backend.init_gl_render(self._gl_proc):
            self._gl_ready = True
            self._gl_ready_at = time.monotonic()
            self._force_render = True
            # 切到 GL 渲染上下文后，让 mpv 在当前播放位置重新出一帧，
            # 否则创建上下文之前解出来的那帧可能不会送到新 FBO。
            try:
                pos = self._backend.get_double("time-pos", 0.0)
                self._backend.command(
                    "seek", str(max(0.0, pos)), "absolute+exact"
                )
            except Exception:
                pass
            self.glReady.emit()
            self.update()
        else:
            self._gl_failed = True
            self.glFailed.emit()

    def _poll_frame(self):
        if self._backend is None:
            return
        if (
            self._gl_ready
            and not self._status_checked
            and not self._gl_failed
            and self._gl_ready_at
        ):
            try:
                playing = not self._backend.get_flag("pause", True)
            except Exception:
                playing = False
            if playing and time.monotonic() - self._gl_ready_at > 3.0:
                self._gl_failed = True
                self.glFailed.emit()
        if self.backend_has_frame():
            if self._gl_failed and self._gl_ready:
                self._gl_failed = False
                self.glRecovered.emit()
            if not self._status_checked:
                self._status_checked = True
                try:
                    hwdec = self._backend.get_property("hwdec-current")
                    self.setToolTip(f"GPU 渲染 · 硬解: {hwdec}")
                except Exception:
                    self.setToolTip("GPU 渲染")
            self.update()

    def backend_has_frame(self) -> bool:
        return bool(self._backend is not None and self._backend.has_frame())

    def _clear_gl(self):
        # PyQt5 没有 QOpenGLFunctions 包装，直接调 opengl32 的导出函数
        try:
            gl = ctypes.windll.opengl32
            gl.glClearColor.argtypes = [
                ctypes.c_float, ctypes.c_float,
                ctypes.c_float, ctypes.c_float,
            ]
            gl.glClear.argtypes = [ctypes.c_uint]
            if isDarkTheme():
                gl.glClearColor(0.118, 0.118, 0.118, 1.0)
            else:
                gl.glClearColor(0.953, 0.953, 0.953, 1.0)
            gl.glClear(self.GL_COLOR_BUFFER_BIT)
        except Exception:
            pass

    def paintGL(self):
        if not self._gl_ready or self._backend is None:
            self._clear_gl()
            return
        # 有帧才画，且只在暂停/缩放等需要补画时 force；正常播放直接贴
        # 最新帧，避免每次 paint 都让 mpv 重算一遍造成掉帧和卡顿。
        if self._backend.has_frame() or self._force_render:
            dpr = self.devicePixelRatioF() or 1.0
            width = max(1, int(self.width() * dpr))
            height = max(1, int(self.height() * dpr))
            ok = self._backend.render_gl(
                self.defaultFramebufferObject(),
                width,
                height,
                flip_y=True,
                force=self._force_render,
            )
            self._force_render = False
            if ok:
                self._frame_presented = True
                return
        if not self._frame_presented:
            self._clear_gl()

    def resizeGL(self, width: int, height: int):
        self._force_render = True
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        self._frame_timer.start()
        self._force_render = True

    def hideEvent(self, event):
        self._frame_timer.stop()
        super().hideEvent(event)


class MyVideoWidget(QWidget):
    """Video widget"""

    @staticmethod
    def _opengl_available() -> bool:
        """探针：能创建桌面 OpenGL 上下文才走 GPU 渲染。

        远程桌面/虚拟机/驱动异常时直接回退软件渲染，避免黑屏。
        """
        try:
            from PyQt5.QtGui import QOffscreenSurface, QOpenGLContext

            fmt = QSurfaceFormat()
            fmt.setRenderableType(QSurfaceFormat.OpenGL)
            fmt.setVersion(2, 1)
            fmt.setProfile(QSurfaceFormat.NoProfile)
            surface = QOffscreenSurface()
            surface.setFormat(fmt)
            surface.create()
            if not surface.isValid():
                return False
            context = QOpenGLContext()
            context.setFormat(fmt)
            if not context.create():
                return False
            ok = context.makeCurrent(surface)
            if ok:
                context.doneCurrent()
            surface.destroy()
            return bool(ok)
        except Exception:
            return False

    def __init__(self, parent=None, embedded=False):
        super().__init__(parent)
        self.embedded = embedded
        self._embedded_size = (640, 360)

        # 设置初始窗口大小
        self.resize(800, 600)
        self.setWindowTitle("VideoCaptioner")
        self.setWindowIcon(QIcon(str(RESOURCE_PATH / "assets" / "logo.png")))

        # 视频显示区：固定为播放条上方，超出部分由这个容器裁掉，
        # 这样 1:1 / 竖屏 / 16:9 都能铺满，不出现白边黑边。
        self.videoArea = QWidget(self)
        self.videoArea.setAttribute(Qt.WA_StyledBackground, True)
        self.videoArea.setStyleSheet("background: transparent;")

        # 视频渲染模式：GPU（libmpv OpenGL）或软件渲染。
        # 读设置时失败就默认 GPU，保证新机器直接用上硬件加速。
        try:
            from videocaptioner.ui.common.config import cfg

            self._render_mode = (
                "gl" if str(cfg.video_render_mode.value) == "gpu" else "sw"
            )
        except Exception:
            self._render_mode = "gl"
        if self._render_mode == "gl" and not self._opengl_available():
            self._render_mode = "sw"
        if self._render_mode == "gl":
            self.videoWidget = OpenGLVideoWidget(self.videoArea)
        else:
            self.videoWidget = CallbackVideoWidget(self.videoArea)
        self._fill_mode = False
        self._content_aspect = None

        # 添加提示标签
        self.tipLabel = CaptionLabel("请拖入视频文件", self.videoWidget)
        self.tipLabel.setStyleSheet(
            """
            color: rgba(255, 255, 255, 0.5);
            font-size: 20px;
            font-weight: bold;
            letter-spacing: 2px;
        """
        )

        # 创建布局使标签居中
        tipLayout = QVBoxLayout(self.videoWidget)
        tipLayout.addWidget(self.tipLabel, 0, Qt.AlignCenter)  # type: ignore

        # 创建播放控制栏
        self.playBar = StandardMediaPlayBar(self)
        self.playBar.setAttribute(Qt.WA_TranslucentBackground)  # type: ignore

        # 设置字幕文件
        self.subtitle_file = None

        # 创建垂直布局
        self.vBoxLayout = QVBoxLayout(self)
        self.vBoxLayout.setContentsMargins(0, 0, 0, 0)
        self.vBoxLayout.setSpacing(0)
        self.vBoxLayout.addWidget(self.videoArea, 1)
        self.vBoxLayout.addWidget(self.playBar, 0)

        # 创建播放器并传入优化参数
        self.vlc_player = MediaPlayer(self, render_mode=self._render_mode)

        # 设置新的播放器
        self.playBar.setMediaPlayer(self.vlc_player)  # type: ignore
        self.playBar.setVolume(80)
        self.vlc_player.videoFpsChanged.connect(self.playBar.set_fps)
        if self._render_mode == "gl":
            # GPU 路径由 QOpenGLWidget 直接拉 mpv 的 GL 帧
            self.vlc_player.setVideoOutput(None)
            self.videoWidget.glReady.connect(self._on_gl_ready)
            self.videoWidget.glFailed.connect(self._on_gl_failed)
            self.videoWidget.glRecovered.connect(self._on_gl_recovered)
            self.videoWidget.set_mpv_backend(self.vlc_player.backend)
        else:
            self.vlc_player.setVideoOutput(self.videoWidget)
        FluentStyleSheet.MEDIA_PLAYER.apply(self)

        # 设置焦点和事件过滤
        self.setFocusPolicy(Qt.StrongFocus)  # type: ignore
        self.videoWidget.setFocusPolicy(Qt.StrongFocus)  # type: ignore

        # 安装事件过滤器
        self.videoWidget.installEventFilter(self)
        self.videoArea.installEventFilter(self)
        self.playBar.installEventFilter(self)

        FluentStyleSheet.MEDIA_PLAYER.apply(self)
        self.setAcceptDrops(True)

        # 连接 SignalBus 信号
        self._connectSignals()

    def _connectSignals(self):
        """连接 SignalBus 的信号"""
        # 视频控制信号
        signalBus.video_play.connect(self.play)
        signalBus.video_pause.connect(self.pause)
        signalBus.video_stop.connect(self.stop)
        signalBus.video_source_changed.connect(self.setVideo)
        signalBus.video_segment_play.connect(self.playSegment)
        signalBus.video_subtitle_added.connect(self.addSubtitle)

    def addSubtitle(self, subtitle_file: str):
        """添加字幕文件的内部方法"""
        self.subtitle_file = subtitle_file
        self.vlc_player.add_subtitle(subtitle_file)

    def _on_gl_ready(self):
        """GL 上下文就绪后重新加载一次媒体。

        mpv 的 libmpv VO 在没有渲染上下文时加载文件会直接禁用视频输出，
        之后再创建 GL 上下文也不会补出画面；重新 loadfile 才能让 VO
        真正绑定到 GL FBO 上。
        """
        url = getattr(self.vlc_player, "_source", None)
        if url is None:
            return
        try:
            pos = int(self.vlc_player.position() or 0)
            playing = bool(self.vlc_player.isPlaying())
        except Exception:
            pos, playing = 0, False
        try:
            self.vlc_player.setSource(url)
            QTimer.singleShot(
                180,
                lambda: self._restore_after_gl_reload(pos, playing),
            )
        except Exception:
            pass

    def _restore_after_gl_reload(self, pos: int, playing: bool):
        try:
            self.vlc_player.setPosition(max(0, int(pos)))
            if playing:
                self.vlc_player.play()
        except Exception:
            pass

    def _on_gl_recovered(self):
        self.tipLabel.hide()

    def _on_gl_failed(self):
        self.tipLabel.setText(
            "GPU 渲染初始化失败\n"
            "请在 设置 → 个性化 → 视频渲染 中切换为软件渲染"
        )
        self.tipLabel.show()

    def set_video_size(self, width: int, height: int):
        """嵌入模式下设置回调缓冲尺寸（按比例缩小，控制 CPU 开销）。"""
        width, height = max(2, int(width)), max(2, int(height))
        if width > 960:
            height = max(2, int(height * 960 / width))
            width = 960
        if height > 960:
            width = max(2, int(width * 960 / height))
            height = 960
        self._embedded_size = (width, height)

    def setVideo(self, url: QUrl):
        """设置视频源

        Args:
            url: 视频文件的 QUrl
        """
        self.setWindowTitle(url.fileName())
        try:
            self.playBar.reverseButton.setChecked(False)
            self.playBar.reset_fps()
        except Exception:
            pass
        if self._render_mode == "sw":
            if self.embedded:
                self.videoWidget.configure(*self._embedded_size)
                self.vlc_player.set_render_size(*self._embedded_size)
            else:
                self.vlc_player.set_render_size(960, 540)
            self.vlc_player.setVideoOutput(self.videoWidget)
        # GPU 模式不需要固定渲染尺寸，mpv 直接渲染到控件 FBO
        self.vlc_player.setSource(url)
        if self.subtitle_file:
            self.vlc_player.add_subtitle(self.subtitle_file)
        # 隐藏提示标签（GPU 初始化失败时要保留错误提示）
        if getattr(self.videoWidget, "_gl_failed", False):
            self._on_gl_failed()
        else:
            self.tipLabel.hide()

    def play(self):
        """播放视频"""
        self.playBar.play()

    def pause(self):
        """暂停视频"""
        self.playBar.pause()

    def stop(self):
        """停止视频"""
        self.playBar.stop()

    def playSegment(self, start_time: int, end_time: int):
        """播放指定时间段的视频

        Args:
            start_time: 开始时间(毫秒)
            end_time: 结束时间(毫秒)
        """
        # 只有当前真正显示着的播放器才响应「点击字幕播放片段」。
        # 检查字幕页切走后播放器还活着，若不加这个判断，
        # 在翻译页点字幕列表会让隐藏的检查页突然出声。
        if not self.isVisible():
            return
        window = self.window()
        if window is not None and window.isMinimized():
            return
        self.vlc_player.playSegment(start_time, end_time)

    def hideEvent(self, e):
        # 切到别的页面时只暂停，不能 stop：stop 会把播放位置归零，
        # 回到检查页就跳回开头，波形也跟着回 0。
        self.pause()
        e.accept()

    def wheelEvent(self, e):
        return

    def togglePlayState(self):
        """toggle play state"""
        if self.vlc_player.isPlaying():
            self.pause()
        else:
            self.play()

    @property
    def player(self):
        return self.playBar.player

    def keyPressEvent(self, event):
        """处理键盘事件"""
        if event.key() == Qt.Key_Space:  # type: ignore
            self.playBar.togglePlayState()
        elif event.key() == Qt.Key_Left:  # type: ignore
            self.playBar.skipBack(3000)
        elif event.key() == Qt.Key_Right:  # type: ignore
            self.playBar.skipForward(3000)
        else:
            super().keyPressEvent(event)

    def dragEnterEvent(self, event):
        """处理拖入事件"""
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            # 检查是否为视频文件或字幕文件
            if any(
                url.toLocalFile()
                .lower()
                .endswith(
                    (".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".srt", ".ass")
                )
                for url in urls
            ):
                event.acceptProposedAction()

    def dropEvent(self, event):
        """处理放下事件"""
        urls = event.mimeData().urls()
        for url in urls:
            file_path = url.toLocalFile().lower()
            if file_path.endswith((".srt", ".ass")):
                # 处理字幕文件
                self.vlc_player.add_subtitle(url.toLocalFile())
            elif file_path.endswith((".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv")):
                # 处理视频文件
                self.setVideo(url)
                self.play()
                break  # 只处理第一个视频文件

    def eventFilter(self, obj, event):
        """事件过滤器，用于捕获所有子部件的按键事件"""
        if obj is self.videoArea and event.type() == event.Resize:
            self._layout_video()
            return False
        if event.type() == event.KeyPress:
            if event.key() in (Qt.Key_Left, Qt.Key_Right):  # type: ignore
                self.keyPressEvent(event)
                return True
        return super().eventFilter(obj, event)

    def set_fill_mode(self, enabled: bool, aspect=None):
        """铺满模式：按视频比例放大并裁掉溢出，不显示白边/黑边。"""
        self._fill_mode = bool(enabled)
        self._content_aspect = aspect if aspect and aspect > 0 else None
        self._layout_video()

    def _layout_video(self):
        area = self.videoArea
        if area.width() <= 0 or area.height() <= 0:
            return
        aw, ah = area.width(), area.height()
        if not self._fill_mode or not self._content_aspect:
            self.videoWidget.setGeometry(0, 0, aw, ah)
            return
        aspect = self._content_aspect
        # contain：完整显示画面，不裁切。16:9 顶满左右，竖屏顶满上下，
        # 空出来的部分露出界面背景（不是黑边/白边）。
        if aw / max(1, ah) > aspect:
            h = ah
            w = max(1, int(round(h * aspect)))
        else:
            w = aw
            h = max(1, int(round(w / aspect)))
        x = (aw - w) // 2
        y = (ah - h) // 2
        self.videoWidget.setGeometry(x, y, w, h)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_video()

    def showEvent(self, event):
        """窗口显示时设置焦点"""
        super().showEvent(event)
        self.setFocus()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MyVideoWidget()
    # 设置视频源 - 请替换为您的测试视频路径
    # video_path = r"path/to/your/test/video.mp4"
    # window.setVideo(QUrl.fromLocalFile(video_path))

    # 确保窗口显示在屏幕中央
    window.show()
    window.activateWindow()
    window.raise_()

    # 开始播放视频
    # window.play()
    sys.exit(app.exec_())
