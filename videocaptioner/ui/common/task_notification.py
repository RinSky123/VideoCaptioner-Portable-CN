"""任务完成时的 Windows 系统通知。

只有软件窗口不在前台时才发送通知；点击通知或托盘图标会恢复主窗口。
使用 Qt 自带的系统托盘消息，不引入额外依赖。
"""

import ctypes
import os
import sys
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import QObject, Qt
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from videocaptioner.config import ASSETS_PATH
from videocaptioner.core.utils.logger import setup_logger

logger = setup_logger("task_notification")

_NOTIFIER = None


def task_file_name(path: Optional[str], fallback: str = "任务") -> str:
    """从路径取用户看得懂的文件名。"""
    if path:
        name = Path(str(path)).name
        if name:
            return name
    return fallback


def _clean_message(text: str, limit: int = 220) -> str:
    value = " ".join(str(text or "").split())
    if len(value) > limit:
        value = value[: limit - 1].rstrip() + "…"
    return value


class TaskNotifier(QObject):
    def __init__(self):
        super().__init__()
        self._main_window = None
        self._tray: Optional[QSystemTrayIcon] = None
        self._tray_menu: Optional[QMenu] = None

    def bind_main_window(self, window) -> None:
        self._main_window = window

    def _is_foreground(self) -> bool:
        """软件窗口是否在前台可见。"""
        app = QApplication.instance()
        if app is None:
            return False
        window = self._main_window
        if window is not None:
            try:
                if not window.isVisible() or window.isMinimized():
                    return False
            except Exception:
                pass
        if sys.platform == "win32":
            try:
                from ctypes import wintypes

                user32 = ctypes.windll.user32
                hwnd = user32.GetForegroundWindow()
                if not hwnd:
                    return False
                if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                    return False
                pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                return int(pid.value) == os.getpid()
            except Exception:
                pass
        active = app.activeWindow()
        return (
            active is not None
            and active.isVisible()
            and not active.isMinimized()
        )

    def _restore_main_window(self, *_args) -> None:
        window = self._main_window
        if window is None:
            return
        try:
            if window.isMinimized():
                state = window.windowState()
                window.setWindowState(
                    (state & ~Qt.WindowMinimized) | Qt.WindowActive
                )
            window.show()
            window.raise_()
            window.activateWindow()
            if sys.platform == "win32":
                try:
                    ctypes.windll.user32.SetForegroundWindow(int(window.winId()))
                except Exception:
                    pass
        except Exception:
            logger.exception("恢复主窗口失败")

    def _on_tray_activated(self, reason) -> None:
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self._restore_main_window()

    def _ensure_tray(self) -> Optional[QSystemTrayIcon]:
        if self._tray is not None:
            return self._tray
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return None
        icon = QIcon(str(ASSETS_PATH / "logo.png"))
        if icon.isNull() and self._main_window is not None:
            icon = self._main_window.windowIcon()
        if icon.isNull():
            app = QApplication.instance()
            icon = app.windowIcon() if app is not None else QIcon()
        tray = QSystemTrayIcon(icon, QApplication.instance())
        tray.setToolTip("卡卡字幕助手")
        tray.messageClicked.connect(self._restore_main_window)
        tray.activated.connect(self._on_tray_activated)
        menu = QMenu()
        show_action = menu.addAction("显示主窗口")
        show_action.triggered.connect(self._restore_main_window)
        tray.setContextMenu(menu)
        self._tray_menu = menu
        tray.show()
        self._tray = tray
        return tray

    def notify(self, title: str, message: str, success: bool = True) -> bool:
        """发送系统通知；窗口在前台时自动跳过。"""
        try:
            if self._is_foreground():
                return False
            tray = self._ensure_tray()
            if tray is None:
                return False
            body = _clean_message(message)
            if not body:
                body = "任务已完成" if success else "任务失败，请查看软件内提示"
            icon = (
                QSystemTrayIcon.Information
                if success
                else QSystemTrayIcon.Warning
            )
            tray.showMessage(str(title), body, icon, 8000)
            return True
        except Exception:
            logger.exception("发送系统通知失败")
            return False


def _get_notifier() -> TaskNotifier:
    global _NOTIFIER
    if _NOTIFIER is None:
        _NOTIFIER = TaskNotifier()
    return _NOTIFIER


def bind_main_window(window) -> None:
    _get_notifier().bind_main_window(window)


def notify_task(title: str, message: str = "", success: bool = True) -> bool:
    """任务结束通知入口。成功和失败都会调用，由这里判断是否前台。"""
    return _get_notifier().notify(title, message, success=success)
