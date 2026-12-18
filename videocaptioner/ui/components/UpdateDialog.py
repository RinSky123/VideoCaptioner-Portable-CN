"""增量更新对话框。

两种方式：
1. 从 GitHub Releases 直接获取最新轻量更新包并安装；
2. 手动选择一个本地更新包（.zip）。

更新只会替换有变化的文件，不会动 AppData（设置、缓存、模型）和 work-dir。
"""

import re
import sys
from pathlib import Path

from PyQt5.QtCore import QProcess, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import QFileDialog, QHBoxLayout, QVBoxLayout
from qfluentwidgets import (
    BodyLabel,
    FluentIcon as FIF,
    MessageBoxBase,
    ProgressBar,
    PushButton,
    SubtitleLabel,
    TextEdit,
)

from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.updater import (
    UpdateRelease,
    app_version,
    apply_update,
    download_update_asset,
    fetch_latest_github_release,
    portable_root,
    read_manifest_from_zip,
    release_is_newer,
    verify_update_zip,
)

logger = setup_logger("update_dialog")


def _clean_release_notes(text: str) -> str:
    """把 GitHub Release 的简单 Markdown 清理成适合纯文本展示的内容。"""
    lines = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if line in ("---", "***", "___"):
            continue
        if line.startswith("#"):
            line = line.lstrip("#").strip()
        elif line.startswith(">"):
            line = line.lstrip(">").strip()
        line = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
        line = re.sub(r"`([^`]+)`", r"\1", line)
        lines.append(line)
    cleaned = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", cleaned)


class _CheckReleaseThread(QThread):
    done = pyqtSignal(object, str)

    def run(self):
        try:
            release = fetch_latest_github_release()
            self.done.emit(release, "")
        except Exception as exc:  # noqa: BLE001
            logger.warning("检查 GitHub 更新失败：%s", exc)
            self.done.emit(None, str(exc))


class _InstallThread(QThread):
    progress = pyqtSignal(str, int)
    done = pyqtSignal(bool, str)

    def __init__(
        self,
        root: Path,
        zip_path: str = "",
        release: UpdateRelease = None,
    ):
        super().__init__()
        self.root = root
        self.zip_path = zip_path
        self.release = release
        self._downloaded = False

    def run(self):
        try:
            path = self.zip_path
            if self.release is not None:
                self.progress.emit("正在准备下载更新包…", 0)
                path = str(
                    download_update_asset(
                        self.release,
                        progress=lambda msg, pct: self.progress.emit(msg, pct),
                    )
                )
                self._downloaded = True

            self.progress.emit("正在校验更新包…", -1)
            ok, reason, _manifest = verify_update_zip(
                path, progress=lambda msg: self.progress.emit(msg, -1)
            )
            if not ok:
                self.done.emit(False, reason)
                return

            self.progress.emit("正在应用更新…", -1)
            ok, reason = apply_update(
                path,
                root=self.root,
                progress=lambda msg: self.progress.emit(msg, -1),
            )
            if ok and self._downloaded:
                try:
                    Path(path).unlink()
                except OSError:
                    pass
            self.done.emit(ok, reason)
        except Exception as exc:  # noqa: BLE001
            logger.exception("更新过程异常")
            self.done.emit(False, str(exc))


class UpdateDialog(MessageBoxBase):
    """检查更新：GitHub 远程更新 + 本地增量更新包。"""

    def __init__(self, parent=None, auto_check: bool = True):
        super().__init__(parent)
        self.zip_path = ""
        self.release = None
        self.mode = ""  # remote / local
        self._busy = False
        self._restart_ready = False
        self._check_thread = None
        self._install_thread = None

        self.widget.setMinimumWidth(640)
        self._setup_ui()
        if auto_check:
            QTimer.singleShot(0, self.check_remote)

    def _setup_ui(self):
        layout = QVBoxLayout()
        layout.setSpacing(10)

        title = SubtitleLabel(self.tr("检查更新"), self)
        layout.addWidget(title)

        self.current_label = BodyLabel(
            self.tr(f"当前版本：{app_version()}"), self
        )
        layout.addWidget(self.current_label)

        desc = BodyLabel(
            self.tr(
                "从 GitHub 直接获取最新轻量增量更新包并安装：只替换有变化的文件，"
                "不会动设置、缓存、日志和已下载的语音识别模型。也可选择本地更新包。"
            ),
            self,
        )
        desc.setWordWrap(True)
        layout.addWidget(desc)

        self.remote_label = BodyLabel(
            self.tr("正在检查 GitHub 最新版本…"), self
        )
        self.remote_label.setWordWrap(True)
        layout.addWidget(self.remote_label)

        self.notes_box = TextEdit(self)
        self.notes_box.setReadOnly(True)
        self.notes_box.setFixedHeight(110)
        self.notes_box.setVisible(False)
        layout.addWidget(self.notes_box)

        action_row = QHBoxLayout()
        self.check_btn = PushButton(self.tr("重新检查"), self, FIF.SYNC)
        self.check_btn.clicked.connect(self.check_remote)
        self.pick_btn = PushButton(self.tr("选择本地更新包"), self, FIF.FOLDER)
        self.pick_btn.clicked.connect(self._choose_zip)
        action_row.addWidget(self.check_btn)
        action_row.addWidget(self.pick_btn)
        action_row.addStretch(1)
        layout.addLayout(action_row)

        self.info_label = BodyLabel("", self)
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        self.progress_bar = ProgressBar(self)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self.status_label = BodyLabel("", self)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.viewLayout.addLayout(layout)

        self.yesButton.setText(self.tr("下载并更新"))
        self.yesButton.setEnabled(False)
        self.cancelButton.setText(self.tr("关闭"))
        try:
            self.yesButton.clicked.disconnect()
        except Exception:
            pass
        self.yesButton.clicked.connect(self._on_yes_clicked)

    def validate(self) -> bool:
        # 不让 MessageBoxBase 在点 yes 后自动关闭；更新结束由我们决定
        return False

    # ------------------------------------------------------------ 状态清理
    def _checking(self) -> bool:
        return (
            self._check_thread is not None
            and self._check_thread.isRunning()
        )

    def closeEvent(self, event):
        if self._busy or self._checking():
            event.ignore()
            return
        super().closeEvent(event)

    def reject(self):
        if self._busy or self._checking():
            return
        super().reject()

    # ------------------------------------------------------------ 远程更新
    def check_remote(self):
        if self._busy or self._checking():
            return
        self.mode = ""
        self.release = None
        self.zip_path = ""
        self._restart_ready = False
        self.remote_label.setText(self.tr("正在检查 GitHub 最新版本…"))
        self.notes_box.clear()
        self.notes_box.setVisible(False)
        self.info_label.setText("")
        self.status_label.setText("")
        self.progress_bar.setVisible(False)
        self.yesButton.setText(self.tr("下载并更新"))
        self.yesButton.setEnabled(False)
        self.check_btn.setEnabled(False)
        self.pick_btn.setEnabled(True)
        self.cancelButton.setEnabled(False)

        thread = _CheckReleaseThread(self)
        thread.done.connect(self._on_checked)
        self._check_thread = thread
        thread.start()

    def _on_checked(self, release, error: str):
        self._check_thread = None
        self.check_btn.setEnabled(True)
        self.cancelButton.setEnabled(True)
        if error or release is None:
            self.remote_label.setText(
                self.tr(f"检查 GitHub 更新失败：{error or '未知错误'}")
            )
            self.status_label.setText(
                self.tr("可以点击「重新检查」，或选择本地更新包。")
            )
            return

        self.release = release
        kind = self.tr("测试版") if release.prerelease else self.tr("正式版")
        size_text = (
            f"{release.size / 1024 / 1024:.1f} MB"
            if release.size > 0
            else self.tr("大小未知")
        )
        self.remote_label.setText(
            self.tr(
                f"GitHub 最新版本：{release.version}（{kind}）\n"
                f"更新包：{release.asset_name}（{size_text}）"
            )
        )
        notes = _clean_release_notes(release.notes)
        if notes:
            if len(notes) > 1500:
                notes = notes[:1500].rstrip() + "…"
            self.notes_box.setPlainText(self.tr("更新说明：\n") + notes)
            self.notes_box.setVisible(True)
        else:
            self.notes_box.clear()
            self.notes_box.setVisible(False)

        if release_is_newer(release.version):
            self.mode = "remote"
            self.status_label.setText(
                self.tr("发现新版本，可直接下载轻量更新包并安装。")
            )
            self.yesButton.setText(
                self.tr(f"下载并更新（{size_text}）")
                if release.size > 0
                else self.tr("下载并更新")
            )
            self.yesButton.setEnabled(True)
        else:
            self.status_label.setText(
                self.tr(
                    f"当前版本 {app_version()} 已是最新版本（GitHub 最新为 {release.version}）。"
                )
            )
            self.yesButton.setEnabled(False)

    # ------------------------------------------------------------ 本地更新包
    def _choose_zip(self):
        if self._busy or self._checking():
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("选择更新包"),
            "",
            f"{self.tr('更新包')} (*.zip)",
        )
        if not path:
            return
        try:
            manifest = read_manifest_from_zip(path)
        except Exception as exc:  # noqa: BLE001
            self.info_label.setText(self.tr(f"无法读取更新包：{exc}"))
            return

        self.release = None
        self.mode = "local"
        self.zip_path = path
        self._restart_ready = False
        self.info_label.setText(
            self.tr(
                f"本地更新包版本：{manifest.version}\n"
                f"包含 {len(manifest.files)} 个文件"
                + (f"\n说明：{manifest.notes}" if manifest.notes else "")
            )
        )
        self.status_label.setText("")
        self.yesButton.setText(self.tr("开始更新"))
        self.yesButton.setEnabled(True)

    # ------------------------------------------------------------ 执行更新
    def _on_yes_clicked(self):
        if self._restart_ready:
            self._restart_app()
            return
        if self._busy:
            return
        if self.mode == "remote" and self.release is not None:
            self._start_install(release=self.release)
        elif self.mode == "local" and self.zip_path:
            self._start_install(zip_path=self.zip_path)

    def _start_install(
        self,
        zip_path: str = "",
        release: UpdateRelease = None,
    ):
        if self._busy:
            return
        self._busy = True
        self.check_btn.setEnabled(False)
        self.pick_btn.setEnabled(False)
        self.yesButton.setEnabled(False)
        self.cancelButton.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label.setText(self.tr("正在准备更新…"))

        thread = _InstallThread(
            portable_root(), zip_path=zip_path, release=release
        )
        thread.progress.connect(self._on_install_progress)
        thread.done.connect(self._on_install_done)
        self._install_thread = thread
        thread.start()

    def _on_install_progress(self, message: str, percent: int):
        if message:
            self.status_label.setText(message)
        try:
            if percent is None or percent < 0:
                # 校验/替换阶段没有百分比，显示忙碌滚动样式
                self.progress_bar.setRange(0, 0)
            else:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(
                    max(0, min(100, int(percent)))
                )
        except Exception:
            pass

    def _on_install_done(self, ok: bool, message: str):
        self._busy = False
        self._install_thread = None
        self.progress_bar.setVisible(False)
        if ok:
            self._restart_ready = True
            self.status_label.setText(
                self.tr(f"{message}\n\n更新已写入，重启程序后生效。")
            )
            self.yesButton.setText(self.tr("立即重启"))
            self.yesButton.setEnabled(True)
            self.check_btn.setEnabled(False)
            self.pick_btn.setEnabled(False)
            self.cancelButton.setText(self.tr("稍后重启"))
            self.cancelButton.setEnabled(True)
        else:
            self.status_label.setText(self.tr(f"更新未完成：{message}"))
            self.check_btn.setEnabled(True)
            self.pick_btn.setEnabled(True)
            self.cancelButton.setEnabled(True)
            if self.mode == "remote":
                self.yesButton.setText(self.tr("重试下载并更新"))
            else:
                self.yesButton.setText(self.tr("重试更新"))
            self.yesButton.setEnabled(True)

    def _restart_app(self):
        """启动一个新进程并退出当前进程。"""
        try:
            root = portable_root()
        except Exception:
            root = Path(sys.executable).resolve().parent.parent

        launcher = root / "VideoCaptioner.exe"
        if launcher.is_file():
            started = QProcess.startDetached(str(launcher), [])
        else:
            script = root / "app" / "run_gui.py"
            started = QProcess.startDetached(
                sys.executable, [str(script)]
            )

        if not started:
            self.status_label.setText(
                self.tr("自动重启失败，请手动关闭程序后重新打开。")
            )
            return

        from PyQt5.QtWidgets import QApplication

        QApplication.quit()
