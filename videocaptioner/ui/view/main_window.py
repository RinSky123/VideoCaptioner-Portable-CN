import atexit
import os
import shutil

import psutil
from PyQt5.QtCore import QSettings, QSize, Qt, QTimer, QUrl
from PyQt5.QtGui import QDesktopServices, QIcon
from PyQt5.QtWidgets import QApplication, QSizePolicy, QVBoxLayout, QWidget
from qfluentwidgets import ScrollArea
from qfluentwidgets import FluentIcon as FIF
from qfluentwidgets import (
    FluentWindow,
    InfoBar,
    InfoBarPosition,
    MessageBox,
    NavigationItemPosition,
    SplashScreen,
    Theme,
    ToolButton,
)
from qfluentwidgets.common.icon import FluentIconBase, getIconColor

from videocaptioner.config import ASSETS_PATH, GITHUB_REPO_URL, SETTINGS_PATH
from videocaptioner.core.constant import INFOBAR_DURATION_FOREVER
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.ui.common.config import cfg
from videocaptioner.ui.common.task_notification import bind_main_window
from videocaptioner.ui.view.batch_process_interface import BatchProcessInterface
from videocaptioner.ui.view.compress_hub_interface import CompressHubInterface
from videocaptioner.ui.view.project_downgrade_interface import (
    ProjectDowngradeInterface,
)
from videocaptioner.ui.view.transcode_interface import (
    SilenceInterface,
    TranscodeInterface,
)
from videocaptioner.ui.view.home_interface import HomeInterface
from videocaptioner.ui.view.llm_logs_interface import LLMLogsInterface
from videocaptioner.ui.view.setting_interface import SettingInterface
from videocaptioner.ui.view.subtitle_extract_interface import (
    SubtitleExtractInterface,
)
from videocaptioner.ui.view.subtitle_style_interface import SubtitleStyleInterface

LOGO_PATH = ASSETS_PATH / "logo.png"
logger = setup_logger("main_window")

# 本优化版自己的仓库（用户反馈走这里）
PORTABLE_REPO_URL = "https://github.com/RinSky123/VideoCaptioner-Portable-CN"
# 上游原项目（原版功能的作者）
UPSTREAM_REPO_URL = "https://github.com/WEIFENG2333/VideoCaptioner"


class TranscodeIcon(FluentIconBase):
    """「转码」导航图标：MKV → MP4，颜色跟随主题。"""

    def path(self, theme=Theme.AUTO):
        color = getIconColor(theme)
        return str(ASSETS_PATH / f"transcode_{color}.png")


class MainWindow(FluentWindow):
    def __init__(self):
        super().__init__()
        self.initWindow()

        # 创建子界面
        self.homeInterface = HomeInterface(self)
        self.settingInterface = SettingInterface(self)
        self.subtitleStyleInterface = SubtitleStyleInterface(self)
        self.batchProcessInterface = BatchProcessInterface(self)
        self.subtitleExtractInterface = SubtitleExtractInterface(self)
        self.transcodeInterface = TranscodeInterface(self)
        self.compressInterface = CompressHubInterface(self)
        self.silenceInterface = SilenceInterface(self)
        self.projectDowngradeInterface = ProjectDowngradeInterface(self)
        self.llmLogsInterface = LLMLogsInterface(self)
        # 精准检查字幕页：按需创建，不进左侧导航
        self.inspectorPage = None

        # 不再启动上游的版本检查/公告。
        # 这是非官方便携版，公告服务器属于原项目；而且它会在
        # 每次升级后的第一次启动弹一个模态窗，容易让人以为主界面卡死。
        # 本版的更新入口在「设置 → 关于 → 增量更新」。
        # self.versionChecker = VersionChecker()
        # ...

        # 初始化导航界面
        self.initNavigation()
        # 只让内容过大的工具页独立滚动，不改变视频渲染窗口的父级。
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setMinimumHeight(560)
        self.stackedWidget.view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        for page in (self.homeInterface, self.compressInterface, self.transcodeInterface,
                     self.projectDowngradeInterface, self.subtitleStyleInterface):
            content = QWidget()
            content.setLayout(page.layout())
            scroll = ScrollArea(page)
            scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
            scroll.setWidgetResizable(True)
            scroll.setWidget(content)
            content.setAutoFillBackground(False)
            scroll.viewport().setAutoFillBackground(False)
            layout = QVBoxLayout(page)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(scroll)
        # 子页面创建完后再套用一次启动时的大小/最大化状态，
        # 此时启动画面还盖着，用户不会看到窗口跳动。
        if getattr(self, "_startup_geometry", None) is not None:
            self.restoreGeometry(self._startup_geometry)
            QApplication.processEvents()
        self.splashScreen.finish()

        # 检查系统依赖
        self._check_ffmpeg()
        bind_main_window(self)

        # 注册退出处理， 清理进程
        atexit.register(self.stop)

    def initNavigation(self):
        """初始化导航栏"""
        # 添加导航项
        self.addSubInterface(self.homeInterface, FIF.HOME, self.tr("主页"))
        self.addSubInterface(self.batchProcessInterface, FIF.VIDEO, self.tr("批量处理"))
        self.addSubInterface(
            self.subtitleExtractInterface, FIF.COPY, self.tr("字幕提取")
        )
        self.addSubInterface(self.subtitleStyleInterface, FIF.FONT, self.tr("字幕样式"))
        self.addSubInterface(self.transcodeInterface, TranscodeIcon(), self.tr("转码"))
        self.addSubInterface(self.compressInterface, FIF.ZIP_FOLDER, self.tr("压制"))
        self.addSubInterface(self.silenceInterface, FIF.CUT, self.tr("去气口"))
        self.addSubInterface(
            self.projectDowngradeInterface, FIF.DOCUMENT, self.tr("工程降级")
        )
        self.addSubInterface(self.llmLogsInterface, FIF.HISTORY, self.tr("请求日志"))

        self.navigationInterface.addSeparator()

        # 在底部添加自定义小部件
        self.navigationInterface.addItem(
            routeKey="avatar",
            text=self.tr("关于与反馈"),
            icon=FIF.GITHUB,
            onClick=self.onGithubDialog,
            position=NavigationItemPosition.BOTTOM,
        )
        self.addSubInterface(
            self.settingInterface,
            FIF.SETTING,
            self.tr("设置"),
            NavigationItemPosition.BOTTOM,
        )

        # 设置默认界面
        self.switchTo(self.homeInterface)

    def switchTo(self, interface):
        current = self.stackedWidget.currentWidget()
        # 从左侧导航直接离开检查页时也要询问保存，不能绕过「返回」按钮
        if (
            self.inspectorPage is not None
            and current is self.inspectorPage
            and interface is not self.inspectorPage
        ):
            try:
                if not self.inspectorPage.confirm_leave():
                    self.stackedWidget.setCurrentWidget(
                        current, popOut=False
                    )
                    return
            except Exception:
                logger.exception("检查页离开确认失败")
        if interface.windowTitle():
            self.setWindowTitle(interface.windowTitle())
        else:
            self.setWindowTitle(self.tr("卡卡字幕助手 -- VideoCaptioner"))
        self.stackedWidget.setCurrentWidget(interface, popOut=False)

    def open_inspector_page(self, subtitle_path: str, video_path: str = None):
        """直接切换到「精准检查字幕」页面（不是弹窗）。"""
        from videocaptioner.ui.components.SubtitleInspectorDialog import (
            SubtitleInspectorPage,
        )

        if self.inspectorPage is not None:
            try:
                self.inspectorPage.cleanup()
                self.stackedWidget.removeWidget(self.inspectorPage)
                self.inspectorPage.deleteLater()
            except Exception:
                logger.exception("清理上一个精准检查页失败")
            self.inspectorPage = None

        page = SubtitleInspectorPage(subtitle_path, video_path, self)
        page.backRequested.connect(self._leave_inspector)
        self.inspectorPage = page
        self.stackedWidget.addWidget(page)
        self.switchTo(page)

    def _leave_inspector(self):
        """从精准检查页返回语音转录页。"""
        self.switchTo(self.homeInterface)
        self.homeInterface.stackedWidget.setCurrentWidget(
            self.homeInterface.transcription_interface
        )
        self.homeInterface.pivot.setCurrentItem("TranscriptionInterface")

    def initWindow(self):
        """初始化窗口"""
        # 记住用户上次调整的窗口大小 / 位置 / 最大化状态。
        # 必须在 show() 之前恢复，否则启动画面结束后窗口会突然跳一下。
        self._window_settings = QSettings(
            str(SETTINGS_PATH.parent / "window.ini"), QSettings.IniFormat
        )
        self.setMinimumWidth(700)
        restored = False
        saved_geometry = self._window_settings.value("window/geometry")
        if saved_geometry is not None:
            restored = self.restoreGeometry(saved_geometry)
        if not restored:
            self.resize(1050, 800)

        self.setWindowIcon(QIcon(str(LOGO_PATH)))
        self.setWindowTitle(self.tr("卡卡字幕助手 -- VideoCaptioner"))

        self.setMicaEffectEnabled(cfg.get(cfg.micaEnabled))

        # 创建启动画面
        self.splashScreen = SplashScreen(self.windowIcon(), self)
        self.splashScreen.setIconSize(QSize(106, 106))
        self.splashScreen.raise_()

        # 第一次启动时居中；之后沿用用户上次的位置
        if not restored:
            desktop = QApplication.desktop().availableGeometry()
            w, h = desktop.width(), desktop.height()
            self.move(w // 2 - self.width() // 2, h // 2 - self.height() // 2)

        self.show()
        QApplication.processEvents()
        # 界面全部创建完可能改变最小尺寸；记住恢复后的最终 geometry，
        # 在关闭启动画面之前再套用一次，避免 logo 消失后窗口突然变大。
        self._startup_geometry = self.saveGeometry()

    def _save_window_geometry(self):
        try:
            self._window_settings.setValue("window/geometry", self.saveGeometry())
            self._window_settings.sync()
        except Exception:
            logger.exception("保存窗口大小失败")

    def onGithubDialog(self):
        """打开 GitHub 信息。

        这里有两个地址，别搞混：
        - 本优化版（便携增强版）→ 用户反馈问题、提需求走这里
        - 原项目 → 上游作者的仓库，原版功能的功劳归他
        """
        content = self.tr(
            "【本优化版】\n"
            "VideoCaptioner 便携增强版，在原项目 v1.4.2 基础上加入了\n"
            "下载修复、停顿断句、字幕提取、增量更新等改进。\n"
            "遇到本版的问题或想提建议，欢迎在这里反馈：\n"
            f"{PORTABLE_REPO_URL}\n\n"
            "【原项目】\n"
            "VideoCaptioner 由 WEIFENG2333 独立开发完成，原版功能请访问：\n"
            f"{UPSTREAM_REPO_URL}\n\n"
            "如果这个软件对你有帮助，也请给原项目点个 Star。"
        )

        w = MessageBox(self.tr("关于与反馈"), content, self)
        w.yesButton.setText(self.tr("打开本版仓库"))
        w.cancelButton.setText(self.tr("打开原项目"))

        # MessageBox 默认没有右上角关闭按钮，点 X 只能通过两个链接之一。
        # 这里补一个纯关闭按钮：不打开任何链接，直接退出弹窗。
        closed_by_x = {"value": False}
        close_btn = ToolButton(FIF.CLOSE, w.widget)
        close_btn.setFixedSize(32, 32)
        close_btn.setToolTip(self.tr("关闭"))
        close_btn.raise_()
        close_btn.show()

        def _place_close():
            # 弹窗 show 之后尺寸才是最终值，这里再贴到右上角
            close_btn.move(w.widget.width() - 40, 8)
            close_btn.raise_()

        QTimer.singleShot(0, _place_close)

        def _close_by_x():
            closed_by_x["value"] = True
            w.reject()

        close_btn.clicked.connect(_close_by_x)

        if w.exec():
            QDesktopServices.openUrl(QUrl(PORTABLE_REPO_URL))
        elif not closed_by_x["value"]:
            QDesktopServices.openUrl(QUrl(UPSTREAM_REPO_URL))

    def onNewVersion(self, version, update_required, update_info, download_url):
        """新版本提示"""
        if update_required:
            title = "发现新版本, 需要更新"
            content = f"发现新版本 {version}\n\n" f"更新内容：\n{update_info}"
        else:
            title = "发现新版本"
            content = f"发现新版本 {version}\n\n{update_info}"

        w = MessageBox(title, content, self)
        w.yesButton.setText("立即更新")
        w.cancelButton.setText("稍后再说")

        if w.exec() or update_required:
            QDesktopServices.openUrl(QUrl(download_url))

        if update_required:
            self.homeInterface.setEnabled(False)
            self.batchProcessInterface.setEnabled(False)
            InfoBar.error(
                title="需要更新",
                content=self.tr("当前版本部分功能已被禁用。请尽快更新。"),
                isClosable=False,
                position=InfoBarPosition.BOTTOM,
                duration=-1,
                parent=self,
            )

    def onAnnouncement(self, content):
        """显示公告。

        这个槽由后台线程的信号触发，可能在窗口还没完全就绪时进来。
        直接 exec() 一个没有父窗口归属的模态框，一旦抢不到激活状态，
        用户看到的就是「界面点不动」——所以这里推迟到事件循环空闲再弹，
        并保证弹窗拿到焦点、可用 Esc 关闭。
        """
        from PyQt5.QtCore import QTimer

        # 延后一拍：让主窗口先完成布局与激活，弹窗才有正确的父窗口状态
        QTimer.singleShot(0, lambda: self._show_announcement(content))

    def _show_announcement(self, content):
        try:
            if not self.isVisible():
                return

            w = MessageBox("公告", content, self)
            w.yesButton.setText(self.tr("我知道了"))
            w.cancelButton.hide()

            # 保证用户一定能关掉：Esc 生效、弹窗置顶并激活
            w.setWindowModality(Qt.ApplicationModal)
            w.raise_()
            w.activateWindow()
            w.exec_()
        except Exception:
            # 公告只是锦上添花，出错绝不该影响主界面
            logger.exception("显示公告失败")

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if hasattr(self, "splashScreen"):
            self.splashScreen.resize(self.size())

    def closeEvent(self, event):
        self._save_window_geometry()
        # 通知批量任务线程退出，避免线程还在跑时进程被销毁
        try:
            self.batchProcessInterface.batch_thread.shutdown()
        except Exception:
            logger.exception("关闭批量任务线程失败")
        try:
            self.transcodeInterface.shutdown()
        except Exception:
            logger.exception("关闭转码线程失败")
        try:
            self.silenceInterface.shutdown()
        except Exception:
            logger.exception("关闭去气口页面失败")
        try:
            self.compressInterface.shutdown()
        except Exception:
            logger.exception("关闭压制线程失败")
        try:
            self.projectDowngradeInterface.shutdown()
        except Exception:
            logger.exception("关闭工程降级线程失败")
        try:
            if self.inspectorPage is not None:
                self.inspectorPage.cleanup()
        except Exception:
            logger.exception("关闭精准检查页失败")
        super().closeEvent(event)

        # 强制退出应用程序
        QApplication.quit()

        # 确保所有线程和进程都被终止 要是一些错误退出就不会处理了。
        # import os
        # os._exit(0)

    def stop(self):
        # 找到 FFmpeg 进程并关闭
        process = psutil.Process(os.getpid())
        for child in process.children(recursive=True):
            child.kill()

    def _check_ffmpeg(self):
        """检查 FFmpeg 是否已安装"""
        if shutil.which("ffmpeg") is None:
            InfoBar.warning(
                self.tr("FFmpeg 未安装"),
                self.tr("软件处理音视频文件时需要 FFmpeg，请先安装"),
                duration=INFOBAR_DURATION_FOREVER,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )
