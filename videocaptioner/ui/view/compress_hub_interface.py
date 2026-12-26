"""「压制」板块：视频压制 + 视频压缩 两个页签。"""

from PyQt5.QtWidgets import QSizePolicy, QStackedWidget, QVBoxLayout, QWidget
from videocaptioner.ui.components.tool_layout import configure_tool_layout, fit_tool_header
from qfluentwidgets import BodyLabel, SegmentedWidget, SubtitleLabel

from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.ui.view.compress_interface import CompressInterface
from videocaptioner.ui.view.mux_interface import MuxInterface

logger = setup_logger("compress_hub_interface")


class CompressHubInterface(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("compressInterface")
        self.setWindowTitle(self.tr("视频压制 / 视频压缩"))

        layout = QVBoxLayout(self)
        configure_tool_layout(layout)
        self._tool_layout = layout
        layout.addWidget(SubtitleLabel(self.tr("视频压制与压缩"), self))
        layout.addWidget(BodyLabel(self.tr("压制可调整音轨、字幕和封装格式；压缩可通过重新编码减小视频体积。"), self))

        self.segmented = SegmentedWidget(self)
        self.segmented.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.stack = QStackedWidget(self)

        self.mux_page = MuxInterface(self)
        self.mux_page.setObjectName("muxPage")
        self.compress_page = CompressInterface(self)
        self.compress_page.setObjectName("compressPage")
        for page in (self.mux_page, self.compress_page):
            configure_tool_layout(page.layout(), embedded=True)
            page.title_label.hide()
            page.desc_label.hide()

        for key, text, page in (
            ("mux", self.tr("视频压制"), self.mux_page),
            ("compress", self.tr("视频压缩"), self.compress_page),
        ):
            self.stack.addWidget(page)
            self.segmented.addItem(
                routeKey=key,
                text=text,
                onClick=lambda *args, p=page: self.stack.setCurrentWidget(p),
            )

        self.stack.setCurrentWidget(self.mux_page)
        self.segmented.setCurrentItem("mux")
        self.stack.currentChanged.connect(
            lambda idx: self.segmented.setCurrentItem(
                "mux" if self.stack.widget(idx) is self.mux_page else "compress"
            )
        )

        layout.addWidget(self.segmented)
        layout.addWidget(self.stack, 1)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        short = fit_tool_header(self._tool_layout, event.size())
        self.mux_page._fit_video_tools(short, event.size().width())
        for page in (self.mux_page, self.compress_page):
            page.layout().setSpacing(3 if short else 8)

    def shutdown(self):
        for page in (self.mux_page, self.compress_page):
            try:
                page.shutdown()
            except Exception:
                logger.exception("关闭压制页失败")
