"""「压制」板块：视频压制 + 视频压缩 两个页签。"""

from PyQt5.QtWidgets import QSizePolicy, QStackedWidget, QVBoxLayout, QWidget
from qfluentwidgets import SegmentedWidget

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
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(8)

        self.segmented = SegmentedWidget(self)
        self.segmented.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.stack = QStackedWidget(self)

        self.mux_page = MuxInterface(self)
        self.mux_page.setObjectName("muxPage")
        self.compress_page = CompressInterface(self)
        self.compress_page.setObjectName("compressPage")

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

    def shutdown(self):
        for page in (self.mux_page, self.compress_page):
            try:
                page.shutdown()
            except Exception:
                logger.exception("关闭压制页失败")
