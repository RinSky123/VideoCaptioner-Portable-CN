"""工程降级：Premiere 与 After Effects 两个子页面。"""

from PyQt5.QtWidgets import QStackedWidget, QVBoxLayout, QWidget
from videocaptioner.ui.components.tool_layout import configure_tool_layout, fit_tool_header
from qfluentwidgets import BodyLabel, SegmentedWidget, SubtitleLabel

from videocaptioner.ui.view.ae_downgrade_interface import AEDowngradeInterface
from videocaptioner.ui.view.pr_downgrade_interface import PRDowngradeInterface


class ProjectDowngradeInterface(QWidget):
    """把 PR 降级和 AE 降级合并成一个板块。"""

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("projectDowngradeInterface")
        self.setWindowTitle(self.tr("工程降级"))

        layout = QVBoxLayout(self)
        configure_tool_layout(layout)
        self._tool_layout = layout

        title = SubtitleLabel(self.tr("工程降级"), self)
        desc = BodyLabel(
            self.tr(
                "为 Premiere 或 After Effects 生成低版本工程副本。仅在本机处理，不修改原文件。"
            ),
            self,
        )
        desc.setWordWrap(False)
        layout.addWidget(title)
        layout.addWidget(desc)

        self.segmented = SegmentedWidget(self)
        self.stack = QStackedWidget(self)

        self.pr_page = PRDowngradeInterface(self, embedded=True)
        self.ae_page = AEDowngradeInterface(self, embedded=True)
        self.pr_page.setObjectName("downgrade_pr")
        self.ae_page.setObjectName("downgrade_ae")
        self.stack.addWidget(self.pr_page)
        self.stack.addWidget(self.ae_page)

        self.segmented.addItem(
            routeKey="pr",
            text=self.tr("PR 降级"),
            onClick=lambda *_: self.stack.setCurrentWidget(self.pr_page),
        )
        self.segmented.addItem(
            routeKey="ae",
            text=self.tr("AE 降级"),
            onClick=lambda *_: self.stack.setCurrentWidget(self.ae_page),
        )
        self.segmented.setCurrentItem("pr")
        self.stack.setCurrentWidget(self.pr_page)

        layout.addWidget(self.segmented)
        layout.addWidget(self.stack, 1)

    def shutdown(self):
        self.pr_page.shutdown()
        self.ae_page.shutdown()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        fit_tool_header(self._tool_layout, event.size())
