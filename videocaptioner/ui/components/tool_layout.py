"""文件处理页面的公共排版与空列表提示。"""
from PyQt5.QtCore import QRect, Qt
from PyQt5.QtGui import QColor, QPainter
from qfluentwidgets import FluentIcon as FIF, TableWidget, isDarkTheme


def configure_tool_layout(layout, embedded=False):
    margins = (0, 4, 0, 0) if embedded else (30, 16, 30, 16)
    layout.setContentsMargins(*margins)
    layout.setSpacing(8)


def fit_tool_header(layout, size):
    # 矮窗口已有系统标题栏，优先保留操作按钮与文件区。
    short = size.height() < 680
    x, y = (12 if size.width() < 820 else 30), (6 if short else 16)
    layout.setContentsMargins(x, y, x, y)
    layout.setSpacing(3 if short else 8)
    layout.itemAt(0).widget().setVisible(not short)
    layout.itemAt(1).widget().setVisible(not short)
    return short


class ToolFileTable(TableWidget):
    """直接在空视口绘制提示，不增加占位行，也不拦截拖放和右键。"""

    def __init__(self, parent, hint):
        super().__init__(parent)
        self.empty_hint = hint
        self.setBorderVisible(True)
        self.setBorderRadius(8)
        self.verticalHeader().setDefaultSectionSize(36)
        self.setAcceptDrops(False)
        self.viewport().setAcceptDrops(False)

    def set_empty_hint(self, hint):
        self.empty_hint = hint
        self.viewport().update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.rowCount() or not self.empty_hint:
            return
        rect = self.viewport().rect()
        if rect.height() < 22 or rect.width() < 80:
            return
        painter = QPainter(self.viewport())
        painter.setPen(QColor('#b8b8b8' if isDarkTheme() else '#59636f'))
        if rect.height() >= 88:
            painter.save()
            painter.setOpacity(0.55)
            icon_rect = QRect(rect.center().x() - 12, rect.center().y() - 26, 24, 24)
            FIF.FOLDER.render(painter, icon_rect)
            painter.restore()
            rect.translate(0, 17)
        text = painter.fontMetrics().elidedText(self.empty_hint, Qt.ElideRight, rect.width() - 24)
        painter.drawText(rect, Qt.AlignCenter, text)
        painter.end()
