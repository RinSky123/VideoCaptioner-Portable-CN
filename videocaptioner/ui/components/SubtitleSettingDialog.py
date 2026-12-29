from PyQt5.QtCore import QTimer
from qfluentwidgets import (
    BodyLabel,
    ComboBoxSettingCard,
    MessageBoxBase,
    SwitchSettingCard,
)
from qfluentwidgets import FluentIcon as FIF

from videocaptioner.core.entities import (
    SubtitleSplitEngineEnum,
    SubtitleSplitTypeEnum,
)
from videocaptioner.ui.common.config import cfg
from videocaptioner.ui.components.SpinBoxSettingCard import SpinBoxSettingCard


class SubtitleSettingDialog(MessageBoxBase):
    """字幕设置对话框"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.titleLabel = BodyLabel(self.tr("字幕设置"), self)

        # 创建设置卡片
        self.split_card = SwitchSettingCard(
            FIF.ALIGNMENT,
            self.tr("字幕分割"),
            self.tr("开启后按所选引擎重新分句；关闭时按转录原句翻译"),
            cfg.need_split,
            self,
        )

        # 分割类型：句子分段 / 语义分段
        self.split_type_card = ComboBoxSettingCard(
            cfg.split_type,
            FIF.TILES,
            self.tr("字幕分割类型"),
            self.tr("根据句子或者根据语义对字幕进行断句"),
            [t.value for t in SubtitleSplitTypeEnum],
            self,
        )

        # 断句引擎：大模型 / 本地语义小模型
        self.split_engine_card = ComboBoxSettingCard(
            cfg.split_engine,
            FIF.SETTING,
            self.tr("断句引擎"),
            self.tr(
                "大模型断句需要配置 LLM（公益模型模式自动用本地语义）；"
                "本地语义断句使用随程序附带的小模型，无需联网"
            ),
            [e.value for e in SubtitleSplitEngineEnum],
            self,
        )

        self.max_line_length_card = SpinBoxSettingCard(
            cfg.max_line_length,
            FIF.TILES,  # type: ignore
            self.tr("单行最大长度"),
            self.tr("中日韩按字计算，其他语言按单词计算（默认 25）"),
            minimum=5,
            maximum=80,
            parent=self,
        )

        # 停顿达到阈值就断句（同一个人说话也算）
        self.speaker_gap_card = SpinBoxSettingCard(
            cfg.speaker_gap_ms,
            FIF.PEOPLE,  # type: ignore
            self.tr("停顿断句阈值"),
            self.tr("说话停顿达到此毫秒数就另起一条字幕（默认 500 毫秒，即 0.5 秒）"),
            minimum=200,
            maximum=5000,
            step=100,
            parent=self,
        )

        self.remove_punctuation_card = SwitchSettingCard(
            FIF.EDIT,
            self.tr("去除末尾标点符号"),
            self.tr("是否去除中文字幕中的末尾标点符号"),
            cfg.remove_punctuation,
            self,
        )

        # 添加到布局
        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self.split_card)
        self.viewLayout.addWidget(self.split_type_card)
        self.viewLayout.addWidget(self.split_engine_card)
        self.viewLayout.addWidget(self.max_line_length_card)
        self.viewLayout.addWidget(self.speaker_gap_card)
        self.viewLayout.addWidget(self.remove_punctuation_card)
        # 设置间距
        self.viewLayout.setSpacing(10)

        self._split_dependent_cards = [
            self.split_type_card,
            self.split_engine_card,
            self.max_line_length_card,
            self.speaker_gap_card,
            self.remove_punctuation_card,
        ]
        self.split_card.checkedChanged.connect(self._on_split_toggled)
        self._on_split_toggled(bool(cfg.need_split.value), resize=False)

        # 设置窗口标题和宽度
        self.setWindowTitle(self.tr("字幕设置"))
        self.widget.setMinimumWidth(380)

        # 只显示取消按钮
        self.yesButton.hide()
        self.cancelButton.setText(self.tr("关闭"))

    def _on_split_toggled(self, checked: bool, resize: bool = True):
        """字幕分割关闭时整组隐藏附属设置，避免误以为仍然生效。"""
        for card in self._split_dependent_cards:
            card.setVisible(bool(checked))
        if resize:
            self.viewLayout.invalidate()
            self.adjustSize()
            QTimer.singleShot(0, self.adjustSize)
