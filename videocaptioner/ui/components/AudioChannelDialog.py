# -*- coding: utf-8 -*-
"""声道设置：类似 Premiere 的音频声道映射。"""

from typing import Dict, List, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QGridLayout, QHBoxLayout, QWidget

from qfluentwidgets import (
    BodyLabel,
    CheckBox,
    ComboBox,
    InfoBar,
    InfoBarPosition,
    MessageBoxBase,
    PushButton,
    SubtitleLabel,
)

from videocaptioner.ui.common.display_names import (
    audio_channel_name,
    short_audio_channel_name,
)

_FORMATS = [
    ("保持原样", "keep", 0),
    ("单声道", "mono", 1),
    ("立体声", "stereo", 2),
    ("5.1", "5.1", 6),
]
_FORMAT_ROWS = {key: rows for _label, key, rows in _FORMATS}


class AudioChannelDialog(MessageBoxBase):
    """按剪辑声道格式，把媒体源声道映射到输出声道。

    每一行是输出声道，每一列是媒体源声道；勾选表示该输出声道取用这个源声道。
    同一行可以勾多个源声道（会混合），也可以只勾一个（例如单声道只取 L）。
    每条音轨单独设置，不影响其他音轨。
    """

    def __init__(
        self,
        channel_count: int,
        selected=None,
        track_ordinal: int = 0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.channel_count = max(1, int(channel_count or 1))
        self.track_ordinal = track_ordinal
        self._checks: List[List[CheckBox]] = []
        self._grid_container: Optional[QWidget] = None
        plan = self._normalize_plan(selected)

        self.titleLabel = SubtitleLabel(
            self.tr("音频声道（音轨 {0}）").format(track_ordinal + 1), self
        )
        self.viewLayout.addWidget(self.titleLabel)

        desc = BodyLabel(
            self.tr(
                "剪辑声道格式决定输出几条声道；右侧矩阵勾选每个输出声道"
                "要取用哪个媒体源声道。只勾一个就是单声道，勾多个会混合。"
            ),
            self,
        )
        desc.setWordWrap(True)
        self.viewLayout.addWidget(desc)

        format_row = QHBoxLayout()
        format_row.addWidget(BodyLabel(self.tr("剪辑声道格式"), self))
        self.format_combo = ComboBox(self)
        for label, key, _rows in _FORMATS:
            self.format_combo.addItem(label, userData=key)
        index = next(
            (i for i, (_l, key, _r) in enumerate(_FORMATS) if key == plan["format"]),
            0,
        )
        self.format_combo.setCurrentIndex(index)
        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        format_row.addWidget(self.format_combo)
        format_row.addSpacing(18)
        format_row.addWidget(BodyLabel(self.tr("音频剪辑数"), self))
        count_label = BodyLabel("1", self)
        count_label.setMinimumWidth(48)
        format_row.addWidget(count_label)
        format_row.addStretch(1)
        self.viewLayout.addLayout(format_row)

        self._pending_rows = plan["rows"]
        self._rebuild_grid(self._current_format(), plan["rows"])

        pick_row = QHBoxLayout()
        reset_btn = PushButton(self.tr("恢复默认"), self)
        reset_btn.clicked.connect(self._reset_default)
        clear_btn = PushButton(self.tr("全不选"), self)
        clear_btn.clicked.connect(self._clear_all)
        pick_row.addWidget(reset_btn)
        pick_row.addWidget(clear_btn)
        pick_row.addStretch(1)
        self.viewLayout.addLayout(pick_row)

        hint = BodyLabel(
            self.tr(
                "取消某个输出声道的全部勾选，该声道会输出静音。"
                "选择声道后这条音轨会重新编码为 AAC。"
            ),
            self,
        )
        hint.setStyleSheet("color: #888888; font-size: 12px;")
        hint.setWordWrap(True)
        self.viewLayout.addWidget(hint)

        self.setWindowTitle(self.tr("音频声道"))
        self.widget.setMinimumWidth(560)
        self.yesButton.setText(self.tr("确定"))
        self.cancelButton.setText(self.tr("取消"))

    # ------------------------------------------------------------ 数据
    def _normalize_plan(self, selected) -> Dict:
        if isinstance(selected, dict):
            key = selected.get("format") or "keep"
            if key not in _FORMAT_ROWS:
                key = "keep"
            rows = selected.get("rows") or self._default_rows(key)
            return {"format": key, "rows": [list(r) for r in rows]}

        # 兼容旧的「只保留这些声道」列表
        if isinstance(selected, (list, tuple)) and selected:
            picked = sorted(
                {
                    int(i)
                    for i in selected
                    if str(i).lstrip("-").isdigit()
                    and 0 <= int(i) < self.channel_count
                }
            )
            if len(picked) == 1:
                return {"format": "mono", "rows": [[picked[0]]]}
            if len(picked) == 2:
                return {"format": "stereo", "rows": [[picked[0]], [picked[1]]]}
            return {"format": "keep", "rows": [[i] for i in picked]}
        return {"format": "keep", "rows": self._default_rows("keep")}

    def _default_rows(self, key: str) -> List[List[int]]:
        total = self.channel_count
        if key == "mono":
            return [[0]]
        if key == "stereo":
            return [[0], [1 if total > 1 else 0]]
        if key == "5.1":
            picks = [0, 1, 2, 3, 4, 5]
            return [[min(index, total - 1)] for index in picks]
        return [[index] for index in range(total)]

    def _current_format(self) -> str:
        return self.format_combo.currentData() or "keep"

    def _output_labels(self, key: str) -> List[str]:
        rows = _FORMAT_ROWS[key] or self.channel_count
        if key == "keep":
            total = self.channel_count
            return [short_audio_channel_name(i, total) for i in range(total)]
        if key == "mono":
            return ["M"]
        if key == "stereo":
            return ["L", "R"]
        return ["L", "R", "C", "LFE", "Ls", "Rs"]

    # ------------------------------------------------------------ 界面
    def _rebuild_grid(self, key: str, rows: List[List[int]]):
        if self._grid_container is not None:
            self.viewLayout.removeWidget(self._grid_container)
            self._grid_container.deleteLater()

        container = QWidget(self)
        grid = QGridLayout(container)
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        header = BodyLabel(self.tr("剪辑声道＼媒体源声道"), container)
        grid.addWidget(header, 0, 0)
        source_total = self.channel_count
        for col in range(source_total):
            label = BodyLabel(
                short_audio_channel_name(col, source_total), container
            )
            label.setAlignment(Qt.AlignCenter)  # type: ignore
            grid.addWidget(label, 0, col + 1)

        output_labels = self._output_labels(key)
        self._checks = []
        for row, out_label in enumerate(output_labels):
            grid.addWidget(BodyLabel(out_label, container), row + 1, 0)
            row_checks: List[CheckBox] = []
            chosen = set(rows[row]) if row < len(rows) else set()
            for col in range(source_total):
                box = CheckBox("", container)
                box.setChecked(col in chosen)
                box.setToolTip(
                    self.tr("{0} ← {1}").format(
                        out_label, audio_channel_name(col, source_total)
                    )
                )
                grid.addWidget(box, row + 1, col + 1, Qt.AlignCenter)  # type: ignore
                row_checks.append(box)
            self._checks.append(row_checks)

        grid.setColumnStretch(source_total + 1, 1)
        self._grid_container = container
        self.viewLayout.addWidget(container)

    def _on_format_changed(self, _index: int):
        key = self._current_format()
        self._rebuild_grid(key, self._default_rows(key))

    def _reset_default(self):
        key = self._current_format()
        self._rebuild_grid(key, self._default_rows(key))

    def _clear_all(self):
        for row in self._checks:
            for box in row:
                box.setChecked(False)

    # ------------------------------------------------------------ 结果
    def channel_plan(self) -> Dict:
        rows = [
            [col for col, box in enumerate(row) if box.isChecked()]
            for row in self._checks
        ]
        return {"format": self._current_format(), "rows": rows}

    def selected_channels(self) -> List[int]:
        """兼容旧接口：返回所有被引用到的媒体源声道。"""
        picked = set()
        for row in self.channel_plan()["rows"]:
            picked.update(row)
        return sorted(picked)

    def accept(self) -> None:
        if not any(self.selected_channels()):
            InfoBar.warning(
                self.tr("至少选择一个声道"),
                self.tr("所有输出声道都没有映射时，这条音轨会没有声音。"),
                duration=3000,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )
            return
        super().accept()
