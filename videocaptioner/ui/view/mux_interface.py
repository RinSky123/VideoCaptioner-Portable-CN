"""视频压制：换封装、增删音轨/软字幕、附加字幕、烧录硬字幕。"""

from videocaptioner.ui.view.transcode_interface import TranscodeInterface


class MuxInterface(TranscodeInterface):
    """复用转码页的视频能力，只保留视频相关选项。"""

    def __init__(self, parent=None):
        super().__init__(parent=parent, video_only=True)
        self.setObjectName("muxInterface")
        self.setWindowTitle(self.tr("视频压制"))
