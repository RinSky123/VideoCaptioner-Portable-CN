from enum import Enum
from typing import Tuple

_ZH_MESSAGES = {
    "initializing": "正在初始化",
    "converting_audio": "正在转换音频",
    "uploading": "正在上传音频",
    "upload_part": "正在上传分片",
    "upload_commit": "正在提交上传",
    "upload_complete": "上传完成",
    "creating_task": "正在创建转录任务",
    "task_created": "转录任务已创建",
    "submitting": "正在提交转录",
    "transcribing": "正在转录",
    "processing": "正在处理",
    "querying_result": "正在获取转录结果",
    "parsing_result": "正在解析转录结果",
    "finalizing": "正在收尾",
    "completed": "转录完成",
}


class ASRStatus(Enum):
    """ASR processing status with progress percentage.

    Each status contains a tuple of (message, progress_percentage).
    Progress ranges from 0 to 100.
    """

    # Initialization and file handling
    INITIALIZING = ("initializing", 0)
    CONVERTING_AUDIO = ("converting_audio", 5)

    # Upload phase (0-40%)
    UPLOADING = ("uploading", 10)
    UPLOAD_PART = ("upload_part", 20)
    UPLOAD_COMMIT = ("upload_commit", 30)
    UPLOAD_COMPLETE = ("upload_complete", 40)

    # Task creation phase (40-60%)
    CREATING_TASK = ("creating_task", 40)
    TASK_CREATED = ("task_created", 50)
    SUBMITTING = ("submitting", 50)

    # Processing phase (60-95%)
    TRANSCRIBING = ("transcribing", 60)
    PROCESSING = ("processing", 70)
    QUERYING_RESULT = ("querying_result", 80)
    PARSING_RESULT = ("parsing_result", 90)

    # Completion phase (95-100%)
    FINALIZING = ("finalizing", 95)
    COMPLETED = ("completed", 100)

    @property
    def message(self) -> str:
        """Get the status message (Chinese UI text)."""
        return _ZH_MESSAGES.get(self.value[0], self.value[0])

    @property
    def progress(self) -> int:
        """Get the progress percentage (0-100)."""
        return self.value[1]

    def with_progress(self, progress: int) -> Tuple[int, str]:
        """Create a callback tuple with custom progress.

        Args:
            progress: Progress percentage (0-100)

        Returns:
            Tuple of (progress, message) suitable for callback functions
        """
        return (progress, self.message)

    def callback_tuple(self) -> Tuple[int, str]:
        """Get the callback tuple (progress, message)."""
        return (self.progress, self.message)
