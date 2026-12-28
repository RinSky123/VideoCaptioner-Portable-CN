import datetime
import tempfile
from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal

from videocaptioner.core.asr import transcribe
from videocaptioner.core.entities import TranscribeOutputFormatEnum, TranscribeTask
from videocaptioner.core.utils.cancellation import CancelToken, CancelledError
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.sentence_refine import normalize_sentences
from videocaptioner.core.utils.silence_refine import (
    refine_timestamps_with_silence,
    snap_timestamps_to_speech,
)
from videocaptioner.core.utils.video_utils import (
    get_media_duration_ms,
    video2audio,
)

logger = setup_logger("transcript_thread")


class TranscriptThread(QThread):
    finished = pyqtSignal(TranscribeTask)
    progress = pyqtSignal(int, str)
    error = pyqtSignal(str)

    def __init__(self, task: TranscribeTask):
        super().__init__()
        self.task = task
        self.cancel_token = CancelToken()

    def stop(self):
        """请求取消（不在 UI 线程里等待，也不调用 terminate）。

        terminate() 会在工作线程持有 GIL 时强杀它，导致整个进程死锁，
        所以这里只置位取消标记，具体任务会在自己的循环里退出。
        """
        self.cancel_token.cancel()

    def run(self):
        try:
            self.task.started_at = datetime.datetime.now()
            logger.info(f"\n{self.task.transcribe_config.print_config()}")

            self._validate_task()

            # 检查是否已下载字幕文件
            if self._check_downloaded_subtitle():
                return

            self._perform_transcription()

        except CancelledError:
            self.progress.emit(100, self.tr("已取消"))
            logger.info("转录任务已取消")
        except Exception as e:
            logger.exception("转录过程中发生错误: %s", str(e))
            self.error.emit(str(e))
            self.progress.emit(100, self.tr("转录失败"))

    def _validate_task(self):
        """验证任务配置"""
        if not self.task.file_path:
            raise ValueError(self.tr("文件路径为空"))

        video_path = Path(self.task.file_path)
        if not video_path.exists():
            logger.error(f"视频文件不存在：{video_path}")
            raise ValueError(self.tr("视频文件不存在"))

        if not self.task.transcribe_config:
            raise ValueError(self.tr("转录配置为空"))

        if not self.task.output_path:
            raise ValueError(self.tr("输出路径为空"))

    def _check_downloaded_subtitle(self) -> bool:
        """检查是否存在下载的字幕文件"""
        if not (self.task.need_next_task and self.task.file_path):
            return False

        subtitle_dir = Path(self.task.file_path).parent / "subtitle"
        if not subtitle_dir.exists():
            return False

        downloaded_subtitles = list(subtitle_dir.glob("【下载字幕】*"))
        if not downloaded_subtitles:
            return False

        subtitle_file = downloaded_subtitles[0]
        self.task.output_path = str(subtitle_file)
        logger.info(f"字幕文件已下载，跳过转录。找到下载的字幕文件：{subtitle_file}")
        self.progress.emit(100, self.tr("字幕已下载"))
        self.finished.emit(self.task)
        return True

    def _perform_transcription(self):
        """执行转录流程"""
        assert self.task.file_path is not None
        assert self.task.transcribe_config is not None
        assert self.task.output_path is not None

        video_path = Path(self.task.file_path)

        self.progress.emit(5, self.tr("转换音频中"))
        logger.info("开始转换音频")

        # 创建临时音频文件（delete=False 避免 Windows 权限问题）
        temp_audio_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        temp_audio_path = temp_audio_file.name
        temp_audio_file.close()  # 立即关闭文件句柄，让 ffmpeg 可以写入

        try:
            # 转换音频文件
            # 获取选中的音轨索引（如果有）
            audio_track_index = self.task.selected_audio_track_index
            is_success = video2audio(
                str(video_path),
                output=temp_audio_path,
                audio_track_index=audio_track_index,
                cancel_token=self.cancel_token,
            )
            if not is_success:
                logger.error("音频转换失败")
                raise RuntimeError(self.tr("音频转换失败"))

            self.cancel_token.check()
            model = self.task.transcribe_config.transcribe_model
            model_name = getattr(model, "value", str(model))
            logger.info("开始语音转录，使用模型: %s", model_name)
            # 进度区只显示状态，模型名放在设置页/管理面板里
            self.progress.emit(20, self.tr("语音转录中"))

            # 进行转录
            asr_data = transcribe(
                temp_audio_path,
                self.task.transcribe_config,
                callback=self.progress_callback,
                cancel_token=self.cancel_token,
            )

            # 时间轴整理全部在转录阶段完成（单独转录、一键任务都一样）：
            # 用真实停顿收紧边界，后面字幕流程不再改动时间轴。
            if not asr_data.is_word_timestamp():
                self.progress.emit(85, self.tr("分析音频停顿…"))
                try:
                    asr_data = refine_timestamps_with_silence(
                        asr_data,
                        temp_audio_path,
                        min_silence_ms=500,
                        cancel_token=self.cancel_token,
                        audio_track_index=getattr(
                            self.task, "selected_audio_track_index", 0
                        ),
                    )
                except CancelledError:
                    raise
                except Exception as e:
                    logger.warning("音频停顿分析失败，继续使用原时间轴：%s", e)

            # 单独转录也同样整理成一句一条：
            # 补回被停顿拆开的半句，再按句末标点切开。
            if not asr_data.is_word_timestamp():
                line_limit = int(
                    getattr(
                        self.task.transcribe_config, "max_line_length", 25
                    )
                    or 25
                )
                asr_data = normalize_sentences(
                    asr_data,
                    max_word_count_cjk=line_limit,
                    max_word_count_english=line_limit,
                )
            # 短句可能被文本启发式判为词级，仍应裁掉静音尾巴。
            asr_data = snap_timestamps_to_speech(
                asr_data,
                temp_audio_path,
                min_silence_ms=300,
                cancel_token=self.cancel_token,
                audio_track_index=getattr(
                    self.task, "selected_audio_track_index", 0
                ),
                pad_ms=250,
            )
            asr_data.enforce_timing()
            # 兜底：ASR 偶尔会把片尾时间戳算到媒体时长之外
            duration_ms = get_media_duration_ms(str(video_path))
            if duration_ms:
                asr_data.clamp_to_duration(duration_ms)
            # 断句/时间轴整理后再次检查片尾重复，覆盖词级时间戳整理成句后的情况
            asr_data.drop_trailing_repeats(audio_path=temp_audio_path)

            # 保存字幕文件（根据配置的输出格式）
            output_path = Path(self.task.output_path)
            output_format_enum = self.task.transcribe_config.output_format
            base_path = output_path.with_suffix("")

            # 根据选择的格式导出
            if output_format_enum == TranscribeOutputFormatEnum.ALL:
                formats_to_export = [
                    fmt.value.lower()
                    for fmt in TranscribeOutputFormatEnum
                    if fmt != TranscribeOutputFormatEnum.ALL
                ]
            else:
                formats_to_export = [output_format_enum.value.lower()]

            if self.task.need_next_task:
                formats_to_export.append(TranscribeOutputFormatEnum.SRT.value.lower())
            formats_to_export = list(set(formats_to_export))

            # 保存字幕文件
            for fmt in formats_to_export:
                save_path = f"{base_path}.{fmt}"
                asr_data.save(save_path)
                logger.info("%s 字幕文件已保存到: %s", fmt.upper(), save_path)

            self.progress.emit(100, self.tr("转录完成"))
            self.finished.emit(self.task)
        finally:
            Path(temp_audio_path).unlink(missing_ok=True)

    def progress_callback(self, value, message):
        progress = min(20 + (value * 0.8), 100)
        self.progress.emit(int(progress), message)
