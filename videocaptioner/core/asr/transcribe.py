import os
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional

from videocaptioner.core.asr.asr_data import ASRData
from videocaptioner.core.asr.bcut import BcutASR
from videocaptioner.core.asr.chunked_asr import ChunkedASR
from videocaptioner.core.asr.faster_whisper import FasterWhisperASR
from videocaptioner.core.asr.jianying import JianYingASR
from videocaptioner.core.asr.language import detect_asr_language
from videocaptioner.core.asr.whisper_api import WhisperAPI
from videocaptioner.core.asr.whisper_cpp import WhisperCppASR
from videocaptioner.core.entities import (
    FasterWhisperModelEnum,
    TranscribeConfig,
    TranscribeModelEnum,
)
from videocaptioner.core.utils.cancellation import CancelToken
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.subtitle_naming import language_name_from_code


logger = setup_logger("transcribe")

# 这些是本地 Whisper 模型，语言参数会影响识别内容；
# 自动检测时先采样判断语言，再用明确语言完整转录。
_LOCAL_WHISPER_MODELS = {
    TranscribeModelEnum.FASTER_WHISPER,
    TranscribeModelEnum.WHISPER_CPP,
}


def _scaled_callback(
    callback: Optional[Callable[[int, str], None]], start: int, end: int
):
    if callback is None:
        return None

    def inner(value: int, message: str):
        value = max(0, min(100, int(value)))
        callback(start + int((end - start) * value / 100), message)

    return inner


def _build_probe_audio(audio_path: str, window_ms: int = 8000) -> Optional[str]:
    """从音频的 20% / 50% / 80% 各取一段，拼成约 24 秒的检测样本。

    不直接取开头，是因为片头经常是音乐、静音或环境声，
    Whisper 在这种片段上很容易把语言判错。
    """
    try:
        from pydub import AudioSegment

        from videocaptioner.core.subtitle.subtitle_extractor import (
            ffmpeg_path,
            ffprobe_path,
        )

        converter = ffmpeg_path()
        probe = ffprobe_path()
        if converter:
            AudioSegment.converter = converter
        if probe:
            AudioSegment.ffprobe = probe

        audio = AudioSegment.from_file(audio_path)
        total = len(audio)
        if total <= 0:
            return None

        if total <= window_ms:
            sample = audio
        else:
            fractions = (0.2, 0.5, 0.8)
            sample = AudioSegment.empty()
            for fraction in fractions:
                start = int(total * fraction)
                start = min(start, max(0, total - window_ms))
                sample += audio[start:start + window_ms]

        fd, path = tempfile.mkstemp(suffix=".wav", prefix="vc_lang_")
        os.close(fd)
        sample.export(path, format="wav")
        return path
    except Exception as e:
        logger.warning("自动语言检测采样失败，将直接使用模型自动检测：%s", e)
        return None


def _select_probe_model(config: TranscribeConfig):
    """优先用已下载的小模型做语言探测；没有就沿用当前模型。"""
    model_dir = Path(config.faster_whisper_model_dir or "")
    if model_dir.is_dir():
        for model in (FasterWhisperModelEnum.BASE, FasterWhisperModelEnum.TINY):
            if (model_dir / f"faster-whisper-{model.value}").is_dir():
                return model
    return config.faster_whisper_model


def _probe_language(
    audio_path: str,
    config: TranscribeConfig,
    callback: Optional[Callable[[int, str], None]],
    cancel_token: Optional[CancelToken],
) -> Optional[str]:
    """先用一段有代表性的语音判断语言；失败时返回 None。"""
    if config.transcribe_model not in _LOCAL_WHISPER_MODELS:
        return None

    probe_path = _build_probe_audio(audio_path)
    if not probe_path:
        return None

    try:
        if callback:
            callback(2, "检测语言…")
        probe_model = _select_probe_model(config)
        logger.info(
            "语言探测使用模型 %s，样本约 24 秒",
            getattr(probe_model, "value", probe_model),
        )
        probe_config = replace(
            config,
            transcribe_language="",
            need_word_time_stamp=False,
            faster_whisper_model=probe_model,
            # 探测样本只有 24 秒，别为它跑补漏
            faster_whisper_auto_fill=False,
        )
        asr = _create_asr_instance(probe_path, probe_config, cancel_token)
        data = asr.run(callback=_scaled_callback(callback, 2, 18))
        code, confidence = detect_asr_language(data)
        if code and confidence >= 0.75:
            label = language_name_from_code(code) or code
            logger.info("自动语言检测：%s (%s, %.2f)", code, label, confidence)
            return code
        logger.info(
            "自动语言检测置信度不足：code=%s confidence=%.2f",
            code, confidence,
        )
        return None
    except Exception as e:
        logger.warning("自动语言检测失败，改用模型自身检测：%s", e)
        return None
    finally:
        try:
            os.unlink(probe_path)
        except OSError:
            pass


def transcribe(
    audio_path: str,
    config: TranscribeConfig,
    callback=None,
    cancel_token: CancelToken | None = None,
) -> ASRData:
    """Transcribe audio file using specified configuration.

    Args:
        audio_path: Path to audio file
        config: Transcription configuration
        callback: Progress callback function(progress: int, message: str)
        cancel_token: 取消标记，用户取消任务时尽快结束底层进程

    Returns:
        ASRData: Transcription result data
    """

    def _default_callback(x, y):
        pass

    if callback is None:
        callback = _default_callback

    if config.transcribe_model is None:
        raise ValueError("Transcription model not set")

    run_callback = callback
    auto_language = not (config.transcribe_language or "").strip()

    if auto_language and config.transcribe_model in _LOCAL_WHISPER_MODELS:
        detected = _probe_language(audio_path, config, callback, cancel_token)
        if detected:
            label = language_name_from_code(detected) or detected
            callback(20, f"识别为{label}")
            config = replace(config, transcribe_language=detected)
            run_callback = _scaled_callback(callback, 20, 100)
        else:
            callback(20, "模型自动检测")
            run_callback = _scaled_callback(callback, 20, 100)

    # Create ASR instance based on model type
    asr = _create_asr_instance(audio_path, config, cancel_token)

    # Run transcription
    asr_data = asr.run(callback=run_callback)

    # 片尾静音里 Whisper 可能重复前面几句，先去掉再优化时间轴
    asr_data.drop_trailing_repeats(audio_path=audio_path)

    # 保留识别器给出的原始边界，后续统一根据真实静音收紧。
    # 这里不能把相邻字幕边界推到中间，否则会造成上一句拖尾、下一句提前。

    callback(100, "转录完成")
    return asr_data


def _create_asr_instance(
    audio_path: str,
    config: TranscribeConfig,
    cancel_token: CancelToken | None = None,
) -> ChunkedASR:
    """Create appropriate ASR instance based on configuration.

    Args:
        audio_path: Path to audio file
        config: Transcription configuration

    Returns:
        ChunkedASR: Chunked ASR instance ready to run
    """
    model_type = config.transcribe_model

    if model_type == TranscribeModelEnum.JIANYING:
        return _create_jianying_asr(audio_path, config)

    elif model_type == TranscribeModelEnum.BIJIAN:
        return _create_bijian_asr(audio_path, config)

    elif model_type == TranscribeModelEnum.WHISPER_CPP:
        return _create_whisper_cpp_asr(audio_path, config)

    elif model_type == TranscribeModelEnum.WHISPER_API:
        return _create_whisper_api_asr(audio_path, config)

    elif model_type == TranscribeModelEnum.FASTER_WHISPER:
        return _create_faster_whisper_asr(audio_path, config, cancel_token)

    else:
        raise ValueError(f"Invalid transcription model: {model_type}")


def _create_jianying_asr(audio_path: str, config: TranscribeConfig) -> ChunkedASR:
    """Create JianYing ASR instance with chunking support."""
    asr_kwargs = {
        "use_cache": True,
        "need_word_time_stamp": config.need_word_time_stamp,
    }
    return ChunkedASR(
        asr_class=JianYingASR, audio_path=audio_path, asr_kwargs=asr_kwargs
    )


def _create_bijian_asr(audio_path: str, config: TranscribeConfig) -> ChunkedASR:
    """Create Bijian ASR instance with chunking support."""
    asr_kwargs = {
        "use_cache": True,
        "need_word_time_stamp": config.need_word_time_stamp,
    }
    return ChunkedASR(asr_class=BcutASR, audio_path=audio_path, asr_kwargs=asr_kwargs)


def _create_whisper_cpp_asr(audio_path: str, config: TranscribeConfig) -> ChunkedASR:
    """Create WhisperCpp ASR instance with chunking support."""
    asr_kwargs = {
        "use_cache": True,
        "need_word_time_stamp": config.need_word_time_stamp,
        "language": config.transcribe_language,
        "whisper_model": config.whisper_model.value if config.whisper_model else None,
    }
    return ChunkedASR(
        asr_class=WhisperCppASR,
        audio_path=audio_path,
        asr_kwargs=asr_kwargs,
        chunk_concurrency=1,  # 本地转录使用单线程
        chunk_length=60 * 20,  # 每块20分钟
    )


def _create_whisper_api_asr(audio_path: str, config: TranscribeConfig) -> ChunkedASR:
    """Create Whisper API ASR instance with chunking support."""
    asr_kwargs = {
        "use_cache": True,
        "need_word_time_stamp": config.need_word_time_stamp,
        "language": config.transcribe_language,
        "whisper_model": config.whisper_api_model or "whisper-1",
        "api_key": config.whisper_api_key or "",
        "base_url": config.whisper_api_base or "",
        "prompt": config.whisper_api_prompt or "",
    }
    return ChunkedASR(
        asr_class=WhisperAPI, audio_path=audio_path, asr_kwargs=asr_kwargs
    )


def _create_faster_whisper_asr(
    audio_path: str,
    config: TranscribeConfig,
    cancel_token: CancelToken | None = None,
) -> ChunkedASR:
    """Create FasterWhisper ASR instance with chunking support."""
    asr_kwargs = {
        "use_cache": True,
        "need_word_time_stamp": config.need_word_time_stamp,
        "faster_whisper_program": config.faster_whisper_program or "",
        "language": config.transcribe_language,
        "whisper_model": (
            config.faster_whisper_model.value if config.faster_whisper_model else "base"
        ),
        "model_dir": config.faster_whisper_model_dir or "",
        "device": config.faster_whisper_device,
        "vad_filter": config.faster_whisper_vad_filter,
        "vad_threshold": config.faster_whisper_vad_threshold,
        "vad_method": (
            config.faster_whisper_vad_method.value
            if config.faster_whisper_vad_method
            else ""
        ),
        "ff_mdx_kim2": config.faster_whisper_ff_mdx_kim2,
        "one_word": config.faster_whisper_one_word,
        "prompt": config.faster_whisper_prompt,
        "auto_fill": config.faster_whisper_auto_fill,
        # 换人停顿阈值：超过就断句，避免两个人说的话并成一句
        "max_gap_ms": config.faster_whisper_max_gap_ms,
        "cancel_token": cancel_token,
    }
    return ChunkedASR(
        asr_class=FasterWhisperASR,
        audio_path=audio_path,
        asr_kwargs=asr_kwargs,
        chunk_concurrency=1,  # 本地转录使用单线程
        chunk_length=60 * 20,  # 每块20分钟
        cancel_token=cancel_token,
    )


if __name__ == "__main__":
    # 示例用法
    from videocaptioner.core.entities import WhisperModelEnum

    # 创建配置
    config = TranscribeConfig(
        transcribe_model=TranscribeModelEnum.WHISPER_CPP,
        transcribe_language="zh",
        whisper_model=WhisperModelEnum.MEDIUM,
    )

    # 转录音频
    audio_file = "test.wav"

    def progress_callback(progress: int, message: str):
        print(f"Progress: {progress}%, Message: {message}")

    result = transcribe(audio_file, config, callback=progress_callback)
    print(result)
