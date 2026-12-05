"""Portable launcher for VideoCaptioner 1.4.2.

Keeps all runtime data (settings, cache, work files) inside the portable
folder by making the package look like a source checkout to
``videocaptioner.config``.
"""

import os
import sys
import traceback

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(APP_DIR)

# Make the bundled package importable and make `resource/` discoverable.
sys.path.insert(0, APP_DIR)
os.chdir(APP_DIR)

_UTF8_RELAUNCHED = "VIDEOCAPTIONER_UTF8_RELAUNCHED"


def _ensure_utf8_mode():
    """Re-exec under UTF-8 mode.

    ffmpeg emits UTF-8 on stderr. Without UTF-8 mode, ``subprocess(text=True)``
    decodes it with the GBK locale codec, so any non-ASCII video path raises
    UnicodeDecodeError. ``sys.flags.utf8_mode`` cannot be changed at runtime, so
    the interpreter must be replaced -- not spawned, which risks a restart loop.
    """
    if getattr(sys.flags, "utf8_mode", 0):
        return
    if os.environ.get(_UTF8_RELAUNCHED):
        return  # Already retried; never loop.

    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ[_UTF8_RELAUNCHED] = "1"

    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass

    # 保持在同一个"无窗口"宿主里：优先用带我们版本信息和图标的宿主 exe，
    # 这样任务管理器始终显示 VideoCaptioner 而不是 Python。
    here = os.path.dirname(sys.executable)
    exe = None
    for name in ("VideoCaptioner.exe", "pythonw.exe"):
        candidate = os.path.join(here, name)
        if os.path.isfile(candidate):
            exe = candidate
            break
    if not exe:
        exe = sys.executable

    # Windows joins argv with spaces and quotes nothing, so every element that
    # may contain a space has to carry its own quotes.
    script = os.path.abspath(__file__)
    os.execv(exe, ['"%s"' % exe, '"%s"' % script])


def _fatal(title, text):
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, title, 0x10)
    except Exception:
        sys.stderr.write("%s\n%s\n" % (title, text))


def main():
    _ensure_utf8_mode()

    try:
        from videocaptioner.ui.main import main as gui_main
    except Exception:
        _fatal("VideoCaptioner 启动失败", "初始化失败：\n\n" + traceback.format_exc())
        return 1

    try:
        gui_main()
    except SystemExit:
        raise
    except Exception:
        _fatal("VideoCaptioner 运行出错", "程序异常：\n\n" + traceback.format_exc())
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
