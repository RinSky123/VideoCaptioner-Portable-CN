"""GUI entry point — launchable via `videocaptioner` (no args) or `python -m videocaptioner.ui.main`."""

import os
import platform
import sys


def main():
    import traceback

    # 尽早安装：避免 ffmpeg/ffprobe/whisper 等控制台程序弹出黑框窗口。
    # 放在最前面，确保后续所有子进程调用都被覆盖（含第三方库内部调用）。
    from videocaptioner.core.utils.silent_process import install_silent_subprocess

    install_silent_subprocess()

    from PyQt5.QtCore import Qt, QTranslator
    from PyQt5.QtWidgets import QApplication

    from videocaptioner.config import TRANSLATIONS_PATH
    from videocaptioner.core.utils.cache import disable_cache, enable_cache
    from videocaptioner.core.utils.logger import setup_logger

    # Suppress qfluentwidgets ad
    with open(os.devnull, "w") as _devnull:
        sys.stdout, _stdout = _devnull, sys.stdout
        from qfluentwidgets import FluentTranslator
        sys.stdout = _stdout

    from videocaptioner.ui.common.config import cfg
    from videocaptioner.ui.view.main_window import MainWindow

    # Qt platform plugin path
    lib_folder = "Lib" if platform.system() == "Windows" else "lib"
    plugin_path = os.path.join(
        sys.prefix, lib_folder, "site-packages", "PyQt5", "Qt5", "plugins"
    )
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = plugin_path

    # Logger + global exception hook
    logger = setup_logger("VideoCaptioner")

    def _write_crash_log(text: str) -> None:
        """额外落一份 traceback 到 AppData，出错时窗口一闪而过也能查。"""
        try:
            from videocaptioner.config import APPDATA_PATH

            APPDATA_PATH.mkdir(parents=True, exist_ok=True)
            with open(APPDATA_PATH / "crash.log", "a", encoding="utf-8") as fh:
                fh.write(text + chr(10) + "-" * 60 + chr(10))
        except Exception:
            pass

    def exception_hook(exctype, value, tb):
        text = "".join(traceback.format_exception(exctype, value, tb))
        logger.error(text)
        _write_crash_log(text)
        sys.__excepthook__(exctype, value, tb)

    sys.excepthook = exception_hook

    # 线程里的异常默认只打一行，这里一并记录完整堆栈
    try:
        import threading

        _prev_hook = threading.excepthook

        def _thread_hook(args):
            text = "".join(
                traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)
            )
            logger.error("线程异常：%s", text)
            _write_crash_log(text)
            _prev_hook(args)

        threading.excepthook = _thread_hook
    except Exception:
        pass

    # Cache
    if cfg.get(cfg.cache_enabled):
        enable_cache()
    else:
        disable_cache()

    # DPI scaling
    if cfg.get(cfg.dpiScale) == "Auto":
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough  # type: ignore
        )
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)  # type: ignore
    else:
        os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
        os.environ["QT_SCALE_FACTOR"] = str(cfg.get(cfg.dpiScale))
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)  # type: ignore
    # 视频预览用 libmpv 的 OpenGL 渲染；Qt 默认可能走 ANGLE(GLES)，
    # 和 mpv 的桌面 OpenGL/FBO 互操作会黑屏。这里强制桌面 OpenGL。
    if platform.system() == "Windows":
        QApplication.setAttribute(Qt.AA_UseDesktopOpenGL, True)  # type: ignore

    app = QApplication(sys.argv)
    # 统一中文 Windows 的系统 UI 字体，避免纯 Qt 控件回退到宋体
    from PyQt5.QtGui import QFont

    app.setFont(QFont("Microsoft YaHei UI", 9))
    # 全应用统一细滚动条，避免设置页/长列表里冒出 Windows 默认的浅色粗条
    app.setStyleSheet(
        app.styleSheet()
        + """
        QScrollBar:vertical {
            background: transparent; width: 8px; margin: 0px;
            border: none;
        }
        QScrollBar::handle:vertical {
            background: rgba(128, 128, 128, 0.55);
            border-radius: 4px; min-height: 30px;
        }
        QScrollBar::handle:vertical:hover {
            background: rgba(128, 128, 128, 0.78);
        }
        QScrollBar:horizontal {
            background: transparent; height: 8px; margin: 0px;
            border: none;
        }
        QScrollBar::handle:horizontal {
            background: rgba(128, 128, 128, 0.55);
            border-radius: 4px; min-width: 30px;
        }
        QScrollBar::handle:horizontal:hover {
            background: rgba(128, 128, 128, 0.78);
        }
        QScrollBar::add-line, QScrollBar::sub-line {
            width: 0px; height: 0px; background: none; border: none;
        }
        QScrollBar::add-page, QScrollBar::sub-page {
            background: transparent;
        }
        QScrollBar::up-arrow, QScrollBar::down-arrow,
        QScrollBar::left-arrow, QScrollBar::right-arrow {
            background: none; border: none;
        }
        """
    )
    app.setAttribute(Qt.AA_DontCreateNativeWidgetSiblings, True)  # type: ignore

    # 任务栏/固定项：让 Windows 把窗口归到 VideoCaptioner 而不是 pythonw
    from videocaptioner.core.utils.app_identity import apply_app_identity

    apply_app_identity()  # 进程标识 + 开始菜单快捷方式


    # i18n
    locale = cfg.get(cfg.language).value
    app.installTranslator(FluentTranslator(locale))
    my_translator = QTranslator()
    my_translator.load(str(TRANSLATIONS_PATH / f"VideoCaptioner_{locale.name()}.qm"))
    app.installTranslator(my_translator)

    w = MainWindow()
    w.show()

    # 窗口句柄就绪后写窗口级 AUMID（必须在 show 之后）
    try:
        from videocaptioner.core.utils.app_identity import set_window_app_id

        set_window_app_id(int(w.winId()))
    except Exception:
        pass

    # 更新残留清理放到后台线程：第一次升级时可能要删很多文件，
    # 放在启动路径上会让窗口看起来"卡死"（第二次启动没东西可删，就正常了）。
    def _cleanup_in_background():
        try:
            from videocaptioner.core.utils.updater import cleanup_leftovers

            cleanup_leftovers()
        except Exception:
            logger.exception("清理更新残留失败")

    import threading

    threading.Thread(target=_cleanup_in_background, daemon=True).start()

    # 主线程卡顿会被记录到 app.log，便于定位“界面无响应”类问题
    from videocaptioner.core.utils.ui_watchdog import UIWatchdog

    watchdog = UIWatchdog(app)
    watchdog.start()
    app.aboutToQuit.connect(watchdog.stop)

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
