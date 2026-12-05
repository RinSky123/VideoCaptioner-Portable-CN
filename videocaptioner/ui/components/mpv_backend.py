# coding:utf-8
"""Minimal libmpv backend: software render into a QImage + audio clock.

The app only needs a small part of the libmpv API.  Keeping the binding
local avoids depending on python-mpv and lets us use the software renderer
(``MPV_RENDER_API_TYPE_SW``) directly.
"""
from __future__ import annotations

import ctypes
import os
import sys
import time
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_double,
    c_int,
    c_int64,
    c_size_t,
    c_void_p,
    cast,
    create_string_buffer,
)
from pathlib import Path
from typing import Optional

from PyQt5.QtGui import QImage

from videocaptioner.config import RESOURCE_PATH

# ---------------------------------------------------------------- library

_DLL: Optional[ctypes.CDLL] = None
_DLL_DIR = RESOURCE_PATH / "mpv"


def _load_library() -> ctypes.CDLL:
    global _DLL
    if _DLL is not None:
        return _DLL
    candidates = [
        _DLL_DIR / "libmpv-2.dll",
        _DLL_DIR / "libmpv.dll",
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise RuntimeError("找不到 libmpv-2.dll，请检查 resource/mpv 目录")
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(path.parent))
        except Exception:
            pass
    _DLL = ctypes.CDLL(str(path))
    return _DLL


class MpvRenderParam(Structure):
    _fields_ = [("type_id", c_int), ("data", c_void_p)]


class MpvOpenGLInitParams(Structure):
    _fields_ = [
        ("get_proc_address", c_void_p),
        ("get_proc_address_ctx", c_void_p),
    ]


class MpvOpenGLFbo(Structure):
    _fields_ = [
        ("fbo", c_int),
        ("w", c_int),
        ("h", c_int),
        ("internal_format", c_int),
    ]


# void *(*get_proc_address)(void *ctx, const char *name)
GL_GET_PROC_ADDRESS = CFUNCTYPE(c_void_p, c_void_p, c_char_p)

_UPDATE_CB = CFUNCTYPE(None, c_void_p)


def _configure(lib: ctypes.CDLL) -> None:
    lib.mpv_client_api_version.restype = ctypes.c_ulong
    lib.mpv_error_string.restype = c_char_p
    lib.mpv_error_string.argtypes = [c_int]
    lib.mpv_create.restype = c_void_p
    lib.mpv_initialize.argtypes = [c_void_p]
    lib.mpv_initialize.restype = c_int
    lib.mpv_terminate_destroy.argtypes = [c_void_p]
    lib.mpv_free.argtypes = [c_void_p]
    lib.mpv_set_option_string.argtypes = [c_void_p, c_char_p, c_char_p]
    lib.mpv_set_option_string.restype = c_int
    lib.mpv_set_property_string.argtypes = [c_void_p, c_char_p, c_char_p]
    lib.mpv_set_property_string.restype = c_int
    lib.mpv_get_property_string.argtypes = [c_void_p, c_char_p]
    lib.mpv_get_property_string.restype = c_void_p
    lib.mpv_get_property.argtypes = [c_void_p, c_char_p, c_int, c_void_p]
    lib.mpv_get_property.restype = c_int
    lib.mpv_command.argtypes = [c_void_p, POINTER(c_char_p)]
    lib.mpv_command.restype = c_int
    lib.mpv_command_async.argtypes = [c_void_p, ctypes.c_ulonglong, POINTER(c_char_p)]
    lib.mpv_command_async.restype = c_int
    lib.mpv_render_context_create.argtypes = [
        POINTER(c_void_p), c_void_p, POINTER(MpvRenderParam)
    ]
    lib.mpv_render_context_create.restype = c_int
    lib.mpv_render_context_set_update_callback.argtypes = [
        c_void_p, _UPDATE_CB, c_void_p
    ]
    lib.mpv_render_context_update.argtypes = [c_void_p]
    lib.mpv_render_context_update.restype = c_int64
    lib.mpv_render_context_render.argtypes = [c_void_p, POINTER(MpvRenderParam)]
    lib.mpv_render_context_render.restype = c_int
    lib.mpv_render_context_report_swap.argtypes = [c_void_p]
    lib.mpv_render_context_free.argtypes = [c_void_p]


class MpvPlayer:
    """Thin wrapper around libmpv.  All methods are safe from the GUI thread."""

    RENDER_PARAM_INVALID = 0
    RENDER_PARAM_API_TYPE = 1
    RENDER_PARAM_OPENGL_INIT_PARAMS = 2
    RENDER_PARAM_OPENGL_FBO = 3
    RENDER_PARAM_FLIP_Y = 4
    RENDER_PARAM_SW_SIZE = 17
    RENDER_PARAM_SW_FORMAT = 18
    RENDER_PARAM_SW_STRIDE = 19
    RENDER_PARAM_SW_POINTER = 20

    def __init__(
        self,
        render_width: int = 640,
        render_height: int = 360,
        render_mode: str = "sw",
    ):
        self._lib = _load_library()
        _configure(self._lib)
        api = self._lib.mpv_client_api_version()
        self._api_version = (api >> 16, api & 0xFFFF)
        if self._api_version < (2, 3):
            raise RuntimeError(
                "libmpv 版本过旧（需要支持软件渲染的 2.3+ API）"
            )
        self.render_mode = "gl" if render_mode == "gl" else "sw"
        self._handle = self._lib.mpv_create()
        if not self._handle:
            raise RuntimeError("libmpv 初始化失败")
        self._ctx = c_void_p()
        self._render_w = max(2, int(render_width))
        self._render_h = max(2, int(render_height))
        self._pitch = 0
        self._buffer = None
        self._buffer_addr = 0
        self._frame_flag = False
        self._update_cb = _UPDATE_CB(self._on_render_update)
        self._last_error = ""
        self._pending_seek_ms = 0
        self._closed = False
        self._null_update_cb = _UPDATE_CB(0)
        self._gl_init_params = None
        self._gl_proc_ptr = None
        self._set_options()
        code = self._lib.mpv_initialize(self._handle)
        if code < 0:
            raise RuntimeError(self._error(code))
        if self.render_mode == "sw":
            self._create_render_context()

    # ------------------------------------------------------------ helpers
    def _error(self, code: int) -> str:
        try:
            raw = self._lib.mpv_error_string(code)
            return raw.decode("utf-8", "replace") if raw else str(code)
        except Exception:
            return str(code)

    def _set_options(self) -> None:
        options = {
            "vo": "libmpv",
            "audio": "yes",
            "video": "yes",
            "pause": "yes",
            "keep-open": "yes",
            "idle": "yes",
            "force-window": "no",
            "hr-seek": "yes",
            "hr-seek-framedrop": "yes",
            "video-sync": "audio",
            "audio-pitch-correction": "yes",
            "sub": "no",
            "sub-auto": "no",
            "audio-file-auto": "no",
            "input-default-bindings": "no",
            "input-vo-keyboard": "no",
            "osc": "no",
            "osd-level": "0",
            "osd-bar": "no",
            "border": "no",
            "terminal": "no",
            "msg-level": "all=no",
            "cache": "yes",
            "demuxer-max-bytes": "128MiB",
            "demuxer-max-back-bytes": "32MiB",
            # 安全的硬件解码：能硬解就硬解（D3D11VA/DXVA2，拷贝回内存），
            # 不支持的编码/显卡自动回退软件解码，不影响当前软件渲染管线。
            # 统一用 copy-safe 硬解：解码在 GPU，帧拷回内存后再交给
            # OpenGL 渲染。比零拷贝少一点极限性能，但不会因为 D3D11/GL
            # 互操作失败出现黑屏，兼容性更稳。
            "hwdec": "auto-copy-safe",
            "vd-lavc-threads": str(max(2, (os.cpu_count() or 4) - 1)),
        }
        if self.render_mode == "gl":
            # GPU 渲染时铺满控件并裁掉溢出，和软件路径的 max(scale) 一致，
            # 不出现黑边/白边。软件路径自己在 QWidget 里裁，不要重复设置。
            options["panscan"] = "1.0"
        for key, value in options.items():
            self._lib.mpv_set_option_string(
                self._handle, key.encode(), str(value).encode()
            )

    def _create_render_context(self) -> None:
        lib = self._lib
        params = (MpvRenderParam * 2)()
        params[0].type_id = self.RENDER_PARAM_API_TYPE
        params[0].data = cast(c_char_p(b"sw"), c_void_p)
        params[1].type_id = self.RENDER_PARAM_INVALID
        params[1].data = None
        code = lib.mpv_render_context_create(
            byref(self._ctx), self._handle, params
        )
        if code < 0:
            raise RuntimeError("mpv 软件渲染器创建失败：" + self._error(code))
        self._allocate_buffer()
        lib.mpv_render_context_set_update_callback(
            self._ctx, self._update_cb, None
        )

    def _on_render_update(self, _data) -> None:
        self._frame_flag = True


    def _allocate_buffer(self) -> None:
        self._pitch = ((self._render_w * 4 + 63) // 64) * 64
        size = self._pitch * self._render_h
        raw = create_string_buffer(size + 128)
        addr = (ctypes.addressof(raw) + 63) & ~63
        self._buffer = (raw, (ctypes.c_char * size).from_address(addr))
        self._buffer_addr = addr

    def set_render_size(self, width: int, height: int) -> None:
        width = max(2, min(1920, int(width)))
        height = max(2, min(1080, int(height)))
        if width == self._render_w and height == self._render_h:
            return
        self._render_w, self._render_h = width, height
        if self.render_mode == "sw":
            self._allocate_buffer()
        self._frame_flag = True

    def render_size(self):
        return self._render_w, self._render_h

    # ------------------------------------------------------------ commands
    def command(self, *args) -> int:
        if self._closed or not self._handle or not args:
            return 0
        arr = (c_char_p * (len(args) + 1))()
        for i, item in enumerate(args):
            arr[i] = str(item).encode("utf-8")
        arr[len(args)] = None
        return self._lib.mpv_command(self._handle, arr)

    def command_async(self, *args) -> int:
        if self._closed or not self._handle or not args:
            return 0
        arr = (c_char_p * (len(args) + 1))()
        for i, item in enumerate(args):
            arr[i] = str(item).encode("utf-8")
        arr[len(args)] = None
        return self._lib.mpv_command_async(self._handle, 0, arr)

    def set_property(self, name: str, value) -> None:
        if self._closed or not self._handle:
            return
        if isinstance(value, bool):
            value = "yes" if value else "no"
        self._lib.mpv_set_property_string(
            self._handle, str(name).encode(), str(value).encode()
        )

    def get_property(self, name: str):
        if self._closed or not self._handle:
            return None
        raw = self._lib.mpv_get_property_string(
            self._handle, str(name).encode()
        )
        if not raw:
            return None
        try:
            text = ctypes.string_at(raw).decode("utf-8", "replace")
        finally:
            self._lib.mpv_free(raw)
        low = text.lower()
        if low in ("yes", "no"):
            return low == "yes"
        try:
            return float(text)
        except ValueError:
            return text

    def get_double(self, name: str, default: float = 0.0) -> float:
        if self._closed or not self._handle:
            return default
        value = c_double(0.0)
        code = self._lib.mpv_get_property(
            self._handle, str(name).encode(), 5, byref(value)
        )
        return value.value if code >= 0 else default

    def get_flag(self, name: str, default: bool = False) -> bool:
        if self._closed or not self._handle:
            return default
        value = c_int(0)
        code = self._lib.mpv_get_property(
            self._handle, str(name).encode(), 3, byref(value)
        )
        return bool(value.value) if code >= 0 else default

    # ------------------------------------------------------------- media
    def load(self, path: str, start_ms: int = 0) -> None:
        self._pending_seek_ms = max(0, int(start_ms))
        self.command(
            "loadfile", str(path), "replace"
        )
        self.set_property("pause", True)

    def _apply_pending_seek(self) -> None:
        """loadfile 之后 duration 还没出来时 seek 会被丢掉，等文件就绪再补。"""
        if not self._pending_seek_ms:
            return
        if self.get_double("duration", 0.0) <= 0:
            return
        target = self._pending_seek_ms
        self._pending_seek_ms = 0
        self.command(
            "seek", f"{target / 1000.0:.3f}", "absolute", "exact"
        )

    def seek(self, position_ms: int) -> None:
        self._pending_seek_ms = 0
        self.command_async(
            "seek",
            f"{max(0, int(position_ms)) / 1000.0:.3f}",
            "absolute",
            "exact",
        )

    def seek_blocking(self, position_ms: int) -> None:
        self.command(
            "seek",
            f"{max(0, int(position_ms)) / 1000.0:.3f}",
            "absolute",
            "exact",
        )

    def frame_step(self, direction: int = 1) -> None:
        self.command_async("frame-step" if direction > 0 else "frame-back-step")

    def play(self) -> None:
        self.set_property("pause", False)

    def pause(self) -> None:
        self.set_property("pause", True)

    def set_paused(self, paused: bool) -> None:
        self.set_property("pause", bool(paused))

    def is_paused(self) -> bool:
        return self.get_flag("pause", True)

    def is_playing(self) -> bool:
        if self.is_paused():
            return False
        if self.get_flag("eof-reached", False):
            return False
        return True

    def time_ms(self) -> int:
        self._apply_pending_seek()
        value = self.get_double("time-pos", -1.0)
        if value is None or value < 0:
            return 0
        return int(round(value * 1000))

    def duration_ms(self) -> int:
        value = self.get_double("duration", 0.0)
        return max(0, int(round(value * 1000)))

    def set_rate(self, rate: float) -> None:
        self.set_property("speed", f"{max(0.05, float(rate)):.3f}")

    def set_reverse(self, reverse: bool) -> None:
        self.set_property(
            "play-direction", "backward" if reverse else "forward"
        )

    def set_volume(self, volume: int) -> None:
        self.set_property("volume", max(0, min(130, int(volume))))

    def set_mute(self, muted: bool) -> None:
        self.set_property("mute", bool(muted))

    def get_mute(self) -> bool:
        return self.get_flag("mute", False)

    def get_volume(self) -> int:
        return int(round(self.get_double("volume", 100.0)))

    # ------------------------------------------------------------ render
    def init_gl_render(self, get_proc_address) -> bool:
        """在 QOpenGLWidget 的 GL 上下文就绪后创建 OpenGL 渲染上下文。

        必须在 GUI 线程、且目标 GL 上下文已经 current 时调用。
        """
        if self.render_mode != "gl" or self._closed:
            return False
        if self._ctx:
            return True
        try:
            init = MpvOpenGLInitParams(
                cast(get_proc_address, c_void_p), None
            )
            params = (MpvRenderParam * 3)()
            params[0].type_id = self.RENDER_PARAM_API_TYPE
            params[0].data = cast(c_char_p(b"opengl"), c_void_p)
            params[1].type_id = self.RENDER_PARAM_OPENGL_INIT_PARAMS
            params[1].data = cast(byref(init), c_void_p)
            params[2].type_id = self.RENDER_PARAM_INVALID
            params[2].data = None
            code = self._lib.mpv_render_context_create(
                byref(self._ctx), self._handle, params
            )
            if code < 0:
                self._last_error = (
                    "mpv OpenGL 渲染器创建失败：" + self._error(code)
                )
                self._ctx = c_void_p()
                return False
            # 保留引用，避免 ctypes 回调被 GC
            self._gl_init_params = init
            self._gl_proc_ptr = get_proc_address
            self._lib.mpv_render_context_set_update_callback(
                self._ctx, self._update_cb, None
            )
            return True
        except Exception as exc:
            self._last_error = str(exc)
            self._ctx = c_void_p()
            return False

    def has_frame(self) -> bool:
        return bool(self._frame_flag)

    def render_gl(
        self,
        fbo: int,
        width: int,
        height: int,
        flip_y: bool = True,
        force: bool = False,
    ) -> bool:
        """把最新一帧渲染到 QOpenGLWidget 的 FBO。"""
        if (
            self.render_mode != "gl"
            or not self._ctx
            or self._closed
        ):
            return False
        if not self._frame_flag and not force:
            return False
        self._frame_flag = False
        try:
            lib = self._lib
            lib.mpv_render_context_update(self._ctx)
            fbo_data = MpvOpenGLFbo(
                int(fbo), int(width), int(height), 0
            )
            flip = c_int(1 if flip_y else 0)
            params = (MpvRenderParam * 3)()
            params[0].type_id = self.RENDER_PARAM_OPENGL_FBO
            params[0].data = cast(byref(fbo_data), c_void_p)
            params[1].type_id = self.RENDER_PARAM_FLIP_Y
            params[1].data = cast(byref(flip), c_void_p)
            params[2].type_id = self.RENDER_PARAM_INVALID
            params[2].data = None
            code = lib.mpv_render_context_render(self._ctx, params)
            if code < 0:
                self._last_error = self._error(code)
                return False
            lib.mpv_render_context_report_swap(self._ctx)
            return True
        except Exception as exc:
            self._last_error = str(exc)
            return False

    def render_image(self) -> Optional[QImage]:
        """Render the newest frame to RGB32 memory; returns None if no frame."""
        if self.render_mode != "sw":
            return None
        if not self._ctx or self._closed:
            return None
        try:
            self._apply_pending_seek()
            if not self._frame_flag:
                return None
            self._frame_flag = False
            lib = self._lib
            lib.mpv_render_context_update(self._ctx)
            size = (c_int * 2)(self._render_w, self._render_h)
            fmt = c_char_p(b"bgr0")
            stride = c_size_t(self._pitch)
            ptr = c_void_p(self._buffer_addr)
            params = (MpvRenderParam * 5)()
            params[0].type_id = self.RENDER_PARAM_SW_SIZE
            params[0].data = cast(size, c_void_p)
            params[1].type_id = self.RENDER_PARAM_SW_FORMAT
            params[1].data = cast(fmt, c_void_p)
            params[2].type_id = self.RENDER_PARAM_SW_STRIDE
            params[2].data = cast(byref(stride), c_void_p)
            params[3].type_id = self.RENDER_PARAM_SW_POINTER
            params[3].data = ptr
            params[4].type_id = self.RENDER_PARAM_INVALID
            params[4].data = None
            code = lib.mpv_render_context_render(self._ctx, params)
            if code < 0:
                self._last_error = self._error(code)
                return None
            from PyQt5 import sip

            addr = self._buffer_addr
            image = QImage(
                sip.voidptr(addr),
                self._render_w,
                self._render_h,
                self._pitch,
                QImage.Format_RGB32,
            ).copy()
            # 外部内存包装的 RGB32 在缩放绘制时会被 Qt 画成黑色；
            # 转成 ARGB32（alpha 全 255）后再交给界面，任何缩放都正常。
            image = image.convertToFormat(QImage.Format_ARGB32)
            lib.mpv_render_context_report_swap(self._ctx)
            return image
        except Exception as exc:
            self._last_error = str(exc)
            return None

    def close(self) -> None:
        """释放渲染上下文。

        libmpv 的 update 回调可能在另一个线程里触发，直接 free 会和回调
        竞争导致进程退出时崩溃。先摘掉回调、停掉解码，等一小会儿再释放。
        """
        if self._closed:
            return
        self._closed = True
        try:
            if self._ctx:
                self._lib.mpv_render_context_set_update_callback(
                    self._ctx, self._null_update_cb, None
                )
            if self._handle:
                self._lib.mpv_set_property_string(
                    self._handle, b"pause", b"yes"
                )
                self.command("stop")
        except Exception:
            pass
        time.sleep(0.08)
        try:
            if self._ctx:
                self._lib.mpv_render_context_free(self._ctx)
                self._ctx = c_void_p()
        except Exception:
            pass
        try:
            if self._handle:
                self._lib.mpv_terminate_destroy(self._handle)
                self._handle = None
        except Exception:
            pass
