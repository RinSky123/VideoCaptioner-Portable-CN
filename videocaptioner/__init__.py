"""VideoCaptioner 便携增强版包入口。

这里只做一件事：在 PyQt5 之前预加载系统自带的 VC++ 运行库。
PyQt5/Qt5/bin 目录里带了一套较旧的 msvcp140/vcruntime140，
Qt 一旦先把它们加载进进程，后面再加载 onnxruntime 的原生扩展就会
直接崩溃（访问冲突）。提前加载 System32 里的新版本可以避免冲突。
"""

import os
import sys

if sys.platform == "win32":
    try:
        import ctypes

        _system_root = os.environ.get("SystemRoot") or r"C:\Windows"
        for _dll_name in (
            "msvcp140.dll",
            "vcruntime140.dll",
            "vcruntime140_1.dll",
        ):
            _dll_path = os.path.join(_system_root, "System32", _dll_name)
            if os.path.isfile(_dll_path):
                ctypes.WinDLL(_dll_path)
    except Exception:
        pass
