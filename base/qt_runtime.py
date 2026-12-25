"""Windows runtime setup shared by both GUI entry points."""

from functools import cache
import sys


@cache
def preload_system_msvcp():
    """Keep the system C++ runtime loaded before PyQt5 can load its older copy."""
    if sys.platform != "win32":
        return None

    import ctypes

    # ONNX Runtime needs the newer DLL, but the application can run without ONNX.
    LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x00000800
    try:
        return ctypes.WinDLL("msvcp140.dll", winmode=LOAD_LIBRARY_SEARCH_SYSTEM32)
    except OSError:
        # Without a system redistributable, let Qt use its bundled runtime.
        return None
