"""Windows audio thread setup and rate-preserving WASAPI capture settings."""

import ctypes
import sys
from contextlib import contextmanager

from base.language_manager import translate
from base.log_manager import LogManager
from base.sound_device_manager import sd


RPC_E_CHANGED_MODE = 0x80010106


@contextmanager
def audio_thread_com():
    """PortAudio initializes COM on its importing thread, not on new Qt workers."""
    if sys.platform != "win32":
        yield
        return

    ole32 = ctypes.WinDLL("ole32")
    # COINIT_MULTITHREADED. RPC_E_CHANGED_MODE means the thread already owns an apartment.
    result = ole32.CoInitializeEx(None, 0)
    if result < 0 and (result & 0xffffffff) != RPC_E_CHANGED_MODE:
        raise OSError(f"CoInitializeEx failed (HRESULT 0x{result & 0xffffffff:08X})")
    try:
        yield
    finally:
        if result >= 0:  # Both S_OK and S_FALSE require a matching release.
            ole32.CoUninitialize()


def _is_wasapi(device):
    if not isinstance(device, dict):
        return False
    api = device.get("hostapi_name")
    if not api and device.get("hostapi") is not None:
        api = sd.query_hostapis(device["hostapi"])["name"]
    return api == "Windows WASAPI"


def _exclusive_if_needed(device, sample_rate):
    mix_rate = device.get("default_samplerate") if isinstance(device, dict) else None
    if mix_rate and float(mix_rate) != sample_rate and _is_wasapi(device):
        return sd.WasapiSettings(exclusive=True, auto_convert=False)
    return None


@contextmanager
def measurement_settings(sample_rate, input_device, output_device=None, *, duplex=False):
    """Bypass only mismatched WASAPI mixers. Never convert, change devices or retry a measurement."""
    # Legacy duplex callers can pass an output index. Resolve it only for WASAPI inputs.
    if duplex and output_device is not None and not isinstance(output_device, dict):
        if _is_wasapi(input_device):
            output_device = sd.query_devices(output_device, kind="output")
    capture = _exclusive_if_needed(input_device, sample_rate)
    playback = _exclusive_if_needed(output_device, sample_rate) if duplex else None
    if capture is None and playback is None:
        yield {}
        return

    LogManager.set_log_handler("soundcard_core").info(
        f"WASAPI measurement: rate={sample_rate} Hz, exclusive_input={capture is not None}, "
        f"exclusive_output={playback is not None}, auto_convert=False"
    )
    try:
        yield {"extra_settings": (capture, playback) if duplex else capture}
    except sd.PortAudioError as exc:
        message = translate(
            "无法以 {0} Hz 进行 WASAPI 独占采集。请关闭占用设备的程序，或将 Windows 设备格式设为 {0} Hz。未启用重采样。"
        ).format(sample_rate)
        raise RuntimeError(f"{message}\n{exc}") from exc
