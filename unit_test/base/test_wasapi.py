from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from base import soundcard_audio_processor as audio
from base import wasapi
from base.streaming_audio_processor import StreamingAudioProcessor
from consts import error_code


@pytest.mark.parametrize("result, releases", [(0, 1), (1, 1), (-2147417850, 0)])
def test_audio_apartment_balances_only_owned_initializations(monkeypatch, result, releases):
    ole = Mock()
    ole.CoInitializeEx.return_value = result
    monkeypatch.setattr(wasapi, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(wasapi.ctypes, "WinDLL", lambda name: ole, raising=False)
    with pytest.raises(RuntimeError, match="stream failed"):
        with wasapi.audio_thread_com():
            ole.CoInitializeEx.assert_called_once_with(None, 0)
            ole.CoUninitialize.assert_not_called()
            raise RuntimeError("stream failed")
    assert ole.CoUninitialize.call_count == releases


def test_com_failure_does_not_start_or_uninitialize(monkeypatch):
    ole = Mock()
    ole.CoInitializeEx.return_value = -1
    monkeypatch.setattr(wasapi, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(wasapi.ctypes, "WinDLL", lambda name: ole, raising=False)
    with pytest.raises(OSError, match="CoInitializeEx"):
        with wasapi.audio_thread_com():
            pytest.fail("invalid apartment")
    ole.CoUninitialize.assert_not_called()


@pytest.fixture
def devices(monkeypatch):
    mic = dict(index=20, max_input_channels=2, hostapi_name="Windows WASAPI", default_samplerate=48000)
    speaker = dict(index=18, max_output_channels=2, hostapi_name="Windows WASAPI", default_samplerate=192000)
    monkeypatch.setattr(wasapi.sd, "query_devices", lambda device, kind=None: {20: mic, 18: speaker}[device])
    settings = Mock(return_value="exclusive")
    monkeypatch.setattr(wasapi.sd, "WasapiSettings", settings)
    return mic, speaker, settings


@pytest.mark.parametrize("api,rate", [("Windows WASAPI", 48000), ("ASIO", 192000), ("MME", 44100)])
def test_native_rate_and_other_hosts_keep_existing_stream_options(devices, api, rate):
    mic, speaker, settings = devices
    speaker.update(hostapi_name=api, default_samplerate=rate)
    with wasapi.measurement_settings(48000, mic, speaker, duplex=True) as options:
        assert options == {}
    settings.assert_not_called()


def test_blocking_playrec_keeps_original_samples_rate_and_device(devices, monkeypatch):
    mic, speaker, settings = devices
    raw = np.arange(24, dtype=np.float32).reshape(12, 2)
    playrec = Mock(return_value=raw)
    monkeypatch.setattr(wasapi.sd, "playrec", playrec)
    save = Mock()
    monkeypatch.setattr(audio, "save_audio_simple", save)
    processor = audio.SoundcardAudioProcessor()
    monkeypatch.setattr(processor, "calculate_alignment", lambda stimulus, captured: 0)
    source = np.arange(12, dtype=np.float32)
    code, recorded = processor.sd_play_rec(
        dict(input_device=mic, output_device=speaker, sr=48000, prepare_frames=0, prolong_frames=0),
        dict(data=source, amplitude=0.25, sr=48000), "capture.wav",
    )
    assert code == error_code.OK
    settings.assert_called_once_with(exclusive=True, auto_convert=False)
    assert playrec.call_count == 1
    assert playrec.call_args.kwargs["device"] == (20, 18)
    assert playrec.call_args.kwargs["extra_settings"] == (None, "exclusive")
    assert playrec.call_args.kwargs["samplerate"] == save.call_args.args[2] == 48000
    np.testing.assert_array_equal(playrec.call_args.args[0], source * 0.25)
    np.testing.assert_array_equal(recorded, raw[:, 0])


def test_blocking_exclusive_failure_never_retries_or_saves(devices, monkeypatch):
    mic, speaker, _ = devices
    playrec = Mock(side_effect=wasapi.sd.PortAudioError("device busy", -9985))
    save = Mock()
    monkeypatch.setattr(wasapi.sd, "playrec", playrec)
    monkeypatch.setattr(audio, "save_audio_simple", save)
    with pytest.raises(RuntimeError, match="48000 Hz") as caught:
        audio.SoundcardAudioProcessor().sd_play_rec(
            dict(input_device=mic, output_device=speaker, sr=48000),
            dict(data=np.ones(12), sr=48000, amplitude=1), "capture.wav",
        )
    assert "device busy" in str(caught.value)
    assert playrec.call_count == 1
    save.assert_not_called()


def test_stream_start_failure_closes_the_exclusive_stream_once(devices, monkeypatch):
    mic, speaker, settings = devices
    stream = Mock()
    stream.start.side_effect = wasapi.sd.PortAudioError("device busy", -9985)
    constructor = Mock(return_value=stream)
    monkeypatch.setattr(wasapi.sd, "Stream", constructor)
    processor = StreamingAudioProcessor()
    code, message = processor.start_streaming_playrec(
        dict(data=np.ones(16), amplitude=1), 48000, input_device=mic, output_device=speaker
    )
    assert code == error_code.INVALID_RECORD
    assert "48000 Hz" in message and "device busy" in message
    assert constructor.call_count == 1
    settings.assert_called_once_with(exclusive=True, auto_convert=False)
    stream.close.assert_called_once()
    assert not processor.is_recording and processor.stream is None


def test_runtime_host_index_and_legacy_output_index(devices, monkeypatch):
    mic, speaker, settings = devices
    mic.pop("hostapi_name")
    mic["hostapi"] = 3
    monkeypatch.setattr(wasapi.sd, "query_hostapis", lambda index: {"name": "Windows WASAPI"})
    with wasapi.measurement_settings(48000, mic, speaker["index"], duplex=True) as options:
        assert options["extra_settings"] == (None, "exclusive")
    settings.assert_called_once_with(exclusive=True, auto_convert=False)


@pytest.mark.parametrize("mode", ["record", "stream", "monitor", "duplex"])
def test_capture_modes_disable_conversion_per_direction(devices, monkeypatch, mode):
    mic, speaker, settings = devices
    mic["default_samplerate"] = 96000
    if mode == "record":
        start = Mock(return_value=np.ones((16, 2)))
        monkeypatch.setattr(wasapi.sd, "rec", start)
        code, _ = audio.SoundcardAudioProcessor.sd_rec(dict(device=mic, sr=48000, num_frames=16))
    else:
        start = Mock()
        monkeypatch.setattr(wasapi.sd, "InputStream" if mode == "stream" else "Stream", start)
        processor = StreamingAudioProcessor()
        if mode == "duplex":
            code, _ = processor.start_streaming_playrec(
                dict(data=np.ones(16), amplitude=1), 48000, input_device=mic, output_device=speaker
            )
        else:
            code, _ = processor.start_streaming_rec(
                48000, target_samples=16, device=mic, output_device=speaker, monitor_playback=mode == "monitor"
            )
        processor.stop_streaming()
    assert code == error_code.OK
    duplex = mode in ("monitor", "duplex")
    assert settings.call_count == (2 if duplex else 1)
    assert all(c.kwargs == dict(exclusive=True, auto_convert=False) for c in settings.call_args_list)
    assert start.call_args.kwargs["samplerate"] == 48000
    assert start.call_args.kwargs["extra_settings"] == (("exclusive", "exclusive") if duplex else "exclusive")
