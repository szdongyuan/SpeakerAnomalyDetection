from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from base.core_algorithm.vibration.acceleration import vibration_waveform
from base.recording_process_protocol import RecordingFailure, RecordingResult
from base.audio_analysis_result_source import discover_recording_results, read_saved_selection
from base.saved_analysis_csv_reader import describe_saved_csv, read_saved_csv
from base.vibration_recording import save_vibration_csv
from base.vkinging_stores import VECalibrationStore
from base.wav_calibration_metadata import (
    append_owned_recording_calibration_metadata_result, read_wav_calibration_metadata,
    resolve_wav_channel_v2pa_factor,
)
from base.wav_pcm24 import quantize_pcm24
from consts.wav_format_consts import PCM24_SCALE
from ui.sequence.vibration_waveform import read_waveforms
from unit_test.base.test_workbench_recording_request import recording_config, request_for, repository, config_files
from unit_test.base.test_station_wav_capture import running_capture
from unit_test.base.vkinging_fakes import wav_metadata
from base import soundcard_calibration_manager as soundcard
from base.recording_device_state import recording_device_ref
from base.recording_process_protocol import FrozenConfig
from unit_test.base.recording_process_fakes import FakeBackend, device_info as ordinary_device


def test_mixed_and_microphone_files_from_same_capture(recording_config, tmp_path):
    recording, stations, device = recording_config
    dev = device.device.to_dict()
    store = VECalibrationStore(tmp_path / "registry.json")
    store.save_factor(dev, 7, v2pa_factor=17.0, calibrated_at="2026-12-08T00:00:00Z")
    one, two = stations
    vibration, microphone = one.channels
    vibration = replace(vibration, signal_type="acceleration")
    microphone = replace(microphone, signal_type="sound_pressure")
    stations = (replace(one, channels=(vibration, microphone)), replace(two, channels=(microphone,)))
    sensitivity = dict(value=100.0, unit="mV/g", source="nominal")
    store.set_vibration_sensitivity(dev, vibration.hardware_channel.physical_channel_index, sensitivity)
    req = request_for(recording, stations, device, "mixed", ve_calibration_store=store,
                      station_barcodes=((one.station_id, "A01"), (two.station_id, "B02")))
    stage = tmp_path / "audio" / "not_labeled"
    stage.mkdir(parents=True)
    req = replace(req, station_group=replace(req.station_group, final_path=str(stage.parent)), path=str(stage), target_samples=515, trim_samples=3,
                  validation_thresholds={"enabled": False})
    store.set_vibration_sensitivity(dev, 1, {**sensitivity, "value": 50})
    data = np.zeros((515, 8), np.float32)
    data[:, 1] = 2 * np.sin(2 * np.pi * np.arange(515) / 64) + 0.3
    data[:, 7] = np.linspace(-0.82, 0.8, 515)
    with running_capture(req) as (capture, _):
        assert capture.started.wait(3), capture.outcome
        capture._native_stream.feed(data)
        result = capture.wait(5)
    assert isinstance(result, RecordingResult), result
    mixed, mic = result.station_files
    assert Path(mixed.path).name.endswith("_SN-A01.wav")
    assert Path(mic.path).name.endswith("_SN-B02.wav")
    assert sf.info(mixed.path).subtype == "PCM_24"
    assert sf.info(mic.path).subtype == "PCM_24"
    saved, _ = sf.read(mixed.path, dtype="float32")
    full_scale = req.device["input_config"]["range_max"]
    np.testing.assert_array_equal(saved[:, 0], quantize_pcm24(data[3:, 1] / full_scale))
    np.testing.assert_array_equal(saved[:, 1], sf.read(mic.path, dtype="float32")[0])
    np.testing.assert_array_equal(sf.read(mic.path, dtype="float32")[0], quantize_pcm24(data[3:, 7] / full_scale))
    mic_metadata = read_wav_calibration_metadata(mic.path)
    assert mic_metadata["schema_version"] == 4
    assert mic_metadata["recorded_channels"][0]["v2pa_factor"] == 17
    new = read_wav_calibration_metadata(mixed.path)
    assert new["storage_type"] == "PCM_24" and new["acquisition"]["unit"] == "V"
    assert new["recorded_channels"][0]["volts_per_count"] == full_scale / PCM24_SCALE
    assert new["recorded_channels"][1]["volts_per_count"] == full_scale / PCM24_SCALE
    assert new["recorded_channels"][0]["sensitivity"] == sensitivity
    assert new["recorded_channels"][1]["v2pa_factor"] == 17
    assert resolve_wav_channel_v2pa_factor(new, 1).factor == 17
    with pytest.raises(ValueError, match="acceleration channel"):
        resolve_wav_channel_v2pa_factor(new, 0)
    curve, unit, rms = read_waveforms(mixed.path, mixed.channels, {1: True})[1]
    assert unit == "m/s²"
    assert rms == pytest.approx(2 * 98.0665 / np.sqrt(2), rel=1e-6)
    np.testing.assert_allclose(curve["y"], data[3:, 1] * 98.0665, atol=98.0665 * full_scale / PCM24_SCALE)
    assert curve["x"][-1] == pytest.approx(511 / req.sample_rate)
    assert save_vibration_csv(mic) is None
    path = save_vibration_csv(mixed)
    assert path == tmp_path / "csv" / "not_labeled" / Path(mixed.path).stem / "振动_振动波形.csv"
    results = discover_recording_results(mixed.path)
    assert not results.issues
    mic_item, vibration_item = results.items
    assert mic_item.channels == (("CH2", ""),) and vibration_item.channels == (("CH1", ""),)
    pressure, = read_saved_selection(mic_item, "CH2").curves
    acceleration, = read_saved_selection(vibration_item, "CH1").curves
    assert pressure.y_unit == "Pa" and acceleration.y_unit == "m/s²"
    np.testing.assert_allclose(pressure.y, saved[:, 1] * full_scale * 17, rtol=2e-7)
    np.testing.assert_allclose(acceleration.y, curve["y"], rtol=2e-7)
    # The old file format must still be readable for historical recordings.
    artifact, _, issues = describe_saved_csv(path)
    assert not issues
    saved = read_saved_csv(artifact)
    assert not saved.issues
    archived, = saved.curves
    assert (archived.channel_id, archived.x_unit, archived.y_unit) == ("CH1", "s", "m/s²")
    np.testing.assert_array_equal(archived.y, curve["y"])
    np.testing.assert_array_equal(archived.x, curve["x"])


@pytest.mark.parametrize("overrange", [False, True])
def test_pcm24_voltage_range_without_sensitivity(recording_config, tmp_path, overrange):
    recording, stations, device = recording_config
    stations = tuple(replace(station, channels=tuple(
        replace(ch, signal_type="acceleration") for ch in station.channels
    )) for station in stations)
    store = VECalibrationStore(tmp_path / "calibration.json")
    req = request_for(recording, stations, device, "voltage", ve_calibration_store=store)
    stage = tmp_path / "capture"
    stage.mkdir()
    req = replace(req, station_group=replace(req.station_group, final_path=str(tmp_path)),
                  path=str(stage), target_samples=4, trim_samples=0,
                  validation_thresholds={"enabled": False})
    limit = req.device["input_config"]["range_max"]
    block = np.zeros((4, 8), dtype=np.float32)
    block[:, 1] = [-limit, -0.25 * limit, 0.75 * limit, limit]
    block[:, 7] = block[::-1, 1]
    if overrange:
        block[0, 1] = 1.1 * limit
    with running_capture(req) as (capture, _):
        assert capture.started.wait(3)
        capture._native_stream.feed(block)
        result = capture.wait(5)
    if overrange:
        assert isinstance(result, RecordingFailure)
        assert "超过录制量程" in result.message
        return
    assert isinstance(result, RecordingResult)
    for wav in result.station_files:
        assert sf.info(wav.path).subtype == "PCM_24"
        requested = {n: False for n in range(1, len(wav.channels) + 1)}
        waveforms = read_waveforms(wav.path, wav.channels, requested)
        descriptor, _, issues = describe_saved_csv(save_vibration_csv(wav))
        assert not issues
        archived = read_saved_csv(descriptor)
        assert not archived.issues and len(archived.curves) == len(requested)
        for n, (series, unit, rms) in waveforms.items():
            assert unit == "V" and rms is None
            assert archived.curves[n - 1].y_unit == "V"
            np.testing.assert_array_equal(archived.curves[n - 1].y, series["y"])
            volts = block[:, wav.channels[n - 1].physical_channel_index]
            np.testing.assert_allclose(series["y"], volts, atol=limit / PCM24_SCALE, rtol=0)


def test_vibration_and_pressure_clear_independently(recording_config, tmp_path):
    dev = recording_config[2].device.to_dict()
    store = VECalibrationStore(tmp_path / "registry.json")
    rec = dict(source="nominal", unit="mV/(m/s²)", value=10.0)
    store.save_factor(dev, 7, v2pa_factor=13, calibrated_at="2026-12-08T00:00:00Z")
    store.set_vibration_sensitivity(dev, 7, rec)
    store.reset(dev, 7)
    assert VECalibrationStore(store.path).vibration_sensitivities(dev) == {7: rec}
    store.save_factor(dev, 7, v2pa_factor=12, calibrated_at="2026-12-08T00:00:00Z")
    store.set_vibration_sensitivity(dev, 7, None)
    assert store.get_factor(dev, 7) == 12
    assert not store.vibration_sensitivities(dev)


def test_multiblock_csv_keeps_time_and_each_channels_unit_without_wav(tmp_path):
    path = tmp_path / "audio" / "OK" / "wave.wav"
    path.parent.mkdir(parents=True)
    metadata = wav_metadata(("none", "none"))
    channels = []
    for index, saved in enumerate(metadata["recorded_channels"]):
        saved.update(signal_type="acceleration", sensitivity=None if index else
                     dict(source="nominal", unit="mV/g", value=100))
        channels.append(SimpleNamespace(signal_type="acceleration", channel_name=f"CH{index+1}",
                                        physical_channel_index=saved["physical_input_channel"]))
    volts = np.linspace(-2, 2, 32771, dtype=np.float32)
    rate = metadata["acquisition"]["sample_rate"]
    sf.write(path, np.column_stack((volts, -volts)) / 10, rate, subtype="PCM_24")
    assert append_owned_recording_calibration_metadata_result(path, metadata).appended
    save_vibration_csv(SimpleNamespace(path=path, channels=channels))
    path.unlink()
    results = discover_recording_results(path)
    assert not results.issues
    artifact, = results.items[0].artifacts
    saved = read_saved_csv(artifact)
    assert not saved.issues
    acc, voltage = saved.curves
    assert (acc.channel_id, acc.y_unit, voltage.channel_id, voltage.y_unit) == ("CH1", "m/s²", "CH2", "V")
    np.testing.assert_array_equal(acc.x, np.arange(len(volts)) / rate)
    np.testing.assert_allclose(acc.y, volts.astype(np.float64) * 98.0665, atol=10 * 98.0665 / PCM24_SCALE)
    np.testing.assert_allclose(voltage.y, -volts, atol=10 / PCM24_SCALE)


@pytest.mark.parametrize("peak,unit", [(None, "FS"), (10.0, "m/s²")])
def test_ordinary_capture_uses_frozen_vibration_parameters(recording_config, tmp_path, monkeypatch, peak, unit):
    recording, stations, snapshot = recording_config
    device = {**ordinary_device(), "hostapi_name": "MME", "max_input_channels": 2}
    monkeypatch.setattr(FakeBackend, "query_hostapis", lambda self, index: {"name": "MME"}, raising=False)
    monkeypatch.setattr(soundcard, "MIC_INPUT_CALIBRATION_PATH", str(tmp_path / "registry.json"))
    monkeypatch.setattr(soundcard.SoundDeviceManager, "get_api_info", lambda _: {"name": "MME"})
    settings = dict(sensitivity=dict(value=100, unit="mV/g", source="nominal"), full_scale_peak_volts=peak)
    soundcard.save_soundcard_vibration_channel(device, 1, settings)
    snapshot = replace(snapshot, device=FrozenConfig.snapshot(device), channels=(0, 1))
    ref = recording_device_ref(device)
    def mapped(ch):
        index = int(ch.hardware_channel.physical_channel_index == 1)
        return replace(ch, signal_type="acceleration" if index else "sound_pressure",
                       hardware_channel=replace(ch.hardware_channel, device_ref=ref, physical_channel_index=index))
    stations = tuple(replace(s, channels=tuple(map(mapped, s.channels))) for s in stations)
    req = request_for(recording, stations, snapshot, "ordinary")
    stage = tmp_path / "audio" / "not_labeled"
    stage.mkdir(parents=True)
    req = replace(req, station_group=replace(req.station_group, final_path=str(stage.parent)), path=str(stage),
                  target_samples=4, trim_samples=0, validation_thresholds={"enabled": False})
    soundcard.save_soundcard_vibration_channel(device, 1, None)
    samples = np.array([[.125, .25], [-.125, -.25]] * 2, np.float32)
    with running_capture(req) as (capture, backend):
        assert capture.started.wait(3), capture.outcome
        backend.stream.feed(samples)
        result = capture.wait(5)
    assert isinstance(result, RecordingResult), result
    mixed, mic = result.station_files
    assert sf.info(mixed.path).subtype == "PCM_24"
    np.testing.assert_array_equal(sf.read(mic.path)[0], samples[:, 0])
    series, physical_unit, rms = read_waveforms(mixed.path, mixed.channels, {1: True})[1]
    assert physical_unit == unit
    expected = samples[:, 1] if peak is None else samples[:, 1].astype(float) * peak * 98.0665
    np.testing.assert_allclose(series["y"], expected)
    mic_item, vibration_item = discover_recording_results(mixed.path).items
    assert read_saved_selection(mic_item, "CH2").curves[0].y_unit == "FS"
    vibration, = read_saved_selection(vibration_item, "CH1").curves
    assert vibration.y_unit == unit
    np.testing.assert_allclose(vibration.y, expected, rtol=2e-7)
    if peak is None:
        assert rms is None
    else:
        assert rms == pytest.approx(np.std(expected))
    descriptor, _, issues = describe_saved_csv(save_vibration_csv(mixed))
    assert not issues
    curve, = read_saved_csv(descriptor).curves
    assert curve.y_unit == unit
    np.testing.assert_allclose(curve.y, expected)


def test_waveform_without_rms_or_sensitivity(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("RMS must not run")
    monkeypatch.setattr(np, "std", forbidden)
    x = np.array([1., -2.])
    y, unit, rms = vibration_waveform(x, None, show_rms=True)
    assert y is x and unit == "V" and rms is None
    y, unit, rms = vibration_waveform(x, dict(value=10, unit="mV/(m/s²)", source="nominal"), show_rms=False)
    np.testing.assert_array_equal(y, x * 100)
    assert unit == "m/s²" and rms is None
