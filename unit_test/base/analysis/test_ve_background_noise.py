"""Background subtraction must use the reference WAV's own microphone volts."""

from dataclasses import replace
import json

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import resample

from base.analysis import wav_input
from base.analysis.contracts import AnalysisChannel, AnalysisInstance, AnalysisTask
from base.analysis.executor import execute_task
from base.core_algorithm.sound_quality.noise_reduction import spectral_subtract_audio
from base.core_algorithm.sound_quality.service import _apply_loudness_noise_reduction, run_sound_quality
from base.wav_calibration_metadata import append_wav_calibration_metadata
from consts.wav_format_consts import PCM24_SCALE
from unit_test.base.test_wav_calibration_metadata import _append_raw_chunk, _metadata_list_chunk


def _metadata(rate, *channels):
    return {
        "backend": "vkinging", "schema_version": 4, "storage_type": "PCM_24",
        "acquisition": dict(model="VE3668N", machine_id="test", sample_rate=rate,
                            input_mode="IEPE", unit="V"),
        "recorded_channels": [
            dict(wav_channel_index=i, physical_input_channel=i, signal_type=kind,
                 sensitivity=None, calibrated=False, factor_source="none",
                 calibration=None, v2pa_factor=None, range_min=-limit, range_max=limit,
                 volts_per_count=limit / PCM24_SCALE)
            for i, (kind, limit) in enumerate(channels)
        ],
    }


def _config(path):
    return dict(background_noise_processing_enabled=True, background_noise_file_path=str(path))


@pytest.mark.parametrize("limit, rate", [(0.5, 48000), (10.0, 44100)])
def test_reference_uses_first_microphone_in_wav_order_and_its_own_range(tmp_path, limit, rate):
    path = tmp_path / "background.wav"
    noise = np.random.default_rng(42).integers(-128, 128, rate // 5) / 8192
    sf.write(path, np.column_stack((noise * 3, noise, -noise)), rate, subtype="PCM_24")
    metadata = _metadata(rate, ("acceleration", 1.0), ("sound_pressure", limit),
                         ("sound_pressure", 2.5))
    metadata["recorded_channels"].reverse()
    assert append_wav_calibration_metadata(path, metadata)
    volts = resample(noise * limit, 9600) if rate != 48000 else noise * limit
    signal = np.random.default_rng(7).normal(0, 0.08, 9600)
    expected = spectral_subtract_audio(signal, volts).signal
    np.testing.assert_allclose(_apply_loudness_noise_reduction(signal, 48000, _config(path)), expected)


def test_loudness_judgement_is_independent_of_background_range(tmp_path):
    rate = 44100
    volts = np.random.default_rng(7).normal(0, .05, rate)

    def recording(name, limit):
        path = tmp_path / name
        sf.write(path, volts / limit, rate, subtype="PCM_24")
        assert append_wav_calibration_metadata(path, _metadata(rate, ("sound_pressure", limit)))
        return str(path)

    measured = recording("measured.wav", 2.5)
    values = []
    for limit in (1., 5., 10.):
        reference = recording(f"noise-{limit}.wav", limit)
        item = AnalysisInstance("LOUD", "LOUD", 0, dict(
            advanced=_config(reference), limit_checked=True, limit_metric="steady_state_average",
            scalar_upper_enabled=True, scalar_upper_value=50.,
        ))
        task = AnalysisTask("test", "s", None, "c", None, measured, None,
                            (AnalysisChannel(0, "mic", "sound_pressure", v2pa_factor=10.),),
                            (item,), persist_artifacts=False)
        result = execute_task(task)
        assert result["judgement_summary"]["status"] == "OK", result.get("error")
        values.append(result["instance_results"][0]["metrics"]["steady_state_average_sone"])
    np.testing.assert_allclose(values, values[0], rtol=1e-4)


@pytest.mark.parametrize("case", ["calibrated", "absent", "invalid"])
def test_ordinary_reference_keeps_first_column_without_pressure_conversion(tmp_path, case):
    path = tmp_path / "ordinary.wav"
    noise = np.random.default_rng(42).normal(0, 0.01, 9600).astype(np.float32)
    sf.write(path, np.column_stack((noise, noise * 3)), 48000, subtype="FLOAT")
    if case == "calibrated":
        channels = [dict(wav_channel_index=i, calibrated=True, v2pa_factor=2.5, standard_spl=94)
                    for i in (0, 1)]
        assert append_wav_calibration_metadata(path, {"recorded_channels": channels})
    elif case == "invalid":
        _append_raw_chunk(path, _metadata_list_chunk(b'{"recorded_channels":[]}'))
    signal = noise.astype(np.float64) * 2
    expected = spectral_subtract_audio(signal, noise).signal
    np.testing.assert_allclose(_apply_loudness_noise_reduction(signal, 48000, _config(path)), expected)


@pytest.mark.parametrize("case", ["acceleration", "invalid_step", "legacy"])
def test_bad_reference_fails_loudness_instead_of_silently_skipping(tmp_path, case):
    path = tmp_path / "bad.wav"
    sf.write(path, np.zeros(9600), 48000, subtype="PCM_24")
    kind = "acceleration" if case == "acceleration" else "sound_pressure"
    metadata = _metadata(48000, (kind, 2.5))
    if case == "invalid_step":
        metadata["recorded_channels"][0]["volts_per_count"] *= 2
    elif case == "legacy":
        metadata["schema_version"] = 3
        metadata["acquisition"].update(range_min=-2.5, range_max=2.5)
        channel = metadata["recorded_channels"][0]
        channel["signal_type"] = "acceleration"
        del channel["range_min"], channel["range_max"]
    _append_raw_chunk(path, _metadata_list_chunk(json.dumps(metadata).encode()))
    config = {"enabled": True, "items": {"LOUD": {"enabled": True, "advanced": _config(path)}}}
    result = run_sound_quality(np.ones(24000), 48000, 2.0, config).loudness
    assert not result.enabled
    assert "背景噪声" in result.skipped_reason
    assert ("麦克风" if case == "acceleration" else "标定元数据") in result.skipped_reason


def test_background_metadata_close_failure_retries_retained_handle(tmp_path, monkeypatch):
    path = tmp_path / "background.wav"
    sf.write(path, np.zeros(9600), 48000, subtype="PCM_24")
    metadata = wav_input.inspect_wav_calibration_metadata(path)
    with path.open("rb") as handle:
        failed = replace(metadata, handles_released=False, retained_handles=((str(path), handle),))
        monkeypatch.setattr(wav_input, "inspect_wav_calibration_metadata", lambda _: failed)
        with pytest.raises(RuntimeError, match="背景噪声.*句柄"):
            _apply_loudness_noise_reduction(np.ones(9600), 48000, _config(path))
        assert handle.closed
