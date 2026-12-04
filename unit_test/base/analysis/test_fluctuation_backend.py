"""Calibration and migration checks for the fluctuation-strength model."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from base.core_algorithm.sound_quality import ecma418_2_fluctuation as core



@pytest.fixture(autouse=True)
def single_blas_thread():
    with threadpool_limits(limits=1):
        yield


def am_sound(rate, seconds):
    time = np.arange(round(rate * seconds)) / rate
    return .02 / np.sqrt(.75) * (1 + np.cos(2 * np.pi * 4 * time)) * np.sin(2 * np.pi * 1000 * time)


@pytest.mark.parametrize("name,sha", [
    ("ecma418_2_fluctuation.py", "ec66096075fbf152c415a48cb98c6ca4664ff6752c3c3e7dc0c741bc5e9d5d25"),
    ("ecma418_2_hearing_model.py", "91f320be74bf80c0b48b73cffaf196e06efdd565f53cc1e13f0eb40846a9c3c5"),
])
def test_locked_core_is_unchanged(name, sha):
    assert hashlib.sha256(Path(core.__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == sha


@pytest.mark.parametrize("field,baseline", [("free", .9957942716875695), ("diffuse", .9992274608386128)])
def test_migration_matches_audited_calibration_baseline(field, baseline):
    result = core.compute_fluctuation_strength(am_sound(48000, 16), 48000, field_type=field)
    assert result.fluctuation_strength_vacil == pytest.approx(baseline, abs=1e-9)


@pytest.mark.parametrize("silent", [False, True])
def test_stationary_controls(silent):
    time = np.arange(48000 * 3) / 48000
    samples = np.zeros_like(time) if silent else np.sqrt(2) * .02 * np.sin(2 * np.pi * 1000 * time)
    result = core.compute_fluctuation_strength(samples, 48000)
    assert np.max(np.abs(result.fluctuation_strength_vs_time[result.time_s >= 2])) < 1e-6
