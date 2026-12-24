import hashlib
import copy
import json
import os
import re
import logging
import math
import stat
import tempfile
from pathlib import Path

import numpy as np
from audioread import DecodeError
from librosa.util.exceptions import ParameterError
from soundfile import SoundFileError

from base.file_ops import FileOps
from base.pre_processing.swept_sine_chirps import StimulusSignal
from base.stimulus_defaults import (
    get_default_generated_noise,
    has_default_stimulus_source,
    set_default_generated_noise,
)
from base.stimulus_signal.frequency_stepped import (
    generate_frequency_stepped,
    resolve_frequency_stepped_schedule,
    validate_frequency_stepped_schedule_metadata,
)
from base.stimulus_signal.methods import normalize_stimulus_method
from base.save_data import save_audio_simple
from base.load_audio import load_audio_preserve_rate, load_audio_simple
from base.log_manager import LogManager
from consts.audio_consts import LEGACY_STIMULUS_MAX_DURATION_S
from consts.frequency_stepped_consts import (
    FREQUENCY_STEPPED_CANONICAL_METADATA_KEYS,
    FREQUENCY_STEPPED_FILENAME_KEYS,
    FREQUENCY_STEPPED_GENERATOR_KEYS,
    FREQUENCY_STEPPED_METHOD,
    FREQUENCY_STEPPED_WAV_ERROR_KEY,
    SUPPORTED_STIMULUS_METHODS,
)
from consts import model_consts
from consts.running_consts import DEFAULT_DIR


_WAV_READ_ERRORS = (
    OSError, EOFError, DecodeError, SoundFileError, ParameterError, ValueError, ZeroDivisionError,
)


def _get_logger(logger=None):
    if logger is not None:
        return logger
    try:
        return LogManager.set_log_handler("core")
    except Exception:
        logging.basicConfig(level=logging.INFO)
        return logging.getLogger("core")


def _sanitize_filename(name: str) -> str:
    """
    Make a string safe for use as a filename on Windows/macOS/Linux.
    """
    if not name:
        return "stimulus"
    # Replace reserved characters on Windows: \ / : * ? " < > |
    name = re.sub(r'[\\\\/:*?"<>|]+', "_", name)
    name = name.strip().strip(".")
    return name or "stimulus"


def _build_stimulus_name_from_info(stimulus_info: dict) -> str:
    try:
        info = stimulus_info or {}
        if normalize_stimulus_method(info.get("stimulus_method", "")) == FREQUENCY_STEPPED_METHOD:
            values = []
            for key in FREQUENCY_STEPPED_FILENAME_KEYS:
                if key not in info or info.get(key) is None:
                    continue
                value = info.get(key)
                if key == "stimulus_method":
                    value = FREQUENCY_STEPPED_METHOD
                values.append(str(value))
            raw = "_".join(values)
        else:
            raw = "_".join(str(v) for v in info.values())
    except Exception:
        raw = ""
    raw = _sanitize_filename(raw)
    # Prevent extremely long filenames on Windows
    if len(raw) > 180:
        digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:10]
        raw = raw[:160] + "_" + digest
    return raw


def _iter_candidate_paths(raw_path: str, base_dirs: list) -> list:
    """
    Build candidate absolute paths from a raw path string.
    raw_path may be absolute, relative to DEFAULT_DIR, or relative to config dir.
    """
    if not raw_path:
        return []
    # An installed program and its business data usually have different roots.
    # Search the selected data directory and the queue directory for old files.
    candidates = [os.path.join(base, raw_path) for base in base_dirs if base]
    if not candidates:
        candidates.append(raw_path)

    # Normalize, de-dup, and unify separators
    normalized = []
    seen = set()
    for p in candidates:
        if not p:
            continue
        try:
            pp = os.path.abspath(p)
        except Exception:
            pp = p
        pp = pp.replace("\\", "/")
        if pp not in seen:
            seen.add(pp)
            normalized.append(pp)
    return normalized


def required_stimulus_wav_key(detail):
    """Return the source file key when parameters alone cannot reproduce the waveform."""
    info = detail.get("stimulus_info") or {}
    method = normalize_stimulus_method(info.get("stimulus_method", "chirp"))
    if method == FREQUENCY_STEPPED_METHOD:
        return None
    if info.get("use_custom_stimulus") is not True and detail.get("load_stimulus_signal_path"):
        return "load_stimulus_signal_path"
    if method == "noise" and detail.get("stimulus_signal_path"):
        return "stimulus_signal_path"
    return None


def resolve_stimulus_wav_path(raw_path, config_path=None):
    if not raw_path:
        return None
    config_dir = os.path.dirname(config_path) if config_path else None
    candidates = _iter_candidate_paths(raw_path, [DEFAULT_DIR, config_dir])
    return next((path for path in candidates if os.path.isfile(path)), candidates[0])


def _try_load_existing_wav(detail: dict, sample_rate: int, base_dirs: list, logger=None, keys=None):
    """
    Try loading wav from configured detail path keys.
    Returns (y, used_abs_path) or (None, None).
    """
    logger = _get_logger(logger)

    if keys is None:
        keys = ("stimulus_signal_path", "load_stimulus_signal_path")

    for key in keys:
        raw = (detail or {}).get(key)
        for p in _iter_candidate_paths(raw, base_dirs):
            if not p:
                continue
            if not os.path.exists(p):
                continue
            try:
                y, _ = load_audio_simple(p, sample_rate)
                if y is None or not np.size(y) or not np.all(np.isfinite(y)):
                    continue
                return y, p
            except Exception as e:
                logger.warning(f"Failed to load stimulus wav at {p}: {e}")
                continue
    return None, None


def _waveform_sample_count(stimulus_signal) -> int:
    signal = np.asarray(stimulus_signal)
    if signal.ndim == 0:
        return 0
    return int(signal.shape[0])


def _sync_waveform_runtime_metadata(stimulus_info: dict, stimulus_signal, sample_rate: int, *, preserve_schedule=False):
    if not isinstance(stimulus_info, dict):
        return
    sample_count = _waveform_sample_count(stimulus_signal)
    stimulus_info["sample_rate"] = int(sample_rate)
    stimulus_info["total_time"] = float(sample_count) / float(sample_rate)
    count_keys = ("sample_count", "num_samples")
    if not preserve_schedule:
        count_keys += ("playback_sample_count", "alignment_sample_count")
    for key in count_keys:
        if key in stimulus_info:
            stimulus_info[key] = sample_count


def _wav_path_identity(path):
    return os.path.normcase(os.path.realpath(path))


def _default_wav_candidates(detail, using_config_path=None):
    config_dir = os.path.dirname(using_config_path) if using_config_path else None
    candidates = []
    diagnostics = []
    seen = set()
    for key in ("load_stimulus_signal_path", "stimulus_signal_path"):
        raw_path = detail.get(key)
        if not raw_path:
            continue
        try:
            expanded = _iter_candidate_paths(os.fsdecode(raw_path), [DEFAULT_DIR, config_dir])
        except TypeError as error:
            diagnostics.append(f"{key} ({raw_path!r}): {error}")
            continue
        for path in expanded:
            try:
                identity = _wav_path_identity(path)
            except (OSError, ValueError) as error:
                diagnostics.append(f"{path}: {error}")
                continue
            if identity not in seen:
                seen.add(identity)
                candidates.append(path)
    return candidates, diagnostics, seen


def _load_default_wav(detail, sample_rate, using_config_path, logger):
    candidates, diagnostics, identities = _default_wav_candidates(detail, using_config_path)
    for path in candidates:
        try:
            if not stat.S_ISREG(os.stat(path).st_mode):
                raise ValueError("path is not a regular file")
            if sample_rate is None:
                samples, native_rate = load_audio_preserve_rate(path)
                resolved_rate = _runtime_sample_rate_value(native_rate)
            else:
                samples, _ = load_audio_simple(path, sample_rate)
                resolved_rate = sample_rate
            if samples is None or not np.size(samples) or not np.all(np.isfinite(samples)):
                raise ValueError("waveform must contain nonempty, finite samples")
        except _WAV_READ_ERRORS as error:
            reason = str(error) or str(error.__context__ or "") or type(error).__name__
            diagnostics.append(f"{path}: {reason}")
            continue
        loaded = samples, resolved_rate, path
        break
    else:
        loaded = None

    for issue in diagnostics:
        logger.warning(f"Cannot use default stimulus WAV {issue}")
    return loaded, diagnostics, identities


def _positive_default_parameter(value, name, *, integer=False):
    if integer:
        if type(value) is int and value > 0:
            return value
        raise ValueError(f"{name} must be a positive integer")
    try:
        if type(value) in (int, float) and math.isfinite(value) and value > 0:
            return value
    except OverflowError:
        raise ValueError(f"{name} must be a positive finite number") from None
    raise ValueError(f"{name} must be a positive finite number")


def _require_default_fields(info, fields):
    missing = [name for name in fields if info.get(name) is None]
    if missing:
        raise ValueError(f"Missing default stimulus parameters: {', '.join(missing)}")


def _validate_default_generator_inputs(info, sample_rate):
    if not isinstance(info, dict):
        raise ValueError("Missing default stimulus parameter object: stimulus_info")
    if sample_rate is None:
        try:
            sample_rate = _runtime_sample_rate_value(info.get("sample_rate"))
        except ValueError:
            raise ValueError("stimulus_info.sample_rate must be a positive integer") from None
    _require_default_fields(info, ("stimulus_method",))
    method = normalize_stimulus_method(info["stimulus_method"])
    _require_supported_stimulus_method(method)
    if method == FREQUENCY_STEPPED_METHOD:
        _require_default_fields(info, ("frequency_mode", "min_duration", "min_cycles"))
        resolve_frequency_stepped_schedule(info, sample_rate)
        return

    _require_default_fields(info, ("stimulus_type", "total_time"))
    stimulus_type = info["stimulus_type"]
    supported_types = {
        "chirp": ("linear", "log", "mirror_linear", "mirror_log"),
        "step": ("linear", "log"),
        "noise": ("white_noise", "pink_noise"),
    }
    if stimulus_type not in supported_types[method]:
        raise ValueError(f"Unsupported stimulus_type for {method}: {stimulus_type}")

    duration = _positive_default_parameter(info["total_time"], "total_time")
    if duration > LEGACY_STIMULUS_MAX_DURATION_S:
        raise ValueError(f"total_time must be at most {LEGACY_STIMULUS_MAX_DURATION_S:g} seconds")
    max_samples = np.iinfo(np.intp).max // np.dtype(float).itemsize
    repetitions = _positive_default_parameter(info.get("repeat_times", 1), "repeat_times", integer=True)
    if repetitions > max_samples:
        raise ValueError("repeat_times exceeds the representable waveform size")
    if method != "noise":
        _require_default_fields(info, ("start_freq", "stop_freq"))
        start_freq = _positive_default_parameter(info["start_freq"], "start_freq")
        stop_freq = _positive_default_parameter(info["stop_freq"], "stop_freq")
        if max(start_freq, stop_freq) > sample_rate / 2:
            raise ValueError("start_freq and stop_freq must not exceed half the sample_rate")
        log_ratios = ()
        if method == "chirp" and stimulus_type == "mirror_log":
            log_ratios = (start_freq / stop_freq, stop_freq / start_freq)
        elif method == "chirp" and stimulus_type == "log" and start_freq != stop_freq:
            log_ratios = (stop_freq / start_freq,)
        if any(not math.isfinite(ratio) or ratio <= 0 or ratio == 1 for ratio in log_ratios):
            raise ValueError("start_freq and stop_freq must yield a finite, nonzero logarithmic sweep")

    sections = 1
    if method == "step":
        _require_default_fields(info, ("num_steps",))
        sections = _positive_default_parameter(info["num_steps"], "num_steps", integer=True)
        if sections > max_samples:
            raise ValueError("num_steps exceeds the representable waveform size")
    elif stimulus_type in ("mirror_linear", "mirror_log"):
        sections = 2
    samples_per_section = duration / repetitions / sections * sample_rate
    if not math.isfinite(samples_per_section) or samples_per_section < 1:
        raise ValueError("total_time must provide a finite, nonempty waveform at the sample_rate")
    if int(samples_per_section) * sections * repetitions > max_samples:
        raise ValueError("total_time exceeds the representable waveform size at the sample_rate")


def _validate_default_parameters(info, sample_rate, diagnostics):
    try:
        _validate_default_generator_inputs(info, sample_rate)
    except ValueError as error:
        if not diagnostics:
            raise
        wav_issues = " | ".join(diagnostics)
        raise ValueError(f"Cannot use default stimulus WAV ({wav_issues}). {error}") from error


def validate_default_stimulus_config(detail, *, using_config_path=None, logger=None):
    """Check for a readable source WAV or usable parameters without generating audio."""
    if logger is None:
        logger = logging.getLogger("core")
    loaded, diagnostics, _ = _load_default_wav(detail, None, using_config_path, logger)
    if loaded is None:
        _validate_default_parameters(detail.get("stimulus_info"), None, diagnostics)


def _default_wav_runtime_info(detail, samples, sample_rate):
    info = detail.get("stimulus_info")
    if not isinstance(info, dict):
        info = {}
    info["use_custom_stimulus"] = False
    stepped = normalize_stimulus_method(info.get("stimulus_method")) == FREQUENCY_STEPPED_METHOD
    _sync_waveform_runtime_metadata(info, samples, sample_rate, preserve_schedule=stepped)
    return info


def _with_default_wav_schedule(info, sample_count, sample_rate, stored_sample_rate):
    try:
        metadata_rate = _runtime_sample_rate_value(info.get("schedule_sample_rate", stored_sample_rate))
    except ValueError:
        metadata_rate = sample_rate
    try:
        schedule = resolve_frequency_stepped_schedule(info, sample_rate)
        playback_count = schedule.metadata["playback_sample_count"]
        if playback_count != sample_count:
            raise ValueError(f"WAV has {sample_count} samples but the schedule requires {playback_count}")
        if metadata_rate == sample_rate:
            validate_frequency_stepped_schedule_metadata(info, schedule)
    except (TypeError, ValueError, OverflowError) as error:
        derived_keys = FREQUENCY_STEPPED_CANONICAL_METADATA_KEYS.difference(
            FREQUENCY_STEPPED_GENERATOR_KEYS, {"stimulus_method", "total_time"},
        )
        for key in derived_keys:
            info.pop(key, None)
        info[FREQUENCY_STEPPED_WAV_ERROR_KEY] = f"frequency_stepped WAV schedule is invalid: {error}"
        return info
    return _merge_frequency_stepped_metadata(info, schedule.metadata)


def resolve_default_stimulus(detail, *, runtime_sample_rate, using_config_path=None, logger=None):
    """Preview in memory. A None rate keeps a source WAV at its native rate."""
    samples, rate, info, source_path, _ = _resolve_default_stimulus(
        detail, runtime_sample_rate, using_config_path, logger,
    )
    return samples, rate, info, source_path


def _resolve_default_stimulus(detail, runtime_sample_rate, using_config_path, logger, *, persist=False):
    if logger is None:
        logger = logging.getLogger("core")
    runtime_detail = copy.deepcopy(detail)
    sample_rate = None
    if persist or runtime_sample_rate is not None:
        sample_rate = _runtime_sample_rate_value(runtime_sample_rate)
    loaded, diagnostics, source_paths = _load_default_wav(runtime_detail, sample_rate, using_config_path, logger)
    if loaded is not None:
        samples, sample_rate, source_path = loaded
        info = _default_wav_runtime_info(runtime_detail, samples, sample_rate)
        return samples, sample_rate, info, source_path, False

    info = runtime_detail.get("stimulus_info")
    _validate_default_parameters(info, sample_rate, diagnostics)
    if sample_rate is None:
        sample_rate = _runtime_sample_rate_value(info["sample_rate"])
    info["use_custom_stimulus"] = True
    if persist and normalize_stimulus_method(info["stimulus_method"]) == "noise":
        saved = _reuse_default_noise(detail, info, sample_rate, logger)
        if saved is not None:
            info = _runtime_stimulus_info(runtime_detail, sample_rate)
            _sync_waveform_runtime_metadata(info, saved, sample_rate)
            return saved, sample_rate, info, None, False

    samples, sample_rate, info, method = _generate_stimulus_data(runtime_detail, sample_rate, logger)
    modified = persist and _persist_generated_default(detail, samples, sample_rate, info, method, source_paths, logger)
    if method != FREQUENCY_STEPPED_METHOD:
        _sync_waveform_runtime_metadata(info, samples, sample_rate)
    return samples, sample_rate, info, None, modified


def _require_supported_stimulus_method(method):
    if method not in SUPPORTED_STIMULUS_METHODS:
        raise ValueError(f"Unsupported stimulus_method: {method}")


def _runtime_sample_rate_value(runtime_sample_rate) -> int:
    if isinstance(runtime_sample_rate, (bool, np.bool_)):
        raise ValueError("runtime_sample_rate must be a positive integer")
    try:
        sample_rate = int(runtime_sample_rate)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("runtime_sample_rate must be a positive integer") from None
    try:
        if float(runtime_sample_rate) != sample_rate:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError("runtime_sample_rate must be a positive integer") from None
    if sample_rate <= 0:
        raise ValueError("runtime_sample_rate must be a positive integer")
    return sample_rate


def _runtime_stimulus_info(detail: dict, runtime_sample_rate: int) -> dict:
    stimulus_info = dict((detail or {}).get("stimulus_info") or {})
    method = normalize_stimulus_method(stimulus_info.get("stimulus_method", "chirp"))
    _require_supported_stimulus_method(method)
    stimulus_info["stimulus_method"] = method
    stimulus_info["sample_rate"] = runtime_sample_rate
    if detail is not None:
        detail["stimulus_info"] = stimulus_info
        detail["sample_rate"] = runtime_sample_rate
    return stimulus_info


def _frequency_stepped_generator_kwargs(schedule_metadata: dict) -> dict:
    """Select generator inputs from an already resolved schedule."""
    return {
        key: schedule_metadata[key]
        for key in FREQUENCY_STEPPED_GENERATOR_KEYS
        if key in schedule_metadata
    }


def _merge_frequency_stepped_metadata(stimulus_info: dict, generated_metadata: dict) -> dict:
    merged = dict(generated_metadata)
    for key, value in (stimulus_info or {}).items():
        if key in merged and key not in ("stimulus_label",):
            continue
        merged[key] = value
    return merged


def _generate_frequency_stepped_runtime(stimulus_info: dict, sample_rate: int):
    schedule = resolve_frequency_stepped_schedule(stimulus_info, sample_rate)
    kwargs = _frequency_stepped_generator_kwargs(schedule.metadata)
    result = generate_frequency_stepped(**kwargs)
    metadata = _merge_frequency_stepped_metadata(stimulus_info, result.metadata)
    result.metadata.clear()
    result.metadata.update(metadata)
    return result


def _generate_stimulus_data(detail: dict, runtime_sample_rate: int, logger=None):
    sample_rate = _runtime_sample_rate_value(runtime_sample_rate)
    stimulus_info = _runtime_stimulus_info(detail, sample_rate)
    return _generate_stimulus_data_at_rate(detail, stimulus_info, sample_rate, logger=logger)


def _generate_stimulus_data_at_rate(detail: dict, stimulus_info: dict, sample_rate: int, logger=None):
    """Generate with the runtime rate and method already resolved at the caller boundary."""
    logger = _get_logger(logger)
    method = stimulus_info["stimulus_method"]

    stimulus_data = None
    try:
        if method == FREQUENCY_STEPPED_METHOD:
            result = _generate_frequency_stepped_runtime(stimulus_info, sample_rate)
            stimulus_data = result.data
            stimulus_info.clear()
            stimulus_info.update(result.metadata)
            detail["stimulus_info"] = stimulus_info
            detail["alignment_sample_count"] = result.metadata.get("alignment_sample_count")
        else:
            create_function_dict = {
                "chirp": StimulusSignal().generate_chirps,
                "step": StimulusSignal().generate_steps,
                "noise": StimulusSignal().generate_noise,
            }
            create_fn = create_function_dict[method]
            stimulus_data, _sr = create_fn(**stimulus_info)
            if _sr:
                sample_rate = int(_sr)
            detail["stimulus_info"] = stimulus_info
        if stimulus_data is None:
            raise ValueError("Generated stimulus_data is None")
        stimulus_data = np.asarray(stimulus_data, dtype="float32")
    except Exception as e:
        logger.error(f"Failed to generate stimulus from stimulus_info: {e}")
        raise ValueError(f"Failed to generate {method} stimulus: {e}") from e

    if not stimulus_data.size or not np.all(np.isfinite(stimulus_data)):
        raise ValueError(f"Invalid {method} stimulus waveform")

    return stimulus_data, sample_rate, stimulus_info, method


def noise_filename_stem(data, sample_rate):
    # Two independent noise realizations can have identical settings.
    digest = hashlib.sha256(np.asarray(data, dtype="<f4").tobytes()).hexdigest()
    return f"noise_{sample_rate}_{digest}"


def _default_generated_directory():
    return Path(model_consts.STORED_STIMULUS_PATH) / "default_generated"


def _default_parameter_id(info, method):
    if method == FREQUENCY_STEPPED_METHOD:
        inputs = _frequency_stepped_generator_kwargs(info)
    else:
        inputs = {
            "stimulus_type": info["stimulus_type"],
            "total_time": float(info["total_time"]),
            "repeat_times": info.get("repeat_times", 1),
        }
        if method != "noise":
            inputs.update(start_freq=float(info["start_freq"]), stop_freq=float(info["stop_freq"]))
        if method == "step":
            inputs["num_steps"] = info["num_steps"]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest()


def _read_matching_generated_wav(path, sample_rate, sample_count, waveform_id, logger):
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError("path is not a regular file")
        samples, native_rate = load_audio_preserve_rate(path, mono=False)
        if native_rate != sample_rate:
            raise ValueError(f"native sample rate {native_rate} does not match {sample_rate}")
        if samples.ndim != 1 or samples.size != sample_count or not np.all(np.isfinite(samples)):
            raise ValueError("waveform must contain the expected number of finite mono samples")
        if noise_filename_stem(samples, sample_rate) != waveform_id:
            raise ValueError("waveform identity does not match")
    except _WAV_READ_ERRORS as error:
        reason = str(error) or str(error.__context__ or "") or type(error).__name__
        logger.warning(f"Cannot reuse generated default stimulus WAV {path}: {reason}")
        return None
    return samples


def _reuse_default_noise(detail, info, sample_rate, logger):
    noise = get_default_generated_noise(detail)
    if (
        noise is None
        or type(noise.get("sample_rate")) is not int
        or noise["sample_rate"] != sample_rate
        or noise.get("parameter_id") != _default_parameter_id(info, "noise")
    ):
        return None

    sample_count = noise.get("sample_count")
    waveform_id = noise.get("waveform_id")
    relative_path = noise.get("path")
    if type(sample_count) is not int or sample_count < 1:
        return None
    if not isinstance(waveform_id, str) or not isinstance(relative_path, str):
        return None

    path = Path(relative_path)
    try:
        root = Path(DEFAULT_DIR).resolve()
        directory = _default_generated_directory().resolve()
        resolved_path = (root / path).resolve()
        if (
            path.anchor or path.suffix.lower() != ".wav" or not directory.is_relative_to(root)
            or not resolved_path.is_relative_to(directory)
        ):
            raise ValueError("expected a relative WAV path in the default output directory")
    except (OSError, RuntimeError, ValueError) as error:
        logger.warning(f"Cannot use generated default noise path {relative_path!r}: {error}")
        return None

    return _read_matching_generated_wav(resolved_path, sample_rate, sample_count, waveform_id, logger)


def _save_default_wav(target, samples, sample_rate, waveform_id, logger):
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".wav", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            save_audio_simple(temporary, samples, sample_rate)
            try:
                os.replace(temporary, target)
            except PermissionError:
                # Windows can deny replacement while a concurrent writer publishes
                # the same target. Accept it only if the complete waveform matches.
                if not target.is_file() or _read_matching_generated_wav(
                    target, sample_rate, _waveform_sample_count(samples), waveform_id, logger,
                ) is None:
                    raise
        finally:
            temporary.unlink(missing_ok=True)
    except OSError as error:
        raise OSError(f"Cannot save generated default stimulus WAV {target}: {error}") from error


def _select_generated_wav_target(stem, source_paths, sample_rate, sample_count, waveform_id, logger):
    directory = _default_generated_directory()
    target = directory / f"{stem}.wav"
    suffix = 0
    while True:
        if _wav_path_identity(target) not in source_paths:
            if not os.path.lexists(target):
                return target, False
            if not target.is_symlink() and _read_matching_generated_wav(
                target, sample_rate, sample_count, waveform_id, logger,
            ) is not None:
                return target, True
        suffix += 1
        target = directory / f"{stem}_{suffix}.wav"


def _persist_generated_default(detail, samples, sample_rate, info, method, source_paths, logger):
    parameter_id = _default_parameter_id(info, method)
    waveform_id = noise_filename_stem(samples, sample_rate)
    sample_count = _waveform_sample_count(samples)
    if method == "noise":
        stem = waveform_id
    else:
        # Identical concurrent writers resolve to the same complete waveform.
        identity = hashlib.sha256(f"{parameter_id}:{waveform_id}".encode("ascii")).hexdigest()
        stem = f"{method}_{sample_rate}_{identity}"

    target, exists = _select_generated_wav_target(
        stem, source_paths, sample_rate, sample_count, waveform_id, logger,
    )
    if method == "noise":
        relative_path = target.resolve().relative_to(Path(DEFAULT_DIR).resolve()).as_posix()
    if not exists:
        _save_default_wav(target, samples, sample_rate, waveform_id, logger)
    if method == "noise":
        return set_default_generated_noise(detail, {
            "path": relative_path,
            "sample_rate": sample_rate,
            "sample_count": sample_count,
            "parameter_id": parameter_id,
            "waveform_id": waveform_id,
        })
    return False


def generate_and_save_stimulus(detail: dict, *, runtime_sample_rate: int, logger=None):
    """
    Generate stimulus from detail["stimulus_info"], save to STORED_STIMULUS_PATH,
    and update detail["stimulus_signal_path"] (relative to DEFAULT_DIR).

    Returns (stimulus_data, sample_rate, saved_abs_path) or (None, sr, None) on failure.
    """
    sample_rate = _runtime_sample_rate_value(runtime_sample_rate)
    stimulus_info = _runtime_stimulus_info(detail, sample_rate)
    return _generate_and_save_stimulus_at_rate(detail, stimulus_info, sample_rate, logger=logger)


def _generate_and_save_stimulus_at_rate(detail: dict, stimulus_info: dict, sample_rate: int, logger=None):
    logger = _get_logger(logger)
    stimulus_data, sample_rate, stimulus_info, _method = _generate_stimulus_data_at_rate(
        detail, stimulus_info, sample_rate, logger=logger,
    )

    # Save to disk
    try:
        if _method == "noise":
            stimulus_name = noise_filename_stem(stimulus_data, sample_rate)
        else:
            stimulus_name = _build_stimulus_name_from_info(stimulus_info)
        save_path = os.path.join(model_consts.STORED_STIMULUS_PATH, f"{stimulus_name}.wav")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        save_audio_simple(save_path, stimulus_data, sample_rate)
        rel = FileOps.get_relative_path(save_path, DEFAULT_DIR)
        detail["stimulus_signal_path"] = rel
        # We re-generated, so the original loaded wav is not relevant anymore
        detail["load_stimulus_signal_path"] = None
        return stimulus_data, sample_rate, save_path
    except Exception as e:
        logger.error(f"Failed to save regenerated stimulus wav: {e}")
        return stimulus_data, sample_rate, None


def set_data_struct_stimulus_signal(
    data_struct,
    detail,
    using_config_path: str = None,
    *,
    runtime_sample_rate: int,
    logger=None,
) -> bool:
    """Prepare playback or a golden capture, returning whether the queue changed."""
    if detail is None:
        return False
    logger = _get_logger(logger)
    if has_default_stimulus_source(detail):
        return _set_default_stimulus_runtime(data_struct, detail, runtime_sample_rate, using_config_path, logger)
    sample_rate = _runtime_sample_rate_value(runtime_sample_rate)
    stimulus_info = _runtime_stimulus_info(detail, sample_rate)
    method = stimulus_info["stimulus_method"]
    config_dir = os.path.dirname(using_config_path) if using_config_path else None
    key = required_stimulus_wav_key(detail)
    modified = False
    stimulus_signal = None
    if key:
        stimulus_signal, _ = _try_load_existing_wav(
            detail, sample_rate, [DEFAULT_DIR, config_dir], logger=logger, keys=(key,)
        )
        if stimulus_signal is None:
            raise ValueError(f"Cannot load stimulus WAV: {detail[key]}")
    elif method == "noise":
        stimulus_signal, sample_rate, saved_path = _generate_and_save_stimulus_at_rate(
            detail, stimulus_info, sample_rate, logger=logger
        )
        if not saved_path:
            raise ValueError("Cannot save noise stimulus WAV")
        modified = True
    elif method != FREQUENCY_STEPPED_METHOD and detail.get("stimulus_signal_path"):
        # Older queues may have used a resampled WAV when recording their golden
        # sample. Keep that exact playback when available, even across rate changes.
        stimulus_signal, _ = _try_load_existing_wav(
            detail, sample_rate, [DEFAULT_DIR, config_dir], logger=logger, keys=("stimulus_signal_path",)
        )
    if stimulus_signal is None:
        stimulus_signal, sample_rate, stimulus_info, method = _generate_stimulus_data_at_rate(
            detail, stimulus_info, sample_rate, logger=logger
        )

    current_stimulus_info = detail.get("stimulus_info") or stimulus_info
    _publish_stimulus_runtime(data_struct, stimulus_signal, sample_rate, current_stimulus_info, method)
    return modified


def set_data_struct_analysis_reference_signal(
    data_struct,
    detail,
    using_config_path: str = None,
    *,
    runtime_sample_rate: int,
    logger=None,
) -> bool:
    """Prepare an analysis reference, returning whether the reference is ready."""
    logger = _get_logger(logger)
    if detail is None:
        return False
    if has_default_stimulus_source(detail):
        _set_default_stimulus_runtime(data_struct, detail, runtime_sample_rate, using_config_path, logger)
        return True

    sample_rate = _runtime_sample_rate_value(runtime_sample_rate)
    runtime_detail = copy.deepcopy(detail)
    stimulus_info = _runtime_stimulus_info(runtime_detail, sample_rate)
    method = stimulus_info["stimulus_method"]

    config_dir = os.path.dirname(using_config_path) if using_config_path else None
    base_dirs = [DEFAULT_DIR, config_dir]
    key = required_stimulus_wav_key(runtime_detail)
    if key:
        stimulus_signal, _ = _try_load_existing_wav(
            runtime_detail, sample_rate, base_dirs, logger=logger, keys=(key,)
        )
        if stimulus_signal is None:
            return False
        if key == "load_stimulus_signal_path":
            _sync_waveform_runtime_metadata(stimulus_info, stimulus_signal, sample_rate)
    else:
        stimulus_signal, sample_rate, stimulus_info, method = _generate_stimulus_data_at_rate(
            runtime_detail, stimulus_info, sample_rate, logger=logger
        )

    current_stimulus_info = runtime_detail.get("stimulus_info") or stimulus_info
    _publish_stimulus_runtime(data_struct, stimulus_signal, sample_rate, current_stimulus_info, method)
    return True


def _set_default_stimulus_runtime(data_struct, detail, runtime_sample_rate, using_config_path, logger):
    samples, sample_rate, info, source_path, modified = _resolve_default_stimulus(
        detail, runtime_sample_rate, using_config_path, logger, persist=True,
    )
    method = normalize_stimulus_method(info.get("stimulus_method"))
    info.pop(FREQUENCY_STEPPED_WAV_ERROR_KEY, None)
    if source_path is not None and method == FREQUENCY_STEPPED_METHOD:
        stored_sample_rate = detail["stimulus_info"].get("sample_rate", detail.get("sample_rate"))
        info = _with_default_wav_schedule(info, _waveform_sample_count(samples), sample_rate, stored_sample_rate)
    _publish_stimulus_runtime(data_struct, samples, sample_rate, info, method)
    return modified


def _publish_stimulus_runtime(data_struct, stimulus_signal, sample_rate, current_stimulus_info, method):
    if hasattr(data_struct, "alignment_sample_count"):
        delattr(data_struct, "alignment_sample_count")
    if method == FREQUENCY_STEPPED_METHOD:
        data_struct.stimulus_info = current_stimulus_info
    else:
        data_struct.stimulus_info = dict(current_stimulus_info)
        data_struct.stimulus_info.pop("alignment_sample_count", None)
    data_struct.stimulus_data = stimulus_signal
    data_struct.sample_rate = sample_rate
    if method == FREQUENCY_STEPPED_METHOD:
        try:
            data_struct.alignment_sample_count = int(data_struct.stimulus_info.get("alignment_sample_count"))
        except (TypeError, ValueError, AttributeError):
            pass

