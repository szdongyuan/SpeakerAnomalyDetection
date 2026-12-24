import copy
import json
import os
import logging
from types import SimpleNamespace

import numpy as np

from base.pre_processing.swept_sine_chirps import StimulusSignal
from base.stimulus_signal.frequency_stepped import (
    generate_frequency_stepped,
    resolve_frequency_stepped_schedule,
)
from base.stimulus_signal.methods import normalize_stimulus_method
from base.load_audio import load_audio_preserve_rate, load_audio_simple
from base.log_manager import LogManager
from consts.frequency_stepped_consts import (
    FREQUENCY_STEPPED_CANONICAL_METADATA_KEYS,
    FREQUENCY_STEPPED_GENERATOR_KEYS,
    FREQUENCY_STEPPED_LABEL,
    FREQUENCY_STEPPED_METHOD,
    SUPPORTED_STIMULUS_METHODS,
)
from consts.running_consts import DEFAULT_DIR


def _get_logger(logger=None):
    if logger is not None:
        return logger
    try:
        return LogManager.set_log_handler("core")
    except Exception:
        logging.basicConfig(level=logging.INFO)
        return logging.getLogger("core")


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
    """Return the selected manual WAV key, if any."""
    info = detail.get("stimulus_info") or {}
    custom = isinstance(info, dict) and info.get("use_custom_stimulus") is True
    if not custom and detail.get("load_stimulus_signal_path"):
        return "load_stimulus_signal_path"
    return None


def runtime_stimulus_definition(detail):
    """Compare the selected source and known fields used to prepare its samples."""
    detail = detail or {}
    info = detail.get("stimulus_info")
    if not isinstance(info, dict):
        info = {}
    method = normalize_stimulus_method(info.get("stimulus_method", ""))
    wav_key = required_stimulus_wav_key(detail)
    path = detail[wav_key] if wav_key else None

    if method == FREQUENCY_STEPPED_METHOD:
        keys = tuple(key for key in FREQUENCY_STEPPED_GENERATOR_KEYS if key != "sample_rate")
    elif path:
        # The loaded waveform sets the duration. Keep the authored analysis inputs.
        keys = ("stimulus_type", "repeat_times", "start_freq", "stop_freq", "num_steps")
    elif method == "noise":
        keys = ("stimulus_type", "total_time", "repeat_times")
    else:
        keys = ("stimulus_type", "total_time", "repeat_times", "start_freq", "stop_freq")
        if method == "step":
            keys += ("num_steps",)
    # JSON distinguishes integer, float and boolean inputs the generators treat differently.
    return json.dumps([path, method, {key: info[key] for key in keys if key in info}], sort_keys=True)


class QueueStimulusCache:
    """A single generated waveform and its derived metadata for a queue item."""

    def __init__(self, *, reuse=None):
        self._reuse = reuse
        self.clear()

    def clear(self):
        self._key = None
        self._prepared = None

    def retain_definition(self, detail):
        if self._key is not None and self._key[2] != runtime_stimulus_definition(detail):
            self.clear()

    @staticmethod
    def _key_for(detail, queue_path, rate):
        path = os.path.normcase(os.path.abspath(queue_path)) if queue_path else None
        return path, rate, runtime_stimulus_definition(detail)

    def adopt_prepared(self, draft, detail, queue_path, rate):
        """Promote a successful draft only if it matches the saved acquisition."""
        if draft is not None and draft._key == self._key_for(detail, queue_path, rate):
            self._key, self._prepared = draft._key, draft._prepared

    def prepare(self, target, detail, queue_path, runtime_sample_rate, logger):
        if detail is None or required_stimulus_wav_key(detail):
            self.clear()
            return _prepare_runtime_stimulus(target, detail, queue_path, runtime_sample_rate, logger)

        rate = _runtime_sample_rate_value(runtime_sample_rate)
        key = self._key_for(detail, queue_path, rate)
        if self._key == key:
            prepared = self._prepared
        elif self._reuse is not None and self._reuse._key == key:
            prepared = self._reuse._prepared
        else:
            self.clear()
            prepared = SimpleNamespace()
            if not _prepare_runtime_stimulus(prepared, detail, queue_path, rate, logger):
                return False
            if prepared.sample_rate != rate:
                raise ValueError(f"Generated stimulus sampling rate {prepared.sample_rate} does not match {rate}")
            metadata = prepared.stimulus_info
            keys = {"stimulus_method"}
            if metadata["stimulus_method"] == FREQUENCY_STEPPED_METHOD:
                keys = FREQUENCY_STEPPED_CANONICAL_METADATA_KEYS | {"resolution"}
            prepared.stimulus_info = {key: value for key, value in metadata.items() if key in keys}
            self._key, self._prepared = key, prepared

        samples = prepared.stimulus_data
        info = copy.deepcopy(detail["stimulus_info"])
        info.update(copy.deepcopy(prepared.stimulus_info))
        alignment = getattr(prepared, "alignment_sample_count", None)
        if info["stimulus_method"] == FREQUENCY_STEPPED_METHOD:
            info.setdefault("stimulus_label", FREQUENCY_STEPPED_LABEL)
        else:
            _sync_waveform_runtime_metadata(info, samples, rate)
            info.pop("alignment_sample_count", None)
        _publish_runtime_stimulus(target, samples, rate, info, alignment)
        return True


def resolve_stimulus_wav_path(raw_path, config_path=None):
    if not raw_path:
        return None
    config_dir = os.path.dirname(config_path) if config_path else None
    candidates = _iter_candidate_paths(raw_path, [DEFAULT_DIR, config_dir])
    return next((path for path in candidates if os.path.isfile(path)), candidates[0])


def load_selected_stimulus_wav(detail, sample_rate, config_path=None, logger=None, *,
                               read_resampled=None, read_native=None, data_dir=None):
    """Decode the selected WAV using the data-directory and queue-directory search order."""
    config_dir = os.path.dirname(config_path) if config_path else None
    return _try_load_existing_wav(
        detail, sample_rate, [DEFAULT_DIR if data_dir is None else data_dir, config_dir], logger=logger,
        read_resampled=read_resampled, read_native=read_native,
    )


def _try_load_existing_wav(detail, sample_rate, base_dirs, logger=None, *, read_resampled=None, read_native=None):
    key = required_stimulus_wav_key(detail)
    if key is None:
        return None, None, None
    logger = _get_logger(logger)
    read_resampled = read_resampled or load_audio_simple
    read_native = read_native or load_audio_preserve_rate
    for path in _iter_candidate_paths(detail[key], base_dirs):
        if not os.path.exists(path):
            continue
        try:
            if sample_rate is None:
                samples, rate = read_native(path)
            else:
                samples, _ = read_resampled(path, sample_rate)
                rate = sample_rate
            if samples is not None and _waveform_sample_count(samples) and np.all(np.isfinite(samples)):
                return samples, path, rate
            logger.warning(f"Invalid stimulus WAV samples at {path}")
        except Exception as exc:
            logger.warning(f"Failed to load stimulus wav at {path}: {exc}")
    return None, None, None


def _waveform_sample_count(stimulus_signal) -> int:
    signal = np.asarray(stimulus_signal)
    if signal.ndim == 0:
        return 0
    return int(signal.shape[0])


def _sync_waveform_runtime_metadata(stimulus_info: dict, stimulus_signal, sample_rate: int) -> None:
    sample_count = _waveform_sample_count(stimulus_signal)
    stimulus_info["sample_rate"] = int(sample_rate)
    stimulus_info["total_time"] = float(sample_count) / float(sample_rate)
    stimulus_info["playback_sample_count"] = sample_count
    for key in ("sample_count", "num_samples"):
        if key in stimulus_info:
            stimulus_info[key] = sample_count


def _manual_wav_runtime_info(stimulus_info, samples, rate):
    info = copy.deepcopy(stimulus_info)
    method = normalize_stimulus_method(info.get("stimulus_method", "chirp"))
    if method == FREQUENCY_STEPPED_METHOD:
        try:
            schedule = resolve_frequency_stepped_schedule(info, rate).metadata
        except (TypeError, ValueError, OverflowError):
            schedule = {}
        if schedule.get("playback_sample_count") == _waveform_sample_count(samples):
            info.update(schedule)
        else:
            for key in FREQUENCY_STEPPED_CANONICAL_METADATA_KEYS.difference(FREQUENCY_STEPPED_GENERATOR_KEYS):
                info.pop(key, None)
            method = "external_wav"
    elif method not in SUPPORTED_STIMULUS_METHODS:
        method = "external_wav"
    info.update(stimulus_method=method, use_custom_stimulus=False)
    return info, method


def _require_supported_stimulus_method(method):
    if method not in SUPPORTED_STIMULUS_METHODS:
        raise ValueError(f"Unsupported stimulus_method: {method}")


def _runtime_sample_rate_value(runtime_sample_rate) -> int:
    if isinstance(runtime_sample_rate, (bool, np.bool_)):
        raise ValueError("runtime_sample_rate must be a positive integer")
    try:
        sample_rate = int(runtime_sample_rate)
    except (TypeError, ValueError):
        raise ValueError("runtime_sample_rate must be a positive integer") from None
    try:
        if float(runtime_sample_rate) != sample_rate:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError("runtime_sample_rate must be a positive integer") from None
    if sample_rate <= 0:
        raise ValueError("runtime_sample_rate must be a positive integer")
    return sample_rate


def _runtime_stimulus_info(detail: dict, runtime_sample_rate: int) -> dict:
    stimulus_info = dict((detail or {}).get("stimulus_info") or {})
    if not stimulus_info.get("stimulus_method"):
        raise ValueError("Missing stimulus parameters")
    method = normalize_stimulus_method(stimulus_info["stimulus_method"])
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


def _prepare_runtime_stimulus(data_struct, detail, using_config_path, runtime_sample_rate, logger):
    if detail is None:
        return False

    key = required_stimulus_wav_key(detail)
    if key:
        rate = _runtime_sample_rate_value(runtime_sample_rate)
        samples, _, _ = load_selected_stimulus_wav(detail, rate, using_config_path, logger)
        if samples is None:
            return False
        info, method = _manual_wav_runtime_info(detail.get("stimulus_info") or {}, samples, rate)
    else:
        runtime_detail = {"stimulus_info": copy.deepcopy(detail.get("stimulus_info"))}
        samples, rate, info, method = _generate_stimulus_data(runtime_detail, runtime_sample_rate, logger=logger)

    if key or method != FREQUENCY_STEPPED_METHOD:
        _sync_waveform_runtime_metadata(info, samples, rate)

    alignment = None
    if method == FREQUENCY_STEPPED_METHOD:
        alignment = info.get("alignment_sample_count")
    else:
        info.pop("alignment_sample_count", None)

    _publish_runtime_stimulus(data_struct, samples, rate, info, alignment)
    return True


def _publish_runtime_stimulus(data_struct, samples, rate, info, alignment):
    if alignment is not None:
        data_struct.alignment_sample_count = alignment
    elif hasattr(data_struct, "alignment_sample_count"):
        del data_struct.alignment_sample_count
    data_struct.stimulus_data = samples
    data_struct.stimulus_info = info
    data_struct.sample_rate = rate


def set_data_struct_stimulus_signal(
    data_struct,
    detail,
    using_config_path: str = None,
    *,
    runtime_sample_rate: int,
    logger=None,
    cache=None,
) -> bool:
    """Prepare playback or a golden capture. The return value reports configuration changes."""
    if detail is not None and not set_data_struct_analysis_reference_signal(
        data_struct, detail, using_config_path, runtime_sample_rate=runtime_sample_rate, logger=logger, cache=cache,
    ):
        raise ValueError(f"Cannot load stimulus WAV: {detail['load_stimulus_signal_path']}")
    return False


def set_data_struct_analysis_reference_signal(
    data_struct,
    detail,
    using_config_path: str = None,
    *,
    runtime_sample_rate: int,
    logger=None,
    cache=None,
) -> bool:
    if cache is not None:
        return cache.prepare(data_struct, detail, using_config_path, runtime_sample_rate, logger)
    return _prepare_runtime_stimulus(data_struct, detail, using_config_path, runtime_sample_rate, logger)
