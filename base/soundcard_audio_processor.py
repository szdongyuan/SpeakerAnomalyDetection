from threading import Event

import numpy as np
from scipy.signal import correlate

from base.log_manager import LogManager
from base.pre_processing.alignment_processing import AlignmentProcessing
from base.save_data import save_audio_simple, save_audio_with_calibration_metadata
from base.sound_device_manager import sd
from base.wasapi import measurement_settings
from base.wav_calibration_metadata import normalize_wav_calibration_metadata
from consts import error_code
from consts.audio_consts import normalize_float_bit_depth, bit_depth_to_dtype


PA_INVALID_SAMPLE_RATE = -9997


def alignment_reference_from_stimulus(stimulus_dict):
    data = np.asarray(stimulus_dict.get("data", []))
    count = stimulus_dict.get("alignment_sample_count")
    if count is None:
        return data
    try:
        count = int(count)
    except (TypeError, ValueError):
        return data
    if count <= 0 or count > data.shape[0]:
        return data
    return data[:count]


def bounded_aligned_recording_slice(recorded_signal, start_frame, sample_count):
    recorded_signal = np.asarray(recorded_signal)
    sample_count = int(sample_count)
    if sample_count <= 0:
        return recorded_signal[:0]

    try:
        start_frame = int(start_frame)
    except (TypeError, ValueError):
        start_frame = 0

    start_frame = max(0, min(start_frame, recorded_signal.shape[0]))
    end_frame = min(start_frame + sample_count, recorded_signal.shape[0])
    copied_count = max(0, end_frame - start_frame)
    aligned_data = np.zeros(sample_count, dtype=recorded_signal.dtype)
    if copied_count:
        aligned_data[:copied_count] = recorded_signal[start_frame:end_frame]
    return aligned_data


def project_calibration_metadata_to_mono_wav(metadata):
    normalized = normalize_wav_calibration_metadata(metadata)
    if normalized is None:
        return metadata

    channels = normalized["recorded_channels"]
    if len(channels) == 1 and channels[0]["wav_channel_index"] == 0:
        return metadata

    retained_channel = dict(channels[0])
    retained_channel["wav_channel_index"] = 0
    return {"recorded_channels": [retained_channel]}


class SoundcardAudioProcessor(object):

    def __init__(self):
        self.logger = LogManager.set_log_handler("soundcard_core")

    @staticmethod
    def _coerce_nonnegative_frames(value, default=0):
        if isinstance(value, bool):
            return default
        try:
            frames = int(value)
        except (TypeError, ValueError):
            return default
        return frames if frames >= 0 else default

    @staticmethod
    def _device_index(device):
        if isinstance(device, dict):
            return int(device["index"])
        return device

    @classmethod
    def _resolve_blocking_input_channels(cls, input_index, input_channels, default_channels=1):
        info = sd.query_devices(input_index, kind="input")
        maximum = info.get("max_input_channels")
        if (isinstance(maximum, (bool, np.bool_))
                or not isinstance(maximum, (int, np.integer)) or maximum <= 0):
            raise ValueError(f"Input device {input_index!r} has invalid max_input_channels: {maximum!r}")
        maximum = int(maximum)
        if input_channels is None:
            selected = []
        elif isinstance(input_channels, (int, np.integer)):
            selected = [input_channels]
        else:
            try:
                selected = list(input_channels)
            except TypeError as error:
                raise ValueError(
                    f"Invalid input_channels for device {input_index!r}: {input_channels!r}"
                ) from error
        for channel in selected:
            if (isinstance(channel, (bool, np.bool_))
                    or not isinstance(channel, (int, np.integer))
                    or not 0 <= channel < maximum):
                raise ValueError(
                    f"Input device {input_index!r}: channel {channel!r} outside integer range 0..{maximum - 1}"
                )
        if not selected:
            if (isinstance(default_channels, (bool, np.bool_))
                    or not isinstance(default_channels, (int, np.integer))
                    or not 1 <= default_channels <= maximum):
                raise ValueError(
                    f"Input device {input_index!r}: retained count {default_channels!r} "
                    f"outside integer range 1..{maximum}"
                )
            selected = list(range(int(default_channels)))
        return maximum, [int(channel) for channel in selected], info

    @staticmethod
    def _sample_rate_values(params):
        values = {}
        for key in ("sr", "sample_rate"):
            if key not in params or params.get(key) in (None, ""):
                continue
            value = params.get(key)
            if isinstance(value, bool):
                return None, f"{key} sample rate is invalid."
            try:
                sample_rate = int(value)
            except (TypeError, ValueError, OverflowError):
                return None, f"{key} sample rate is invalid."
            try:
                if not isinstance(value, str) and float(value) != float(sample_rate):
                    return None, f"{key} sample rate is invalid."
            except (TypeError, ValueError, OverflowError):
                return None, f"{key} sample rate is invalid."
            if sample_rate <= 0:
                return None, f"{key} sample rate is invalid."
            values[key] = sample_rate
        return values, ""

    @classmethod
    def _resolve_record_sample_rate(cls, record_dict):
        record_values, record_error = cls._sample_rate_values(record_dict)
        if record_error:
            return None, error_code.INVALID_RECORD, f"Record sample rate invalid: {record_error}"
        if not record_values:
            return None, error_code.INVALID_RECORD, "Record sample rate is missing."
        if len(set(record_values.values())) != 1:
            return None, error_code.INVALID_RECORD, "Record sample rate values do not match."
        return next(iter(record_values.values())), error_code.OK, ""

    @classmethod
    def _resolve_playrec_sample_rate(cls, record_dict, stimulus_dict):
        stimulus_values, stimulus_error = cls._sample_rate_values(stimulus_dict)
        if stimulus_error:
            return None, error_code.INVALID_PLAY, f"Stimulus sample rate invalid: {stimulus_error}"
        if not stimulus_values:
            return None, error_code.INVALID_PLAY, "Stimulus sample rate is missing."
        if len(set(stimulus_values.values())) != 1:
            return None, error_code.INVALID_PLAY, "Stimulus sample rate values do not match."
        record_sample_rate, record_code, record_msg = cls._resolve_record_sample_rate(record_dict)
        if record_code != error_code.OK:
            return None, record_code, record_msg
        stimulus_sample_rate = next(iter(stimulus_values.values()))
        if stimulus_sample_rate != record_sample_rate:
            return (
                None,
                error_code.INVALID_PLAY,
                "Stimulus and record sample rates do not match.",
            )
        return stimulus_sample_rate, error_code.OK, ""

    @classmethod
    def _playrec_device_selector(cls, record_dict):
        input_device = record_dict.get("input_device") or record_dict.get("device")
        output_device = record_dict.get("output_device")
        input_index = cls._device_index(input_device)
        output_index = cls._device_index(output_device)

        if input_index is not None and output_index is not None:
            if input_index == output_index:
                return input_index
            return input_index, output_index
        if input_index is not None:
            return input_index, None
        if output_index is not None:
            return None, output_index
        return None

    def sd_play_rec(self, record_dict, stimulus_dict, recording_path, calibration_metadata=None):
        sr, validation_code, validation_msg = self._resolve_playrec_sample_rate(record_dict, stimulus_dict)
        if validation_code != error_code.OK:
            return validation_code, validation_msg
        bit_depth = normalize_float_bit_depth(record_dict.get("bit_depth", 32))
        dtype = bit_depth_to_dtype(bit_depth)

        data = np.asarray(stimulus_dict.get("data")) * stimulus_dict.get("amplitude")
        alignment_reference = alignment_reference_from_stimulus(
            {
                "data": data,
                "alignment_sample_count": stimulus_dict.get("alignment_sample_count"),
            }
        )
        prepare_frames = self._coerce_nonnegative_frames(record_dict.get("prepare_frames", 1000), 1000)
        prolong_frames = self._coerce_nonnegative_frames(record_dict.get("prolong_frames", 10000), 10000)
        delay_frames = self._coerce_nonnegative_frames(record_dict.get("recording_start_delay_frames", 0), 0)
        prolong_data = np.concatenate(
            [
                np.zeros(delay_frames + prepare_frames, dtype=data.dtype),
                data,
                np.zeros(prolong_frames, dtype=data.dtype),
            ]
        )
        device = self._playrec_device_selector(record_dict)
        input_index = device[0] if isinstance(device, tuple) else device
        record_channels, selected_channels, input_device = self._resolve_blocking_input_channels(
            input_index, record_dict.get("input_channels")
        )
        with measurement_settings(sr, input_device, record_dict.get("output_device"), duplex=True) as options:
            if device is not None:
                options["device"] = device
            rec_data = sd.playrec(
                prolong_data, samplerate=sr, channels=record_channels, blocking=True, dtype=dtype, **options
            )
        rec_data = np.asarray(rec_data)
        if rec_data.ndim > 1:
            rec_data = rec_data[:, selected_channels[0]]
        if delay_frames > 0:
            rec_data = rec_data[delay_frames:]
        align_frames = self.calculate_alignment(alignment_reference, rec_data)
        aligned_data = bounded_aligned_recording_slice(rec_data, align_frames, len(alignment_reference))
        self.logger.info(
            f"Duplex capture completed: device={device}, rate={sr} Hz, "
            f"frames_after_delay={len(rec_data)}, alignment={align_frames}"
        )
        if isinstance(align_frames, (int, np.integer)):
            padding = len(aligned_data) - max(0, len(rec_data) - max(0, int(align_frames)))
            if padding > 0:
                self.logger.warning(f"Aligned recording required {padding} trailing zero frames; check signal level.")
        metadata = calibration_metadata if calibration_metadata is not None else record_dict.get("wav_calibration_metadata")
        metadata = project_calibration_metadata_to_mono_wav(metadata)
        if metadata:
            save_kwargs = {"logger": self.logger}
            if bit_depth != 32:
                save_kwargs["bit_depth"] = bit_depth
            save_audio_with_calibration_metadata(recording_path, aligned_data, sr, metadata, **save_kwargs)
        elif bit_depth == 32 and "bit_depth" not in record_dict:
            save_audio_simple(recording_path, aligned_data, sr)
        else:
            save_audio_simple(recording_path, aligned_data, sr, bit_depth=bit_depth)
        return error_code.OK, aligned_data

    @staticmethod
    def sd_play(stimulus_params):
        try:
            blocking = stimulus_params.get("blocking", True)
            drain_output = stimulus_params.get("drain_output", False)
            if drain_output and not blocking:
                raise ValueError("drain_output requires blocking playback")
            data = stimulus_params.get("data") * stimulus_params.get("amplitude")
            output_channels = stimulus_params.get("output_channels")
            if isinstance(output_channels, int) and not isinstance(output_channels, bool) and output_channels >= 2:
                data = np.asarray(data)
                if data.ndim == 1 or (data.ndim == 2 and data.shape[1] == 1):
                    data = np.tile(data.reshape(-1, 1), (1, output_channels))
            sr = stimulus_params.get("sr")
            device = stimulus_params.get("device", None)
            if drain_output:
                SoundcardAudioProcessor._play_with_output_drain(
                    data, sr, device,
                    preview_cancel=stimulus_params.get("preview_cancel"),
                    on_preview_conversion=stimulus_params.get("on_preview_conversion"),
                )
            else:
                sd.play(data, samplerate=sr, device=device, blocking=blocking)
            return error_code.OK, "play successfully"
        except Exception as e:
            err_msg = "Failed to play audio. [%s]" % str(e)[:300]
            return error_code.INVALID_PLAY, err_msg

    @staticmethod
    def _play_with_output_drain(data, sample_rate, device, *, preview_cancel=None, on_preview_conversion=None):
        data = np.asarray(data)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        elif data.ndim != 2:
            raise ValueError("Audio data must be one- or two-dimensional")
        if data.shape[0] == 0:
            return
        if data.dtype == np.float64:
            data = data.astype(np.float32)

        done = Event()
        position = 0
        callback_error = None
        silence = 128 if data.dtype == np.uint8 else 0

        def callback(outdata, frames, time_info, status):
            nonlocal position, callback_error
            try:
                outdata.fill(silence)
                count = min(frames, len(data) - position)
                outdata[:count] = data[position:position + count]
                position += count
            except Exception as error:
                # Callback exceptions cannot propagate to the waiting caller.
                callback_error = error
                done.set()
                raise sd.CallbackAbort from error
            if position == len(data):
                raise sd.CallbackStop

        sd.stop()
        settings = dict(
            samplerate=sample_rate, device=device, channels=data.shape[1],
            dtype=data.dtype, callback=callback, finished_callback=done.set,
        )
        converted = False
        try:
            stream = sd.OutputStream(**settings)
        except sd.PortAudioError as exc:
            # Only preview may opt into WASAPI shared-mode conversion. Never replay a started stream.
            if on_preview_conversion is None or PA_INVALID_SAMPLE_RATE not in exc.args or device is None:
                raise
            host = sd.query_hostapis(sd.query_devices(device)["hostapi"])
            if host["name"] != "Windows WASAPI":
                raise
            stream = sd.OutputStream(**settings, extra_settings=sd.WasapiSettings(auto_convert=True))
            converted = True
        try:
            if converted:
                on_preview_conversion()
            if preview_cancel is not None and preview_cancel.is_set():
                return
            stream.start()
            if preview_cancel is None:
                done.wait()
            else:
                while not done.wait(0.05):
                    if preview_cancel.is_set():
                        stream.abort()
                        return
            if callback_error is not None:
                raise callback_error
        finally:
            stream.close()

    @staticmethod
    def sd_rec(recorded_dict):
        num_frames = SoundcardAudioProcessor._coerce_nonnegative_frames(recorded_dict.get("num_frames", 441000), 441000)
        sample_rate, validation_code, validation_msg = SoundcardAudioProcessor._resolve_record_sample_rate(
            recorded_dict
        )
        if validation_code != error_code.OK:
            return validation_code, validation_msg
        dtype = bit_depth_to_dtype(recorded_dict.get("bit_depth", 32))
        channels = recorded_dict.get("channels", 1)
        blocking = recorded_dict.get("blocking", True)
        prolong_frames = SoundcardAudioProcessor._coerce_nonnegative_frames(recorded_dict.get("prolong_frames", 0), 0)
        delay_frames = SoundcardAudioProcessor._coerce_nonnegative_frames(
            recorded_dict.get("recording_start_delay_frames", 0), 0
        )
        device = recorded_dict.get("device") or recorded_dict.get("input_device")
        device = SoundcardAudioProcessor._device_index(device)
        record_channels, selected_channels, input_device = SoundcardAudioProcessor._resolve_blocking_input_channels(
            device, recorded_dict.get("input_channels"), default_channels=channels
        )
        with measurement_settings(sample_rate, input_device) as options:
            recorded_data = sd.rec(
                frames=num_frames + delay_frames,
                samplerate=sample_rate,
                channels=record_channels,
                device=device,
                blocking=blocking,
                dtype=dtype,
                **options,
            )
        recorded_data = np.asarray(recorded_data)
        trim_frames = delay_frames + prolong_frames
        if trim_frames > 0:
            recorded_data = recorded_data[trim_frames:, ...]

        if recorded_data.ndim == 1:
            return error_code.OK, recorded_data

        if selected_channels == [0]:
            recorded_data = recorded_data[:, 0]
        elif selected_channels == list(range(len(selected_channels))):
            # Keep prefix retention live while a nonblocking capture fills the buffer.
            recorded_data = recorded_data[:, :len(selected_channels)]
        else:
            recorded_data = recorded_data[:, selected_channels]

        return error_code.OK, recorded_data

    @staticmethod
    def gcc_phat(stimulus_signal, recorded_signal):
        return AlignmentProcessing.gcc_phat(stimulus_signal, recorded_signal)

    @staticmethod
    def calculate_alignment(stimulus_signal, recorded_signal):
        """
        使用GCC-PHAT对齐两个信号。

        Args:
            stimulus_signal (np.ndarray): 激励信号。
            recorded_signal (np.ndarray): 录音信号。
        Returns:
            int: 计算出的对齐帧数（延迟）。
        """
        if len(stimulus_signal) == 0 or len(recorded_signal) == 0:
            return 1
        if len(stimulus_signal) < 12:
            corr_func = correlate(recorded_signal, stimulus_signal, mode="full")
            return int(np.argmax(corr_func) - len(stimulus_signal) + 1)
        return AlignmentProcessing.estimate_delay(stimulus_signal, recorded_signal)
