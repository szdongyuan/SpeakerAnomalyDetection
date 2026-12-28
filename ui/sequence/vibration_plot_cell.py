"""Plot acceleration without mixing uncalibrated voltages into the shared axis."""

from base.analysis_curve_style import WAV_CHANNEL_COLORS
from ui.i18n import tr
from ui.i18n.recording import vibration_error
from ui.sequence.condition_plot_cell import ConditionPlotCell
from ui.sequence.workbench_status import WorkbenchStatus as Status


class VibrationPlotCell(ConditionPlotCell):
    def __init__(self, *args, **kwargs):
        self._waveforms = {}
        self._rms = {}
        super().__init__(*args, **kwargs)
        self._curve_colors = WAV_CHANNEL_COLORS
        self._update_waveform_series()

    def set_vibration_data(self, condition_id, values):
        missing = [item["name"] for item, unit, _ in values if unit == "V"]
        detail = ", ".join(missing) + " · " + tr("未配置灵敏度") if missing else ""
        self._condition_states[condition_id] = ("", detail)
        self._waveforms[condition_id] = values
        self._update_waveform_series()
        self._redraw_preserving_view()
        self.results_changed.emit()

    def set_vibration_rms(self, condition_id, results):
        # Analysis and waveform loading finish independently.
        self._rms[condition_id] = dict(results)
        series = self._condition_series.get(condition_id)
        if series:
            self._condition_summaries[condition_id] = self._summaries(condition_id, series)
            self._position_labels()
            self.results_changed.emit()

    def _summaries(self, condition, series):
        values = self._waveforms[condition]
        labels = self._rms.get(condition, {})
        plotted = {item["wav_channel"] for item in series}
        summaries = []
        for item, unit, _ in values:
            number = item["wav_channel"]
            if number not in plotted:
                continue
            if unit == "FS":
                summaries.append(dict(wav_channel=number, channel=item["name"], label=None))
            elif unit == "m/s²" and number in labels:
                summaries.append(dict(wav_channel=number, channel=item["name"], label=labels[number]))
        return summaries

    def _update_waveform_series(self):
        """Resolve the shared unit for every condition before redrawing or notifying the detail view."""
        # Only ordinary sound cards without a voltage scale use relative amplitude.
        calibrated = any(unit == "m/s²" for values in self._waveforms.values() for _, unit, _ in values)
        unit = "m/s²" if calibrated else "FS"
        self.plot_widget.getPlotItem().setLabel("left", text="m/s²" if calibrated else "Amplitude")
        for condition, values in self._waveforms.items():
            series = [item for item, u, _ in values if u == unit]
            summaries = self._summaries(condition, series)
            status, detail = self._condition_states.get(condition, ("", ""))
            self._store_condition_curve_data(condition, series, summaries=summaries,
                                             status=status, detail=detail)

    def _empty_condition_text(self, key, status):
        if self.conditions[key].warning:
            return self.conditions[key].warning
        text = super()._empty_condition_text(key, status)
        if not text and key in self._waveforms and not self._has_condition_data(key):
            values = self._waveforms[key]
            if any(unit == "V" for _, unit, _ in values):
                return tr("未配置灵敏度")
            return tr("缺少振动通道满量程峰值电压")
        return text

    def _channel_summary_text(self, summary):
        label = summary["label"]
        text = f"{label[0]} · {label[1]}" if label else tr("仅显示相对幅值")
        return f'{summary["channel"]} · {text}'

    def _overall_spl_values(self, key):
        for summary in self._visible_channels_data(self._condition_summaries.get(key, ())):
            if summary["label"] is None:
                yield None, self._channel_summary_text(summary)
            else:
                prefix = f'CH{summary["wav_channel"]} ' if len(self.conditions[key].channels) > 1 else ''
                yield None, f'{prefix}RMS {summary["label"][1]}'

    def _clear_condition_data(self, condition_id):
        self._waveforms.pop(condition_id, None)
        self._rms.pop(condition_id, None)
        super()._clear_condition_data(condition_id)
        self._update_waveform_series()

    def set_condition_state(self, condition_id, status, detail="", *, clear=False):
        if status == "波形不可用":
            detail = vibration_error(detail)
        elif status == Status.ROUND_ABORTED:
            # Keep the recorded trace, but discard measurements along with the table.
            self._rms.pop(condition_id, None)
            series = self._condition_series.get(condition_id)
            if series:
                self._condition_summaries[condition_id] = self._summaries(condition_id, series)
        super().set_condition_state(condition_id, status, detail, clear=clear)

    def clear_plot(self):
        self._waveforms.clear()
        self._rms.clear()
        self._update_waveform_series()
        super().clear_plot()

    def copy_results_to(self, target):
        target._waveforms = dict(self._waveforms)
        target._rms = dict(self._rms)
        target._condition_states = dict(self._condition_states)
        target._condition_series.clear()
        target._condition_summaries.clear()
        target._update_waveform_series()
        target._redraw_preserving_view()
