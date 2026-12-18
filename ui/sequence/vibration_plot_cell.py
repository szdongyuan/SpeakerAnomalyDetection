"""Condition waveforms sharing one physical unit at a time."""

from PyQt5.QtWidgets import QComboBox

from ui.i18n import tr
from ui.i18n.recording import vibration_error
from ui.sequence.condition_plot_cell import ConditionPlotCell


class VibrationPlotCell(ConditionPlotCell):
    def __init__(self, *args, **kwargs):
        self._waveforms = {}
        super().__init__(*args, **kwargs)
        self.unit_selector = QComboBox(self.header)
        self.unit_selector.setToolTip(tr("选择波形单位"))
        self.header.layout().addWidget(self.unit_selector)
        self.unit_selector.hide()
        self.unit_selector.currentTextChanged.connect(self._render_unit)
        self._render_unit(self.unit_selector.currentText())

    def set_vibration_data(self, condition_id, values, show_rms):
        self._condition_states.pop(condition_id, None)
        self._waveforms[condition_id] = (values, show_rms)
        self._refresh_units()

    def _refresh_units(self, fallback_unit=""):
        previous = self.unit_selector.currentText()
        units = sorted({u for values, _ in self._waveforms.values() for _, u, _ in values}, reverse=True)
        self.unit_selector.blockSignals(True)
        self.unit_selector.clear()
        self.unit_selector.addItems(units)
        if previous in units:
            self.unit_selector.setCurrentText(previous)
        elif fallback_unit in units:
            self.unit_selector.setCurrentText(fallback_unit)
        self.unit_selector.blockSignals(False)
        self.unit_selector.setVisible(len(units) > 1)
        self._render_unit(self.unit_selector.currentText())

    def _render_unit(self, unit):
        plot = self.plot_widget.getPlotItem()
        plot.setLabel("left", text="Amplitude" if unit in ("", "FS") else unit)
        plot.getAxis("left").label.setToolTip(tr("未配置灵敏度") if unit == "V" else "")
        for condition, (values, show_rms) in self._waveforms.items():
            series = [item for item, u, _ in values if u == unit]
            summaries = [dict(wav_channel=item["wav_channel"], channel=item["name"],
                              metrics={"rms": rms, "unit": unit})
                         for item, u, rms in values if u == unit and show_rms]
            status, detail = self._condition_states.get(condition, ("", ""))
            super().set_condition_curve_data(condition, series, summaries=summaries,
                                            status=status, detail=detail)

    def _empty_condition_text(self, key, status):
        if self.conditions[key].warning:
            return self.conditions[key].warning
        text = super()._empty_condition_text(key, status)
        if not text and key in self._waveforms and not self._condition_series.get(key):
            return tr("无此单位的通道")
        return text

    def _channel_summary_text(self, summary):
        rms = summary["metrics"]["rms"]
        if rms is None:
            text = tr("仅显示相对幅值") if summary["metrics"]["unit"] == "FS" else tr("未配置灵敏度")
        else:
            text = tr("RMS（去直流） {rms:.4g} m/s²").format(rms=rms)
        return f'{summary["channel"]} · {text}'

    def _overall_spl_values(self, key):
        for summary in self._visible_channels_data(self._condition_summaries.get(key, ())):
            yield None, self._channel_summary_text(summary)

    def _clear_condition_data(self, condition_id):
        self._waveforms.pop(condition_id, None)
        super()._clear_condition_data(condition_id)

    def set_condition_state(self, condition_id, status, detail="", *, clear=False):
        if status == "波形不可用":
            detail = vibration_error(detail)
        super().set_condition_state(condition_id, status, detail, clear=clear)
        if clear:
            self._refresh_units()

    def clear_plot(self):
        self._waveforms.clear()
        super().clear_plot()
        self._refresh_units()

    def copy_results_to(self, target):
        target._waveforms = dict(self._waveforms)
        target._condition_states = dict(self._condition_states)
        target._condition_series.clear()
        target._condition_summaries.clear()
        target._refresh_units(fallback_unit=self.unit_selector.currentText())
        target._redraw_preserving_view()
