"""Local item/channel selection and rendering of detached result models."""

from ui.i18n import tr
from ui.sequence.record_analysis_dialog import WaveformGroup
from ui.sequence.workbench_status import WorkbenchStatus as Status
from ui.sequence.record_analysis_renderers import (
    RecordAnalysisContent, RecordAnalysisRenderer, render_waveform, update_rms_summary,
)
from ui.sequence.record_analysis_results import build_record_analysis_results


class RecordAnalysisPresenter:
    def __init__(self, dialog, *, waveform_colors=None):
        self.dialog = dialog
        self._waveform_colors = waveform_colors
        self.renderer = RecordAnalysisRenderer()
        self.items = {}
        self.results = {}
        self.selected_key = None
        self.selected_channel = None
        self.disposed = False
        self._status = ('待分析', '')
        self._load_waveform = None
        self._waveform_groups = {}
        self._reading_waveform = False
        self._rms_keys = ()
        self._waveform = None
        self._waveform_error = ''
        dialog.item_selected.connect(self._select_item)
        dialog.channel_selected.connect(self._select_channel)
        dialog.view_closed.connect(self.dispose)
        dialog.destroyed.connect(self._view_destroyed)

    def set_items(self, items):
        if self.disposed:
            return
        items = tuple(items)
        self.items = {item.config_key: item for item in items}
        self.results = self._missing_channel_results()
        self.selected_key = None
        self.selected_channel = None
        self._rms_keys = tuple(item.config_key for item in items if item.analysis_type == 'VIBRATION_RMS'
                               and WaveformGroup.VIBRATION in self._waveform_groups)
        self.dialog.set_analysis_items(item for item in items if item.config_key not in self._rms_keys)
        for group in self._waveform_groups:
            self.dialog.add_waveform_item(group)
        if not items:
            self.show_status(Status.CONDITION_NOT_CONFIGURED)
        elif self.selected_key is None:
            self._render()

    def enable_waveform(self, load, channels):
        self._load_waveform = load
        for group in WaveformGroup:
            indices = tuple(i for i, channel in enumerate(channels) if channel.signal_type == group.value)
            if indices:
                self._waveform_groups[group] = indices
                self.dialog.add_waveform_item(group)
        self.dialog.waveform_retry_requested.connect(self._retry_waveform)

    def _retry_waveform(self):
        if self._waveform_error:
            self._waveform_error = ''
            self._render_waveform()

    def show_waveform(self, waveform, error):
        self._reading_waveform = False
        self._waveform = waveform
        self._waveform_error = error
        if self.selected_key in self._waveform_groups:
            self._render_waveform()

    def _render_waveform(self):
        waveform = self._waveform
        self.dialog.set_retry_available(bool(self._waveform_error), waveform=True,
                                        include_analysis=bool(self._rms_keys) and
                                        self.selected_key is WaveformGroup.VIBRATION)
        if self._waveform_error:
            self.dialog.show_status(Status.WAVEFORM_UNAVAILABLE, self._waveform_error)
        elif waveform is None:
            self.dialog.show_status(Status.LOADING_WAVEFORM)
        else:
            indices = self._waveform_groups[self.selected_key]
            channels = tuple(waveform.channels[i] for i in indices)
            units = {waveform.units[i] for i in indices} if waveform.units else {'幅值'}
            # Physical and relative amplitudes cannot share a vertical axis.
            if len(units) > 1 and self.selected_channel not in indices:
                self.selected_channel = indices[0]
            self.dialog.show_status(f'{waveform.sample_rate} Hz  ·  {len(waveform.times) / waveform.sample_rate:g} s')
            self.dialog.set_channels(channels, self.selected_channel,
                                     allow_all=len(channels) > 1 and len(units) == 1)
            self.dialog.set_content(render_waveform(
                waveform, channels, self.selected_channel, waveform_colors=self._waveform_colors,
            ))
        self._update_rms()
        if waveform is None and not self._waveform_error and not self._reading_waveform:
            self._reading_waveform = True
            self._load_waveform()

    def _update_rms(self):
        if self.selected_key not in (None, WaveformGroup.VIBRATION) or not self._rms_keys:
            return
        if self.dialog.content is None:
            self.dialog.set_content(RecordAnalysisContent())
        update_rms_summary(self.dialog.content, self._rms_keys, self.results, self._status)

    def show_result(self, results):
        """Keep finished items available while other items are being calculated."""
        if not self.disposed:
            self.results.update(results)
            if self.selected_key in results:
                self._render()
            elif any(key in results for key in self._rms_keys):
                self._update_rms()

    def show_status(self, text, detail=''):
        if not self.disposed:
            self.results = self._missing_channel_results()
            self._status = (text, detail)
            if self.selected_key in self._waveform_groups:
                self._update_rms()
            else:
                self._render()

    def _missing_channel_results(self):
        return build_record_analysis_results(
            (item for item in self.items.values() if not item.available_channels), {})

    def _select_item(self, key):
        self.selected_key = key
        self.selected_channel = None
        self._render()

    def _select_channel(self, index):
        self.selected_channel = index
        self._render()

    def _render(self):
        if self.disposed:
            return
        if self.selected_key in self._waveform_groups:
            self._render_waveform()
            return
        if self.selected_key is None and self._waveform_groups and (
                self._rms_keys or self._status[0] == Status.CONDITION_NOT_CONFIGURED):
            # The only analyses are now summaries. Loading samples still requires a click.
            self.dialog.show_status(tr('请选择波形'))
            self._update_rms()
            return
        item = self.items.get(self.selected_key)
        result = self.results.get(self.selected_key)
        if result is None:
            self.dialog.show_status(*self._status)
            return
        parameters = item.parameters
        heatmaps = (result.analysis_type in ('Spec', 'VIBRATION_SPEC')
                    or any(panel.kind == 'heatmap' for ch in result.channels for panel in ch.panels)
                    or (result.analysis_type == 'LOUD' and bool(parameters.get('display', {}).get('heatmaps'))))
        has_graphs = heatmaps or any(ch.panels for ch in result.channels)
        channels = tuple(ch for ch in result.channels
                         if has_graphs and ch.channel_index not in item.missing_channels)
        if self.selected_channel not in {ch.channel_index for ch in channels}:
            self.selected_channel = channels[0].channel_index if channels and heatmaps else None
        self.dialog.set_channels(channels, self.selected_channel,
                                 allow_all=len(channels) > 1 and not heatmaps)
        content = self.renderer.render(result, parameters, channel_index=self.selected_channel)
        judgements = tuple((ch.wav_channel, ch.judgement_text) for ch in result.channels)
        if not judgements:
            judgements = ((None, '未判定'),)
        self.dialog.show_judgements(() if content.judgement_cells else judgements)
        self.dialog.status.setText(tr(result.status))
        # Channel diagnostics belong with their graphics/summary in the scroll area.
        self.dialog.status_detail.clear()
        self.dialog.status_detail.hide()
        self.dialog.set_content(content)

    def _view_destroyed(self, *_):
        # Qt has already destroyed the child graphics; never call back into it.
        self.dialog = None
        self._waveform = self._load_waveform = None
        self.results.clear()
        self.items.clear()
        self.disposed = True

    def dispose(self):
        if self.disposed:
            return
        self.disposed = True
        if self._load_waveform is not None:
            self.dialog.waveform_retry_requested.disconnect(self._retry_waveform)
        self._waveform = self._load_waveform = None
        self.results.clear()
        self.items.clear()
        dialog, self.dialog = self.dialog, None
        dialog.item_selected.disconnect(self._select_item)
        dialog.channel_selected.disconnect(self._select_channel)
        dialog.view_closed.disconnect(self.dispose)
        dialog.destroyed.disconnect(self._view_destroyed)
        dialog.set_content(None)
