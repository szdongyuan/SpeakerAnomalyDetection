"""Polarity analysis display and fail-closed production result adapter."""

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import QWidget, QVBoxLayout

from base.language_manager import translate
from base.core_algorithm.polarity import compare_polarity, indeterminate
from base.data_struct.data_deal_struct import DataDealStruct
from base.polarity_messages import STATUS_LABELS, reason_text
from base.polarity_reference import load_reference
from consts.running_consts import DEFAULT_DIR
from ui.custom_ui_widget.widgets import Label
from ui.industrial_theme import style_result_axes, style_result_window
from ui.result_readout import ResultReadout


class PolarityAnalysisWindow(QWidget):
    def __init__(self, title_name):
        super().__init__()
        self.title_name = title_name
        self.data_struct = DataDealStruct()
        self.analysis_config = {}
        self.polarity_setup_cache = None
        self.result = None
        self.setWindowTitle(title_name)
        layout = QVBoxLayout(self)
        self.status_label = Label("")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.plot = pg.PlotWidget()
        self.plot.setBackground("white")
        ResultReadout.attach(self.plot, curve_index=1)
        self.plot.addLegend()
        self.plot.setLabel("bottom", translate("时间"), units="s")
        layout.addWidget(self.plot)
        style_result_axes(self.plot)
        style_result_window(self)

    def calculate_polarity(self):
        self.plot.clear()
        self.result = indeterminate("reference_error")
        try:
            reference_path = Path(self.analysis_config.get("golden_sample_result_path") or "")
            if not reference_path.is_absolute():
                reference_path = Path(DEFAULT_DIR) / reference_path
            channel = int(self.analysis_config.get("polarity_input_channel", 0))
            golden, metadata = load_reference(reference_path, self.data_struct.stimulus_data,
                                              self.data_struct.sample_rate, channel)
            measured = np.asarray(self.data_struct.store_wave_data).reshape(-1)
            prepared = None
            if self.polarity_setup_cache is not None:
                prepared = self.polarity_setup_cache.get_prepared(
                    reference_path, metadata, self.data_struct.sample_rate, channel, self.analysis_config
                )
            if prepared is None:
                self.result = compare_polarity(golden, measured, self.data_struct.sample_rate, self.analysis_config)
            else:
                self.result = prepared.compare(measured)
            self.result["reference_sha256"] = metadata["waveform_sha256"]
            # Downsample only the preview; preserve both signs and original levels.
            step = max(1, len(golden) // 5000)
            time = np.arange(len(golden))[::step] / self.data_struct.sample_rate
            self.plot.plot(time, golden[::step], pen=pg.mkPen("#2274a5"), name=translate("黄金波形"))
            offset = (self.result.get("delay_ms") or 0) / 1000
            self.plot.plot(np.arange(len(measured))[::step] / self.data_struct.sample_rate - offset,
                           measured[::step], pen=pg.mkPen("#d95f02"), name=translate("待测波形"))
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError) as error:
            reason = "invalid_parameters" if isinstance(error, OverflowError) else str(error)
            self.result = indeterminate(reason if reason in ("invalid_parameters", "invalid_reference",
                "reference_mismatch", "stimulus_mismatch", "reference_changed") else "reference_error")
        status = translate(STATUS_LABELS[self.result["status"]])
        rho = self.result["correlation"]
        detail = translate(reason_text(self.result["reason"])) if self.result["reason"] else ""
        text = f"{status} | {'OK' if self.result['passed'] else 'NG'}"
        if rho is not None:
            text += f" | ρ = {rho:.4f} | {self.result['delay_ms']:.3f} ms"
        if detail:
            text += f"\n{detail}"
        self.status_label.setText(text)
        self.data_struct.analysis_result_dict[self.title_name] = (bool(self.result["passed"]), text)
        return self.result
