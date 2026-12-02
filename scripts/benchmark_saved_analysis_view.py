"""Measure the real saved-result dialog on isolated synthetic CSVs, without WAV analysis.

Usage: python scripts/benchmark_saved_analysis_view.py --output-dir outputs/saved-view-check
"""

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5.QtCore import PYQT_VERSION_STR, QT_VERSION_STR, QCoreApplication, QEvent, QTimer, Qt
from PyQt5.QtGui import QFont, QFontDatabase, QImage, QPainter
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication
import pyqtgraph

from ui.archive_audio_analysis_dialog import ArchiveAudioAnalysisDialog
from ui import audio_analysis_result_loader as loading


def wait_until(predicate, timeout=30):
    deadline = time.perf_counter() + timeout
    while not predicate():
        if time.perf_counter() >= deadline:
            raise TimeoutError('Saved-result viewer did not finish loading')
        QTest.qWait(1)


def demo_recording(output, points):
    wav = output / 'sample' / 'audio' / 'OK' / '示例录音_工位1_正转.wav'
    data = wav.parents[2] / 'csv' / 'OK' / wav.stem
    data.mkdir(parents=True, exist_ok=True)
    for channel, count in ((1, points), (2, 50)):
        with (data / f'声压级_(SPL)_1_CH{channel}_曲线.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['时间(s)', '声压级dB(A)', '下限dB(A)', '上限dB(A)'])
            for i in range(count):
                x = i / max(1, count - 1) * 3
                y = 24 + 3 * np.sin(x * 15) + np.sin(x * 67)
                if i == count // 2:
                    y = 42
                writer.writerow([f'{x:.8g}', f'{y:.8g}', '', ''])
        with (data / f'声压级_(SPL)_1_CH{channel}_总体值.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            csv.writer(stream).writerows([
                ['总体声压级dB(A)', '下限dB(A)', '上限dB(A)', '判定结果'],
                [24.04, '', 40, 'OK'],
            ])
    return wav, data


def close_dialog(dialog):
    finished = []
    dialog.loader.released.connect(lambda: finished.append(True))
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.close()
    wait_until(lambda: finished)
    QApplication.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def measured_open(wav):
    start = time.perf_counter()
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.show()
    visible = (time.perf_counter() - start) * 1000
    wait_until(lambda: dialog.loader._thread is None and dialog.results is not None)
    if dialog.stack.currentWidget() is not dialog.plot_view:
        raise RuntimeError(dialog.status_label.text() + ' ' + dialog.issue_label.toolTip())
    QApplication.processEvents()
    frame = dialog.grab()  # Include actual Qt paint, not just result delivery.
    elapsed = (time.perf_counter() - start) * 1000
    return dialog, frame, visible, elapsed


def stats(values):
    return {'samples_ms': [round(x, 2) for x in values],
            'median_ms': round(float(np.median(values)), 2),
            'p95_ms': round(float(np.percentile(values, 95)), 2),
            'max_ms': round(max(values), 2)}


def render_additional_states(output):
    """Render real widgets for the compatibility and partial-failure cases."""
    wav = output / 'visual-sample' / 'audio' / 'OK' / ('合成验收_长文件名称_' * 4 + '.wav')
    data = wav.parents[2] / 'csv' / 'OK' / wav.stem
    data.mkdir(parents=True)
    cases = {
        '离散频段_CH1_曲线.csv': (['中心频率(Hz)', '频段声压级dB(Z)', '下限dB(Z)', '上限dB(Z)'],
                             [[125, 25, '', 40], [250, 35, '', 40], [500, '', '', 40], [1000, 45, '', 40]]),
        '响度_CH1_曲线.csv': (['时间(s)', '响度phon', '下限sone', '上限sone'],
                            [[0, 25, '', 1], [1, 35, '', 1], [2, 30, '', 1]]),
        '响度_CH1_汇总.csv': (['稳态平均响度phon', '最大瞬态响度phon', '判定指标', '下限sone', '上限sone', '判定结果'],
                            [[30, 35, 'steady_state_average', '', 1, 'NG']]),
        '损坏曲线_CH1_曲线.csv': (['时间(s)', '声压级dB(A)'], [[0, 'invalid']]),
    }
    for name, (header, rows) in cases.items():
        with (data / name).open('w', encoding='utf-8-sig', newline='') as stream:
            csv.writer(stream).writerows([header, *rows])
    images = wav.parents[2] / 'images' / wav.stem
    images.mkdir(parents=True)
    image = QImage(600, 260, QImage.Format_RGB32)
    image.fill(Qt.white)
    painter = QPainter(image)
    painter.setPen(Qt.darkBlue)
    painter.setFont(QFont('Microsoft YaHei', 14))
    painter.drawText(image.rect(), Qt.AlignCenter, '历史图片（合成验收）')
    painter.end()
    assert image.save(str(images / '损坏曲线_CH1.png'))
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    dialog.show()
    try:
        wait_until(lambda: dialog.loader._thread is None and dialog.results is not None)
        for name, filename in (('离散频段', 'fba.png'), ('响度', 'loudness-unit-mismatch.png'),
                               ('损坏曲线', 'broken-csv.png')):
            dialog.item_combo.setCurrentIndex(dialog.item_combo.findText(name))
            wait_until(lambda: dialog.loader._thread is None)
            QApplication.processEvents()
            assert dialog.grab().save(str(output / filename))
        dialog.source_combo.setCurrentIndex(dialog.source_combo.findData('image'))
        wait_until(lambda: dialog.loader._thread is None)
        assert dialog.grab().save(str(output / 'historical-image.png'))
    finally:
        close_dialog(dialog)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--points', type=int, default=200000)
    parser.add_argument('--repeats', type=int, default=20)
    args = parser.parse_args()
    if args.points < 2 or args.repeats < 1:
        parser.error('points must be >= 2 and repeats >= 1')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Never overwrite earlier evidence or user files.
    if (output / 'sample').exists() or (output / 'benchmark.json').exists():
        parser.error('output directory already contains benchmark evidence; choose a new directory')
    app = QApplication.instance() or QApplication([])
    for font in (Path('C:/Windows/Fonts/simsun.ttc'), Path('C:/Windows/Fonts/msyh.ttc')):
        if font.exists() and QFontDatabase.addApplicationFont(str(font)) < 0:
            raise RuntimeError(f'Cannot register verification font: {font.name}')
    app.setFont(QFont('Microsoft YaHei', 10))
    wav, data = demo_recording(output, args.points)
    parse_calls = []
    original = loading.read_saved_csv

    def counted(descriptor, **kwargs):
        start = time.perf_counter()
        result = original(descriptor, **kwargs)
        parse_calls.append({'file': Path(descriptor.path).name,
                            'ms': round((time.perf_counter() - start) * 1000, 2)})
        return result

    loading.read_saved_csv = counted
    heartbeat, previous = [], [time.perf_counter()]
    timer = QTimer()
    timer.setInterval(50)

    def tick():
        now = time.perf_counter()
        heartbeat.append((now - previous[0]) * 1000)
        previous[0] = now

    timer.timeout.connect(tick)
    timer.start()
    dialog = None
    try:
        dialog, frame, cold_visible, cold = measured_open(wav)
        assert frame.save(str(output / 'spl-default.png'))
        close_dialog(dialog)
        dialog = None
        visible_times, fresh_times = [], []
        for _ in range(args.repeats):
            dialog, frame, visible, elapsed = measured_open(wav)
            visible_times.append(visible)
            fresh_times.append(elapsed)
            close_dialog(dialog)
            dialog = None
        dialog, _, _, _ = measured_open(wav)
        # Load the other channel once, then alternate to measure actual cached switches.
        dialog.channel_combo.setCurrentIndex(1)
        wait_until(lambda: dialog.loader._thread is None)
        before = len(parse_calls)
        cached_times = []
        for i in range(args.repeats):
            start = time.perf_counter()
            dialog.channel_combo.setCurrentIndex(i % 2)
            wait_until(lambda: dialog.loader._thread is None)
            app.processEvents()
            dialog.grab()
            cached_times.append((time.perf_counter() - start) * 1000)
        extra_reads = len(parse_calls) - before
        dialog.channel_combo.setCurrentIndex(0)
        wait_until(lambda: dialog.loader._thread is None)
        dialog.resize(700, 520)
        QTest.qWait(20)
        assert dialog.grab().save(str(output / 'spl-small.png'))
        result = {
            'environment': {'python': sys.version, 'platform': platform.platform(),
                            'qt': QT_VERSION_STR, 'pyqt': PYQT_VERSION_STR,
                            'pyqtgraph': pyqtgraph.__version__, 'qpa': os.environ['QT_QPA_PLATFORM'],
                            'output_drive': output.anchor},
            'conditions': 'Local synthetic CSV; OS file cache is not flushed. Native Qt offscreen paint included.',
            'points': args.points, 'files': {p.name: p.stat().st_size for p in data.glob('*.csv')},
            'first_dialog': {'visible_ms': round(cold_visible, 2), 'painted_ms': round(cold, 2)},
            'warm_window_visible': stats(visible_times), 'warm_fresh_csv_to_paint': stats(fresh_times),
            'cached_channel_switch': stats(cached_times), 'cached_additional_parses': extra_reads,
            'heartbeat_max_interval_ms': round(max(heartbeat, default=0), 2),
            'parse_calls': parse_calls,
        }
        (output / 'benchmark.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({k: v for k, v in result.items() if k not in ('parse_calls', 'files', 'environment')},
                         ensure_ascii=True, indent=2))
    finally:
        timer.stop()
        if dialog is not None:
            close_dialog(dialog)
        loading.read_saved_csv = original
    render_additional_states(output)


if __name__ == '__main__':
    main()
