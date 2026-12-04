import pyqtgraph as pg
import pytest
from PyQt5 import sip
from PyQt5.QtCore import QCoreApplication, QEvent, QPoint, QPointF, QSize, Qt, qInstallMessageHandler
from PyQt5.QtGui import QHelpEvent, QIcon, QImage, QMouseEvent, QPalette, QPixmap, QTextDocument, QWheelEvent
from PyQt5.QtSvg import QSvgRenderer
from PyQt5.QtTest import QSignalSpy, QTest
from PyQt5.QtWidgets import (
    QComboBox, QLabel, QPushButton, QScrollArea, QStyle, QStyleOptionButton,
    QStyleOptionComboBox, QToolTip, QVBoxLayout, QWidget,
)

from consts.ui_style_const import COLOR_BORDER, COMBO_DOWN_ARROW_ICON, MAIN_UI_SMALL_FONT_FAMILY_NAME, toolbar_combobox_style

from ui.sequence.station_plot_cell import StationPlotCell
from ui.sequence import station_plot_grid
from ui.sequence.station_plot_grid import StationPlotGrid


@pytest.fixture
def grid(qt_app, main_ui_font):
    widget = StationPlotGrid()
    widget.resize(1100, 650)
    widget.show()
    qt_app.processEvents()
    yield widget
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def cells(grid):
    return {(cell.row, cell.column): cell for cell in grid.findChildren(StationPlotCell)}


def combo(grid, column):
    return grid.findChild(QComboBox, f'stationOptions{column}')


def controls(grid, column):
    return grid.findChild(QWidget, f'stationColumn{column}')


def curves(cell):
    return cell.plot_widget.getPlotItem().listDataItems()


def test_workbench_station_results_use_neutral_headers_with_accent_and_reset(grid, qt_app):
    grid.show_workbench_columns(('工位1', '工位2'))
    grid.set_station_result(0, 'OK')
    grid.set_station_result(1, 'NG')
    qt_app.processEvents()
    for column, result, foreground in (
            (0, 'OK', '#237a3b'), (1, 'NG', '#b42318')):
        header = controls(grid, column)
        document = QTextDocument()
        document.setHtml(header.name.text())
        assert document.toPlainText() == f'工位{column + 1} · {result}'
        result_format = document.find(result).charFormat()
        assert result_format.foreground().color().name() == foreground
        assert result_format.font().bold()
        assert not document.find(f'工位{column + 1}').charFormat().font().bold()
        assert header.height() == 44
        assert header.name.font().pixelSize() == 18
        assert header.name.font().family() == 'Microsoft YaHei UI'
        assert not header.name.font().bold()
        assert header.name.alignment() == Qt.AlignCenter
        image = header.grab().toImage()
        assert image.pixelColor(2, 2).name() == '#f4f7fc'
        assert image.pixelColor(2, image.height() - 3).name() == '#f4f7fc'
        for y in (image.height() - 2, image.height() - 1):
            assert image.pixelColor(image.width() // 2, y).name() == foreground
        assert header.name.palette().color(QPalette.WindowText).name() == '#183957'
        assert cells(grid)[0, column].plot_widget.backgroundBrush().color().name() == '#ffffff'
        assert header.combo.isHidden() and header.play.isHidden()
        assert header.ok.isHidden() and header.ng.isHidden()

    grid.clear_station_results()
    qt_app.processEvents()
    for column in range(2):
        header = controls(grid, column)
        assert header.name.text() == f'工位{column + 1}'
        assert header.height() == 44
        assert header.name.font().pixelSize() == 18
        assert header.name.font().family() == 'Microsoft YaHei UI'
        assert not header.name.font().bold()
        assert header.grab().toImage().pixelColor(2, 2).name() == '#f4f7fc'
        image = header.grab().toImage()
        assert image.pixelColor(image.width() // 2, image.height() - 1).name() == '#cddaea'
        assert header.name.palette().color(QPalette.WindowText).name() == '#183957'

    grid.set_station_result(0, 'NG')
    grid.show_workbench_columns(('新工位1', '新工位2'))
    assert controls(grid, 0).name.toolTip() == '新工位1'
    assert controls(grid, 0).grab().toImage().pixelColor(2, 2).name() == '#f4f7fc'


def test_long_station_name_keeps_colored_result_visible_and_literal(grid, qt_app):
    station = '<b>工位 & 名称</b>' * 20
    grid.show_workbench_columns((station,))
    grid.resize(320, 300)
    for result, color in (('OK', '#237a3b'), ('NG', '#b42318')):
        grid.set_station_result(0, result)
        qt_app.processEvents()
        name = controls(grid, 0).name
        document = QTextDocument()
        document.setDefaultFont(name.font())
        document.setDocumentMargin(0)
        document.setHtml(name.text())
        text = document.toPlainText()
        assert text.startswith('<b>') and '…' in text
        assert text.endswith(' · ' + result)
        assert document.idealWidth() <= name.width() + 1
        assert document.find(result).charFormat().foreground().color().name() == color
        assert name.toolTip() == station + ' · ' + result
    grid.clear_station_results()
    assert name.textFormat() == Qt.PlainText
    assert name.toolTip() == station


def test_plot_scrollbar_reference_pixels_native_controls_and_header_sync(grid, qt_app):
    grid.set_grid_size(2, 4)
    grid.resize(530, 330)
    qt_app.processEvents()
    body = grid.findChild(QScrollArea, 'stationPlotScroll')
    header = grid.findChild(QScrollArea, 'stationHeaderScroll')
    bar = body.horizontalScrollBar()
    assert body.horizontalScrollBarPolicy() == Qt.ScrollBarAsNeeded
    assert header.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
    assert bar.isVisible() and bar.maximum() > 0
    assert bar.height() == 14
    assert not body.verticalScrollBar().styleSheet()
    assert not header.horizontalScrollBar().styleSheet()
    bar.setValue(bar.maximum() // 2)
    image = bar.grab().toImage()
    gray = [(x, y) for x in range(14, image.width() - 14)
            for y in range(image.height()) if image.pixelColor(x, y).name() == '#8b8b8b']
    assert gray
    left, right = min(x for x, _ in gray), max(x for x, _ in gray)
    top, bottom = min(y for _, y in gray), max(y for _, y in gray)
    assert (top, bottom) == (3, 10)
    assert right - left + 1 >= 20
    middle = (left + right) // 2
    assert all(image.pixelColor(middle, y).name() == '#8b8b8b' for y in range(3, 11))
    assert image.pixelColor(left, 3).name() != '#8b8b8b'  # rounded end
    assert image.pixelColor(middle, 0).name() == '#fafafa'
    assert image.pixelColor(15, 7).name() == '#fafafa'
    for start, end, points_left in ((0, 14, True), (image.width() - 14, image.width(), False)):
        ink = []
        for x in range(start, end):
            for y in range(image.height()):
                color = image.pixelColor(x, y)
                channels = (color.red(), color.green(), color.blue())
                # Qt's triangle PNG has a slight neutral tint; navigation icons do not.
                assert max(channels) - min(channels) <= 3
                if color.red() < 128:
                    ink.append((x, y))
        assert ink
        first, last = min(x for x, _ in ink), max(x for x, _ in ink)
        first_count = sum(x == first for x, _ in ink)
        last_count = sum(x == last for x, _ in ink)
        assert (first_count < last_count) if points_left else (first_count > last_count)
    before = bar.value()
    QTest.mouseClick(bar, Qt.LeftButton, pos=QPoint(bar.width() - 7, 7))
    assert bar.value() == before + bar.singleStep()
    QTest.mouseClick(bar, Qt.LeftButton, pos=QPoint(7, 7))
    assert bar.value() == before
    QTest.mousePress(bar, Qt.LeftButton, pos=QPoint(middle, 7))
    # Deliver the pressed-button move explicitly on the offscreen platform.
    QCoreApplication.sendEvent(bar, QMouseEvent(
        QEvent.MouseMove, QPointF(middle + 50, 7), Qt.NoButton, Qt.LeftButton, Qt.NoModifier,
    ))
    QTest.mouseRelease(bar, Qt.LeftButton, pos=QPoint(middle + 50, 7))
    assert bar.value() > before
    qt_app.processEvents()
    assert header.horizontalScrollBar().value() == bar.value()
    for column in range(4):
        head, cell = controls(grid, column), cells(grid)[0, column]
        assert head.mapTo(grid, QPoint()).x() == cell.mapTo(grid, QPoint()).x()
        assert head.width() == cell.width()
    grid.set_grid_size(1, 1)
    grid.resize(1100, 650)
    qt_app.processEvents()
    assert not bar.isVisible() and bar.maximum() == 0


def test_creation_show_and_resize_do_not_exceed_qt_maximum_size(qt_app):
    messages = []
    previous = qInstallMessageHandler(lambda _kind, _context, message: messages.append(message))
    widget = None
    try:
        widget = StationPlotGrid()
        widget.resize(1100, 650)
        widget.show()
        qt_app.processEvents()
        widget.resize(530, 330)
        qt_app.processEvents()
    finally:
        if widget is not None:
            widget.close()
            widget.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qInstallMessageHandler(previous)

    assert not [message for message in messages if 'QWidget::setMaximumSize' in message]


def test_title_and_station_colors_are_actually_painted(grid):
    title = grid.findChild(QLabel, 'stationPlotTitle')
    assert title.height() >= 36
    assert (title.font().family(), title.font().pixelSize(), title.font().bold()) == (
        MAIN_UI_SMALL_FONT_FAMILY_NAME, 20, True,
    )
    title_image = title.grab().toImage()
    assert title_image.pixelColor(title.width() - 3, 3).name() == '#3e75ac'
    assert title.palette().color(QPalette.WindowText).name() == '#ffffff'
    assert any(title_image.pixelColor(x, y).name() == '#ffffff'
               for x in range(min(150, title.width())) for y in range(title.height()))
    icon_size = QSize(28, 28)
    for column in range(3):
        header = controls(grid, column)
        assert header.height() == 56
        for button in (header.play, header.ok, header.ng):
            assert (button.width(), button.height()) == (48, 40)
            assert button.y() == 8
        assert header.play.iconSize() == icon_size
        assert (header.combo.height(), header.combo.y()) == (30, 13)
        for button in (header.ok, header.ng):
            option = QStyleOptionButton()
            option.initFrom(button)
            contents = button.style().subElementRect(QStyle.SE_PushButtonContents, option, button)
            text_size = button.fontMetrics().size(Qt.TextShowMnemonic, button.text())
            assert button.font().pixelSize() == 18
            assert text_size.width() <= contents.width()
            assert text_size.height() <= contents.height()
        assert header.grab().toImage().pixelColor(2, 2).name() == '#f4f7fc'
        assert header.name.palette().color(QPalette.WindowText).name() == '#183957'


@pytest.mark.parametrize('local_image', ['valid', 'missing', 'corrupt'])
def test_station_play_icon_uses_local_image_or_qt_fallback(qt_app, tmp_path, monkeypatch, local_image):
    monkeypatch.setattr(station_plot_grid, 'DEFAULT_DIR', tmp_path.as_posix() + '/')
    image_path = tmp_path / 'ui/ui_pic/sequence_pic/b_play.png'
    image_path.parent.mkdir(parents=True)
    icon_size = QSize(28, 28)
    if local_image == 'valid':
        local_pixmap = QPixmap(icon_size)
        local_pixmap.fill(Qt.magenta)
        assert local_pixmap.save(str(image_path))
    elif local_image == 'corrupt':
        image_path.write_bytes(b'invalid PNG')

    grid = StationPlotGrid()
    button = controls(grid, 0).play
    if local_image == 'valid':
        expected_icon = QIcon(local_pixmap)
    else:
        expected_icon = button.style().standardIcon(QStyle.SP_MediaPlay)
    expected_pixmap = expected_icon.pixmap(icon_size)
    assert not expected_pixmap.isNull()
    assert button.icon().pixmap(icon_size).toImage() == expected_pixmap.toImage()


def test_station_names_and_mark_buttons_use_main_font(grid):
    header = controls(grid, 0)
    assert header.name.font().pixelSize() == 20
    for widget in (header.name, header.ok, header.ng):
        assert widget.font().family() == MAIN_UI_SMALL_FONT_FAMILY_NAME


def test_title_header_and_cells_form_a_continuous_grid(grid, qt_app):
    title = grid.findChild(QLabel, 'stationPlotTitle')
    header = controls(grid, 0)
    body = grid.findChild(QScrollArea, 'stationPlotScroll')
    assert title.mapTo(grid, QPoint()).y() == 1
    assert title.mapTo(grid, QPoint()).y() + title.height() == header.mapTo(grid, QPoint()).y()
    assert header.mapTo(grid, QPoint()).y() + header.height() == body.mapTo(grid, QPoint()).y()
    assert header.mapTo(grid, QPoint()).x() == 1
    for size in [(1100, 650), (530, 330)]:
        grid.resize(*size)
        qt_app.processEvents()
        all_cells = cells(grid)
        for (row, column), cell in all_cells.items():
            if column < 2:
                assert cell.geometry().right() + 1 == all_cells[row, column + 1].x()
            if row < 1:
                assert cell.geometry().bottom() + 1 == all_cells[row + 1, column].y()
        assert body.widget().width() == max(3 * 280, body.viewport().width())
        assert body.widget().height() == max(2 * 180, body.viewport().height())


def test_grid_separators_are_single_painted_pixels_and_outer_frame_is_closed(grid):
    image = grid.grab().toImage()
    assert all(image.pixelColor(x, 0).name() == '#cddaea' for x in range(grid.width()))
    assert all(image.pixelColor(x, grid.height() - 1).name() == '#cddaea'
               for x in range(grid.width()))
    assert all(image.pixelColor(x, y).name() == '#cddaea'
               for x in (0, grid.width() - 1) for y in range(grid.height()))
    all_cells = cells(grid)
    for (row, column), cell in all_cells.items():
        point = cell.mapTo(grid, QPoint())
        x, y = point.x(), point.y()
        if column < 2:
            edge = x + cell.width() - 1
            assert [image.pixelColor(edge + dx, y + cell.height() // 2).name()
                    for dx in (-1, 0, 1)] == ['#ffffff', '#cddaea', '#ffffff']
            header = controls(grid, column)
            hy = header.mapTo(grid, QPoint()).y() + 2
            assert [image.pixelColor(edge + dx, hy).name()
                    for dx in (-1, 0, 1)] == ['#f4f7fc', '#cddaea', '#f4f7fc']
        if row < 1:
            edge = y + cell.height() - 1
            assert [image.pixelColor(x + cell.width() // 2, edge + dy).name()
                    for dy in (-1, 0, 1)] == ['#ffffff', '#cddaea', '#ffffff']
    header = controls(grid, 0)
    edge = header.mapTo(grid, QPoint()).y() + header.height() - 1
    assert [image.pixelColor(3, edge + dy).name()
            for dy in (-1, 0, 1)] == ['#f4f7fc', '#cddaea', '#ffffff']


def test_grid_resize_refreshes_border_ownership_without_replacing_cells(grid, qt_app):
    kept = cells(grid)[0, 0]
    grid.set_curve_data(0, 0, [{'x': [0, 1], 'y': [2, 3]}])
    kept.plot_widget.setRange(xRange=(8, 10), yRange=(20, 30), padding=0)
    curve = curves(kept)[0]
    view = kept.plot_widget.viewRange()
    for rows, columns in [(1, 1), (3, 4), (1, 1)]:
        grid.set_grid_size(rows, columns)
        qt_app.processEvents()
        assert cells(grid)[0, 0] is kept
        assert curves(kept) == [curve]
        assert kept.plot_widget.viewRange() == view
        image = kept.grab().toImage()
        expected_right = '#cddaea' if columns > 1 else '#ffffff'
        expected_bottom = '#cddaea' if rows > 1 else '#ffffff'
        assert image.pixelColor(kept.width() - 1, 2).name() == expected_right
        assert image.pixelColor(kept.width() // 2, kept.height() - 1).name() == expected_bottom


def test_combo_reuses_project_arrow_and_renders_its_resource(grid, qt_app):
    grid.set_column_options(0, [('检测 A', None)])
    box = combo(grid, 0)
    assert toolbar_combobox_style in box.styleSheet()
    assert COMBO_DOWN_ARROW_ICON in box.styleSheet()
    assert QSvgRenderer(COMBO_DOWN_ARROW_ICON).isValid()
    assert not QIcon(COMBO_DOWN_ARROW_ICON).pixmap(10, 10).isNull()
    # Compare the arrow pixels with a real combo using the shared style.
    reference = QComboBox()
    try:
        reference.setStyleSheet(toolbar_combobox_style)
        reference.addItem('检测 A')
        reference.resize(max(100, box.width()), box.height())
        reference.show()
        qt_app.processEvents()
        patches = []
        divider = COLOR_BORDER.lower()
        for widget in (box, reference):
            option = QStyleOptionComboBox()
            widget.initStyleOption(option)
            arrow = widget.style().subControlRect(
                QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxArrow, widget)
            image = widget.grab().toImage()
            y = arrow.top() + 3
            assert all(image.pixelColor(x, y).name() != divider
                       for x in (arrow.left() - 1, arrow.left()))
            if widget is box:
                edit = widget.style().subControlRect(
                    QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, widget)
                assert abs(edit.center().y() - widget.rect().center().y()) <= 1
                assert abs(arrow.center().y() - widget.rect().center().y()) <= 1
            center = arrow.center()
            sample_left = center.x() - 8
            patch = image.copy(sample_left, center.y() - 5, 14, 11)
            patch = patch.convertToFormat(QImage.Format_ARGB32)
            ink_columns = [
                x for x in range(patch.width())
                if any(patch.pixelColor(x, y).lightness() < 128 for y in range(patch.height()))
            ]
            assert ink_columns
            assert ink_columns[-1] - ink_columns[0] + 1 >= 9
            ink_midpoint = sample_left + (ink_columns[0] + ink_columns[-1]) / 2
            assert 2 <= center.x() - ink_midpoint <= 4
            patches.append(patch)
        assert patches[0] == patches[1]
    finally:
        reference.close()
        reference.deleteLater()


def test_default_empty_grid_and_column_controls(grid):
    assert set(cells(grid)) == {(r, c) for r in range(2) for c in range(3)}
    assert all(cell.kind == 'curve' and not curves(cell) for cell in cells(grid).values())
    assert [label.text() for label in grid.findChildren(QLabel) if label.text() == '分析结果'] == ['分析结果']
    for c in range(3):
        assert grid.findChild(QLabel, f'stationName{c}').text() == f'工位 {c + 1}'
        assert not combo(grid, c).isEnabled()
        buttons = controls(grid, c).findChildren(QPushButton)
        assert len(buttons) == 3
        assert [button.text() for button in buttons] == ['', 'OK', 'NG']
        assert not buttons[0].icon().isNull()
        assert all(button.isVisible() and not button.isCheckable() for button in buttons)


def test_workbench_columns_reset_same_size_results_and_release_all_in_empty_state(grid):
    grid.set_grid_size(3, 3)
    grid.show_workbench_columns(("左侧工位", "右侧工位"))
    assert set(cells(grid)) == {(r, c) for r in range(2) for c in range(2)}
    assert [grid.findChild(QLabel, f"stationName{c}").toolTip() for c in range(2)] == [
        "左侧工位", "右侧工位",
    ]
    assert all(not combo(grid, c).isEnabled() and combo(grid, c).count() == 0 for c in range(2))

    grid.configure_plot(0, 0, kind="curve", title="旧曲线", x_label="时间", x_range=(1, 2))
    grid.set_curve_data(0, 0, [{"x": [1, 2], "y": [3, 4]}])
    grid.configure_plot(1, 1, kind="heatmap", subheader_left_text="旧热图")
    grid.set_heatmap_data(1, 1, [[1, 2]])
    grid.set_column_options(0, [("旧选项", "old")])
    spy = QSignalSpy(grid.column_selection_changed)

    grid.show_workbench_columns(("前工位", "后工位"))
    assert [grid.findChild(QLabel, f"stationName{c}").text() for c in range(2)] == ["前工位", "后工位"]
    assert all(not combo(grid, c).isEnabled() and combo(grid, c).count() == 0 for c in range(2))
    assert len(spy) == 0
    for cell in cells(grid).values():
        plot = cell.plot_widget.getPlotItem()
        assert cell.kind == "curve"
        assert not curves(cell)
        assert not any(isinstance(item, pg.ImageItem) for item in plot.items)
        assert not plot.getAxis("bottom").labelText
        assert cell.plot_widget.viewRange() == [[0, 1], [0, 1]]
        assert not cell.header.isVisible()
        assert not cell.subheader.isVisible()

    old_cells = list(cells(grid).values())
    old_plots = [cell.plot_widget for cell in old_cells]
    old_headers = [controls(grid, c) for c in range(2)]
    grid.show_workbench_columns(())
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert not cells(grid)
    assert not grid.findChildren(QComboBox)
    assert all(sip.isdeleted(widget) for widget in old_cells + old_plots + old_headers)
    assert grid.findChild(QLabel, "stationPlotTitle").isVisible()

    grid.show_workbench_columns(("恢复工位",))
    assert set(cells(grid)) == {(0, 0), (1, 0)}
    assert grid.findChild(QLabel, "stationName0").text() == "恢复工位"
    assert combo(grid, 0).isHidden() and not combo(grid, 0).isEnabled()


def test_workbench_column_header_shows_markup_as_literal_text(grid, qt_app):
    name = "<h1>motor</h1>"
    grid.show_workbench_columns((name,))
    qt_app.processEvents()

    label = grid.findChild(QLabel, "stationName0")
    assert label.text() == name
    assert label.textFormat() == Qt.PlainText


def test_workbench_column_tooltip_renders_elided_markup_as_literal_text(grid, qt_app):
    name = "<h1>" + "Long station & motor " * 12 + "</h1>"
    grid.show_workbench_columns((name,))
    qt_app.processEvents()
    label = grid.findChild(QLabel, "stationName0")
    assert label.text().endswith("…")
    assert label.toolTip() == name

    pos = label.rect().center()
    try:
        QCoreApplication.sendEvent(label, QHelpEvent(QEvent.ToolTip, pos, label.mapToGlobal(pos)))
        for _ in range(50):
            if QToolTip.isVisible():
                break
            QTest.qWait(20)
        assert QToolTip.isVisible()
        document = QTextDocument()
        document.setHtml(QToolTip.text())
        assert document.toPlainText() == name
    finally:
        QToolTip.hideText()


def test_standalone_station_name_setter_restores_legacy_auto_text(grid):
    grid.show_workbench_columns(("<h1>configured name</h1>",))
    label = grid.findChild(QLabel, "stationName0")
    assert label.textFormat() == Qt.PlainText

    name = "<h1>standalone name</h1>"
    grid.set_station_name(0, name)
    assert label.textFormat() == Qt.AutoText
    assert label.toolTip() == name


@pytest.mark.parametrize(("names", "error"), [
    (("新工位", None), TypeError),
    (("新工位", " "), ValueError),
    (("一", "二", "三", "四", "五"), ValueError),
    ("工位", TypeError),
])
def test_invalid_workbench_column_batch_preserves_display(grid, names, error):
    before = cells(grid)
    grid.set_station_name(0, "已显示")
    grid.set_column_options(0, [("保留", "value")])
    grid.set_curve_data(0, 0, [{"x": [0, 1], "y": [2, 3]}])
    curve = curves(before[0, 0])[0]

    with pytest.raises(error, match="show_workbench_columns"):
        grid.show_workbench_columns(names)

    assert cells(grid) == before
    assert curves(before[0, 0]) == [curve]
    assert grid.findChild(QLabel, "stationName0").text() == "已显示"
    assert combo(grid, 0).currentData() == "value"


def test_workbench_layout_resets_same_size_plots_and_preserves_empty_column(grid, qt_app):
    grid.set_grid_size(1, 2)
    grid.configure_plot(0, 0, kind="curve", title="旧曲线", x_label="时间")
    grid.set_curve_data(0, 0, [{"x": [0, 1], "y": [2, 3]}])
    grid.configure_plot(0, 1, kind="heatmap", title="旧热图", right_text="旧提示")
    grid.set_heatmap_data(0, 1, [[1, 2]])
    grid.set_column_options(0, [("旧选项", "old")])
    spy = QSignalSpy(grid.column_selection_changed)
    display = station_plot_grid.WorkbenchPlotCellDisplay(
        title="声压级（SPL）1", unit="dB(A)", first_condition="工况1", second_condition="工况2",
    )

    grid.show_workbench_layout(("工位1", ""), ((display, station_plot_grid.WorkbenchPlotCellDisplay()),))
    qt_app.processEvents()

    assert set(cells(grid)) == {(0, 0), (0, 1)}
    assert [controls(grid, c).name.text() for c in range(2)] == ["工位1", ""]
    assert all(not combo(grid, c).isEnabled() and combo(grid, c).count() == 0 for c in range(2))
    assert len(spy) == 0
    for cell in cells(grid).values():
        plot = cell.plot_widget.getPlotItem()
        assert cell.kind == "curve" and not curves(cell)
        assert not any(isinstance(item, pg.ImageItem) for item in plot.items)
        assert not plot.getAxis("bottom").labelText
    populated = cells(grid)[0, 0]
    assert populated.header.left.text() == "声压级（SPL）1"
    assert populated.subheader.left.text() == "dB(A)"
    assert populated.subheader.first_half.text() == "工况1"
    assert populated.subheader.second_half.text() == "工况2"
    placeholder = cells(grid)[0, 1]
    assert not placeholder.header.isVisible() and not placeholder.subheader.isVisible()

    grid.show_workbench_layout((), ())
    assert not cells(grid) and not grid.findChildren(QComboBox)
    assert grid.findChild(QLabel, "stationPlotTitle").isVisible()


def test_workbench_layout_resets_scroll_geometry_when_cleared_and_restored(grid, qt_app):
    names = ("工位1", "工位2", "工位3", "工位4")
    matrix = ((station_plot_grid.WorkbenchPlotCellDisplay(),) * 4,) * 3
    grid.resize(530, 330)
    grid.show_workbench_layout(names, matrix)
    qt_app.processEvents()
    body = grid.findChild(QScrollArea, "stationPlotScroll")
    header = grid.findChild(QScrollArea, "stationHeaderScroll")
    horizontal, vertical = body.horizontalScrollBar(), body.verticalScrollBar()
    header_scroll = header.horizontalScrollBar()
    assert horizontal.isVisible() and vertical.isVisible()
    for bar in (horizontal, vertical):
        bar.setValue(bar.maximum() // 2)
        assert bar.value() > 0
    assert header_scroll.value() == horizontal.value()

    grid.show_workbench_layout((), ())
    qt_app.processEvents()

    assert not horizontal.isVisible() and not vertical.isVisible()
    assert horizontal.value() == vertical.value() == header_scroll.value() == 0
    assert body.widget().size() == body.viewport().size()
    assert header.widget().width() == body.viewport().width()

    grid.show_workbench_layout(names, matrix)
    qt_app.processEvents()

    assert horizontal.isVisible() and vertical.isVisible()
    assert horizontal.value() == vertical.value() == header_scroll.value() == 0
    assert controls(grid, 0).mapTo(grid, QPoint()).x() == cells(grid)[0, 0].mapTo(grid, QPoint()).x()


@pytest.mark.parametrize(("names", "matrix", "error", "field"), [
    (("新工位", None), lambda cell: ((cell(), cell()),), TypeError, r"names\[1\]"),
    (("新工位",), lambda cell: (), ValueError, "rows"),
    ((), lambda cell: ((),), ValueError, "columns"),
    (("新工位",), lambda cell: ((cell(),),) * 4, ValueError, "rows"),
    (("新工位",) * 5, lambda cell: ((cell(),) * 5,), ValueError, "columns"),
    (("新工位", "另一工位"), lambda cell: ((cell(), cell()), (cell(),)), ValueError, r"cells\[1\]"),
    (("新工位", "另一工位"), lambda cell: ((cell(), None),), TypeError, r"cells\[0\]\[1\]"),
    (("新工位", "另一工位"), lambda cell: ((cell(), cell(warning_detail=1)),), TypeError,
     r"cells\[0\]\[1\]\.warning_detail"),
])
def test_invalid_workbench_layout_preserves_existing_grid(grid, names, matrix, error, field):
    before = cells(grid)
    grid.set_station_name(0, "保留工位")
    grid.configure_plot(0, 0, kind="curve", title="保留标题")
    grid.set_curve_data(0, 0, [{"x": [0, 1], "y": [2, 3]}])
    grid.set_column_options(0, [("保留选项", "old")])
    curve, = curves(before[0, 0])

    with pytest.raises(error, match=f"show_workbench_layout.*{field}"):
        grid.show_workbench_layout(names, matrix(station_plot_grid.WorkbenchPlotCellDisplay))

    assert cells(grid) == before
    assert curves(before[0, 0]) == [curve]
    assert before[0, 0].header.left.text() == "保留标题"
    assert controls(grid, 0).name.text() == "保留工位"
    assert combo(grid, 0).currentData() == "old"


def test_workbench_warning_shows_short_text_and_escapes_full_tooltip(grid, qt_app):
    display = station_plot_grid.WorkbenchPlotCellDisplay(
        title="声压级（SPL）1", unit="dB(A)", first_condition="工况1", warning="单位不一致",
        warning_detail="<b>工况1</b> dB(A)\n工况2 & dB(Z)",
    )
    grid.show_workbench_layout(("工位1",), ((display,),))
    qt_app.processEvents()

    warning = cells(grid)[0, 0].header.right
    assert warning.text() == "单位不一致"
    assert warning.textFormat() == Qt.PlainText
    assert warning.toolTip() == display.warning_detail
    pos = warning.rect().center()
    try:
        QCoreApplication.sendEvent(warning, QHelpEvent(QEvent.ToolTip, pos, warning.mapToGlobal(pos)))
        for _ in range(50):
            if QToolTip.isVisible():
                break
            QTest.qWait(20)
        assert QToolTip.isVisible()
        document = QTextDocument()
        document.setHtml(QToolTip.text())
        assert document.toPlainText() == display.warning_detail
    finally:
        QToolTip.hideText()

    grid.set_plot_header(0, 0, "独立标题", "独立提示")
    assert warning.text() == warning.toolTip() == "独立提示"


@pytest.mark.parametrize('rows,columns', [(1, 1), (1, 4), (3, 1), (3, 4)])
def test_grid_boundaries(grid, rows, columns):
    assert grid.set_grid_size(rows, columns) is None
    assert set(cells(grid)) == {(r, c) for r in range(rows) for c in range(columns)}


@pytest.mark.parametrize('rows,columns,error', [
    (True, 2, TypeError), (2, False, TypeError), (1.0, 2, TypeError),
    (2, '3', TypeError), (0, 2, ValueError), (4, 2, ValueError),
    (2, 0, ValueError), (2, 5, ValueError),
])
def test_invalid_dimensions_are_atomic(grid, rows, columns, error):
    before = cells(grid)
    with pytest.raises(error, match='set_grid_size.*(rows|columns)'):
        grid.set_grid_size(rows, columns)
    assert cells(grid) == before


def test_mixed_cells_clear_and_view_are_independent(grid):
    grid.set_curve_data(0, 0, [{'x': [0, 1], 'y': [2, 3]}])
    curve = curves(cells(grid)[0, 0])[0]
    view = cells(grid)[0, 0].plot_widget.viewRange()
    grid.configure_plot(1, 2, kind='heatmap', title='Heat', x_label='X')
    grid.set_heatmap_data(1, 2, [[1, 2, 3], [4, 5, 6]], extent=(2, 5, 10, 12))
    assert curves(cells(grid)[0, 0]) == [curve]
    assert cells(grid)[0, 0].plot_widget.viewRange() == view
    grid.clear_plot(1, 2)
    assert cells(grid)[1, 2].kind == 'heatmap'
    assert curves(cells(grid)[0, 0]) == [curve]
    grid.set_heatmap_data(1, 2, [[2]])
    grid.set_column_options(0, [('Keep', object())])
    grid.clear_plots()
    assert all(not curves(cell) for cell in cells(grid).values())
    assert not any(isinstance(item, pg.ImageItem) for item in cells(grid)[1, 2].plot_widget.getPlotItem().items)
    assert combo(grid, 0).currentText() == 'Keep'
    assert cells(grid)[1, 2].kind == 'heatmap'


def test_resize_keeps_intersection_and_releases_removed_objects(grid, qt_app):
    grid.set_curve_data(0, 0, [{'x': [0, 1], 'y': [2, 3]}])
    kept = cells(grid)[0, 0]
    kept.plot_widget.setRange(xRange=(8, 10), yRange=(20, 30), padding=0)
    view = kept.plot_widget.viewRange()
    curve = curves(kept)[0]
    removed = cells(grid)[1, 2]
    grid.configure_plot(1, 2, kind='heatmap')
    grid.set_heatmap_data(1, 2, [[1, 2]])
    removed_plot = removed.plot_widget
    removed_header = controls(grid, 2)
    grid.set_station_name(0, 'Retained')
    token = object()
    grid.set_column_options(0, [('Option', token)])
    original_combo = combo(grid, 0)
    grid.set_grid_size(2, 3)
    assert cells(grid)[0, 0] is kept
    grid.set_grid_size(1, 1)
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert sip.isdeleted(removed) and sip.isdeleted(removed_plot) and sip.isdeleted(removed_header)
    assert cells(grid)[0, 0] is kept
    assert curves(kept) == [curve]
    assert kept.plot_widget.viewRange() == view
    assert combo(grid, 0) is original_combo
    assert combo(grid, 0).currentData() is token
    grid.set_grid_size(3, 4)
    assert cells(grid)[0, 0] is kept
    assert cells(grid)[1, 2].kind == 'curve' and curves(cells(grid)[1, 2]) == []
    assert combo(grid, 2).count() == 0


def test_options_snapshot_opaque_data_and_programmatic_silence(grid):
    spy = QSignalSpy(grid.column_selection_changed)
    token = {'mutable': []}
    source = [('First', object()), ('Second', token)]
    assert grid.set_column_options(1, source, current_index=1) is None
    source[:] = [('Changed', None)]
    assert combo(grid, 1).count() == 2
    assert combo(grid, 1).currentText() == 'Second'
    assert combo(grid, 1).currentData() is token
    grid.set_column_current_index(1, -1)
    assert combo(grid, 1).currentIndex() == -1
    grid.set_column_current_index(1, 0)
    grid.set_column_options(1, [], current_index=-1)
    assert not combo(grid, 1).isEnabled()
    assert len(spy) == 0


@pytest.mark.parametrize('options,index,error', [
    (None, None, TypeError), ([('Valid', None), (8, None)], None, TypeError),
    ([('Valid', None), ('Broken',)], None, ValueError),
    ([('Valid', None), 'Broken'], None, TypeError),
    ([('Valid', None)], True, TypeError), ([('Valid', None)], 1, IndexError),
    ([], 0, IndexError),
])
def test_options_late_error_preserves_all_state(grid, options, index, error):
    first, second = object(), object()
    grid.set_column_options(0, [('Old A', first), ('Old B', second)], 1)
    spy = QSignalSpy(grid.column_selection_changed)
    with pytest.raises(error, match='set_column_options.*column 0.*(options|current_index)'):
        grid.set_column_options(0, options, index)
    box = combo(grid, 0)
    assert [box.itemText(i) for i in range(box.count())] == ['Old A', 'Old B']
    assert box.itemData(0) is first and box.currentData() is second
    assert box.currentIndex() == 1 and box.isEnabled()
    assert len(spy) == 0


@pytest.mark.parametrize('index,error', [(True, TypeError), ('0', TypeError), (-2, IndexError), (2, IndexError)])
def test_invalid_current_index_keeps_selection(grid, index, error):
    grid.set_column_options(0, [('A', None), ('B', None)], 1)
    with pytest.raises(error, match='set_column_current_index.*column 0.*index'):
        grid.set_column_current_index(0, index)
    assert combo(grid, 0).currentIndex() == 1


def test_actual_keyboard_and_popup_selection_emit_once(grid, qt_app):
    token = object()
    grid.resize(842, 650)
    qt_app.processEvents()
    options = [('Mode A', None), ('Inspection mode A left', token), ('Inspection mode A right', None)]
    grid.set_column_options(2, options)
    spy = QSignalSpy(grid.column_selection_changed)
    box = combo(grid, 2)
    closed_width = box.width()
    assert (box.font().family(), box.font().pixelSize()) == (MAIN_UI_SMALL_FONT_FAMILY_NAME, 12)
    assert closed_width == 48
    box.setFocus()
    QTest.keyClick(box, Qt.Key_Down)
    assert len(spy) == 1 and spy[0] == [2, 1, token]
    view = box.view()
    item = view.model().index(2, 0)
    for _ in range(2):
        box.showPopup()
        for _ in range(50):
            if view.window().isVisible():
                break
            QTest.qWait(20)
        assert view.window().isVisible()
        assert (view.font().family(), view.font().pixelSize()) == (MAIN_UI_SMALL_FONT_FAMILY_NAME, 12)
        viewport = view.viewport()
        text_width = max(view.fontMetrics().horizontalAdvance(text) for text, _ in options)
        assert viewport.width() >= text_width + 2
        assert box.screen().availableGeometry().contains(view.window().geometry())
        assert box.width() == closed_width
        # Qt can report an item rectangle wider than the popup viewport.
        visible_item = view.visualRect(item).intersected(viewport.rect())
        assert not visible_item.isEmpty()
        QTest.mouseClick(viewport, Qt.LeftButton, pos=visible_item.center())
        assert len(spy) == 2 and spy[1] == [2, 2, None]
        assert not view.isVisible()
    assert combo(grid, 0).currentIndex() == -1


def test_buttons_have_no_action_and_marks_hide_without_space(grid, qt_app):
    spy = QSignalSpy(grid.column_selection_changed)
    grid.set_column_options(0, [('Keep', None)])
    grid.set_curve_data(0, 0, [{'x': [0], 'y': [2]}])
    curve = curves(cells(grid)[0, 0])[0]
    box = combo(grid, 0)
    buttons = controls(grid, 0).findChildren(QPushButton)
    for button in buttons:
        QTest.mouseClick(button, Qt.LeftButton)
        assert not button.isChecked()
    header = controls(grid, 0)
    for window_width, column_width, shown, hidden in [
        (640, 280, 97, 138), (1100, 366, 149, 190), (1550, 516, 239, 280),
    ]:
        grid.resize(window_width, 650)
        qt_app.processEvents()
        assert header.width() == column_width
        assert abs(box.width() - shown / 2) <= 1
        assert (header.play.height(), header.play.y()) == (40, 8)
        assert (box.height(), box.y()) == (30, 13)
        assert header.name.geometry().right() < box.x()
        assert box.geometry().right() < header.play.x()
        name_width = header.name.width()
        assert header.width() - header.ng.geometry().right() == 7
        grid.set_mark_buttons_visible(False)
        qt_app.processEvents()
        assert abs(box.width() - hidden / 2) <= 1
        assert (header.play.height(), header.play.y()) == (40, 8)
        assert (box.height(), box.y()) == (30, 13)
        assert header.name.width() > name_width
        assert header.name.geometry().right() < box.x()
        assert box.geometry().right() < header.play.x()
        assert header.width() - header.play.geometry().right() == 7
        grid.set_mark_buttons_visible(True)
        qt_app.processEvents()
        assert abs(box.width() - shown / 2) <= 1
    before = box.width()
    grid.set_mark_buttons_visible(False)
    grid.set_mark_buttons_visible(False)
    qt_app.processEvents()
    assert buttons[0].isVisible()
    assert not buttons[1].isVisible() and not buttons[2].isVisible()
    assert box.width() > before
    assert curves(cells(grid)[0, 0]) == [curve]
    assert box.currentText() == 'Keep' and len(spy) == 0
    grid.set_grid_size(3, 4)
    assert all(not b.isVisible() for b in controls(grid, 3).findChildren(QPushButton)[1:])
    grid.set_mark_buttons_visible(True)
    qt_app.processEvents()
    assert all(b.isVisible() for b in grid.findChildren(QPushButton))
    assert len(grid.findChildren(QPushButton)) == 12


@pytest.mark.parametrize('value', [None, 0, 1, 'False', []])
def test_mark_visibility_strict_bool_and_instance_isolation(grid, qt_app, value):
    with pytest.raises(TypeError, match='set_mark_buttons_visible.*visible'):
        grid.set_mark_buttons_visible(value)
    assert all(b.isVisible() for b in grid.findChildren(QPushButton))
    other = StationPlotGrid()
    try:
        other.set_mark_buttons_visible(False)
        assert all(b.isVisible() for b in grid.findChildren(QPushButton))
    finally:
        other.deleteLater()


@pytest.mark.parametrize('method,args,error,field', [
    ('set_station_name', (-1, 'x'), IndexError, 'column'),
    ('set_station_name', (0, None), TypeError, 'name'),
    ('set_station_name', (True, 'x'), TypeError, 'column'),
    ('configure_plot', (2, 0), IndexError, 'row'),
    ('set_curve_data', (0, 3, []), IndexError, 'column'),
    ('set_heatmap_data', ('0', 0, [[1]]), TypeError, 'row'),
    ('clear_plot', (0, -1), IndexError, 'column'),
])
def test_public_index_diagnostics(grid, method, args, error, field):
    with pytest.raises(error, match=f'{method}.*{field}'):
        getattr(grid, method)(*args, **({'kind': 'curve'} if method == 'configure_plot' else {}))


@pytest.mark.parametrize('size', [(1300, 800), (530, 330), (1220, 330)])
def test_equal_cells_fixed_header_and_synchronized_scroll(grid, qt_app, size):
    grid.set_grid_size(3, 4)
    grid.configure_plot(0, 1, kind='heatmap')
    grid.set_heatmap_data(0, 1, [[1, 2], [3, 4]])
    grid.resize(*size)
    qt_app.processEvents()
    plots = grid.findChild(QScrollArea, 'stationPlotScroll')
    assert plots is not None
    widths = [cell.width() for cell in cells(grid).values()]
    heights = [cell.height() for cell in cells(grid).values()]
    assert min(widths) >= 280 and max(widths) - min(widths) <= 1
    assert min(heights) >= 180 and max(heights) - min(heights) <= 1
    header_y = controls(grid, 0).mapTo(grid, QPoint()).y()
    plots.verticalScrollBar().setValue(plots.verticalScrollBar().maximum())
    plots.horizontalScrollBar().setValue(plots.horizontalScrollBar().maximum())
    qt_app.processEvents()
    assert controls(grid, 0).mapTo(grid, QPoint()).y() == header_y
    for c in range(4):
        head = controls(grid, c)
        cell = cells(grid)[0, c]
        assert head.mapTo(grid, QPoint()).x() == cell.mapTo(grid, QPoint()).x()
        assert head.width() == cell.width()
        assert head.height() == 56
    last = cells(grid)[2, 3]
    bottom_right = last.mapTo(plots.viewport(), last.rect().bottomRight())
    assert plots.viewport().rect().contains(bottom_right)


def test_long_text_elides_without_expanding_columns_or_buttons(grid, qt_app):
    grid.set_grid_size(1, 1)
    grid.resize(320, 300)
    title = 'A very long plot title ' * 30
    station = '很长的工位名称' * 20
    grid.configure_plot(0, 0, kind='curve', title=title)
    grid.set_station_name(0, station)
    qt_app.processEvents()
    name = grid.findChild(QLabel, 'stationName0')
    assert name.toolTip() == station and name.text() != station
    header = cells(grid)[0, 0].header
    assert header.left.toolTip() == title and header.left.text() != title
    assert cells(grid)[0, 0].width() <= 320
    assert all(button.width() == 48 for button in controls(grid, 0).findChildren(QPushButton))


def test_horizontal_wheel_over_header_keeps_body_synchronized(grid, qt_app):
    grid.resize(530, 330)
    qt_app.processEvents()
    header = grid.findChild(QScrollArea, 'stationHeaderScroll')
    plots = grid.findChild(QScrollArea, 'stationPlotScroll')
    point = header.viewport().rect().center()
    event = QWheelEvent(QPointF(point), QPointF(header.viewport().mapToGlobal(point)),
                        QPoint(), QPoint(-120, 0), Qt.NoButton, Qt.NoModifier,
                        Qt.NoScrollPhase, False)
    QCoreApplication.sendEvent(header.viewport(), event)
    qt_app.processEvents()
    assert header.horizontalScrollBar().value() > 0
    assert header.horizontalScrollBar().value() == plots.horizontalScrollBar().value()
    for c in range(3):
        assert controls(grid, c).mapTo(grid, QPoint()).x() == cells(grid)[0, c].mapTo(grid, QPoint()).x()


def test_local_style_resists_host_and_global_pg_options_unchanged(qt_app):
    host = QWidget()
    host.setStyleSheet('''
        QWidget { background: black; color: red; }
        QPushButton { min-width: 150px; max-width: 150px; min-height: 80px; max-height: 80px; }
    ''')
    before = dict(pg.CONFIG_OPTIONS)
    layout = QVBoxLayout(host)
    widget = StationPlotGrid()
    layout.addWidget(widget)
    host.resize(640, 650)
    try:
        host.show()
        qt_app.processEvents()
        header = controls(widget, 0)
        assert header.width() == 280
        assert (header.combo.width(), header.combo.height(), header.combo.y()) == (48, 30, 13)
        host.setStyleSheet(host.styleSheet() + '''
            QComboBox { min-width: 150px; max-width: 150px; min-height: 20px; max-height: 20px; }
        ''')
        qt_app.processEvents()
        assert (header.combo.width(), header.combo.height(), header.combo.y()) == (48, 30, 13)
        assert header.combo.geometry().right() < header.play.x()
        assert all((b.width(), b.height()) == (48, 40) and b.minimumSize() == b.maximumSize() == b.size()
                   for b in widget.findChildren(QPushButton))
        assert controls(widget, 0).grab().toImage().pixelColor(1, 1).name() != '#000000'
        assert pg.CONFIG_OPTIONS == before
    finally:
        host.deleteLater()


def test_header_grid_retention_independence_and_column_state(grid, qt_app):
    grid.set_column_options(0, [('Keep', object())])
    box = combo(grid, 0)
    selected = box.currentData()
    spy = QSignalSpy(grid.column_selection_changed)
    grid.configure_plot(0, 0, kind='curve', title='SPL 趋势', right_text='MIC 1')
    grid.configure_plot(0, 1, kind='heatmap', title='频谱', right_text='MIC 2')
    grid.set_curve_data(0, 0, [{'x': [0, 1], 'y': [2, 3]}])
    kept = cells(grid)[0, 0]
    curve = curves(kept)[0]
    view = kept.plot_widget.viewRange()
    assert grid.set_plot_header(0, 0, 'Updated', 'MIC 3') is None
    assert kept._configuration['title'] == 'Updated'
    assert kept._configuration['right_text'] == 'MIC 3'
    assert curves(kept) == [curve] and kept.plot_widget.viewRange() == view
    assert cells(grid)[0, 1].header.right.toolTip() == 'MIC 2'
    grid.clear_plots()
    assert kept.header.left.toolTip() == 'Updated'
    assert kept.header.right.toolTip() == 'MIC 3'
    grid.set_grid_size(1, 1)
    grid.set_grid_size(3, 4)
    assert cells(grid)[0, 0] is kept
    assert kept.header.right.toolTip() == 'MIC 3'
    assert cells(grid)[0, 1].header.left.toolTip() == cells(grid)[0, 1].header.right.toolTip() == ''
    assert combo(grid, 0) is box and box.currentData() is selected and len(spy) == 0
    other = StationPlotGrid()
    try:
        other.set_plot_header(0, 0, 'Other', 'MIC 4')
        assert kept.header.left.toolTip() == 'Updated'
    finally:
        other.deleteLater()


@pytest.mark.parametrize('method,field', [
    ('configure_plot', 'title'), ('configure_plot', 'right_text'),
    ('set_plot_header', 'left_text'), ('set_plot_header', 'right_text'),
])
def test_grid_header_errors_are_atomic(grid, method, field):
    grid.configure_plot(1, 2, kind='curve', title='Old', right_text='MIC 1')
    grid.set_curve_data(1, 2, [{'x': [0, 1], 'y': [2, 3]}])
    cell = cells(grid)[1, 2]
    curve, = curves(cell)
    config, view = cell._configuration, cell.plot_widget.viewRange()
    kwargs = ({'kind': 'heatmap', 'title': 'Changed', 'right_text': 'Changed'}
              if method == 'configure_plot' else {'left_text': 'Changed', 'right_text': 'Changed'})
    kwargs[field] = None
    with pytest.raises(TypeError, match=rf'{method}.*\(1, 2\).*{field}'):
        getattr(grid, method)(1, 2, **kwargs)
    assert cell._configuration is config and cell.kind == 'curve'
    assert cell.header.left.toolTip() == 'Old' and cell.header.right.toolTip() == 'MIC 1'
    assert curves(cell) == [curve] and cell.plot_widget.viewRange() == view


@pytest.mark.parametrize('row,column,error', [(True, 0, TypeError), (0, '0', TypeError), (-1, 0, IndexError), (0, 3, IndexError)])
def test_header_setter_index_diagnostics(grid, row, column, error):
    with pytest.raises(error, match='set_plot_header.*(row|column)'):
        grid.set_plot_header(row, column, 'Left', 'Right')



def test_subheader_grid_lifecycle_isolation_and_column_state(grid, qt_app):
    grid.set_column_options(0, [('Keep', object())])
    box = combo(grid, 0)
    selected = box.currentData()
    spy = QSignalSpy(grid.column_selection_changed)
    grid.configure_plot(0, 0, kind='curve', title='Title', right_text='MIC 1', subheader_left_text='dB(A)', subheader_first_half_text='正转', subheader_second_half_text='反转')
    grid.configure_plot(0, 1, kind='heatmap', subheader_left_text='kHz')
    grid.set_curve_data(0, 0, [{'x': [0, 1], 'y': [2, 3]}])
    kept = cells(grid)[0, 0]
    curve = curves(kept)[0]
    view = kept.plot_widget.viewRange()
    assert grid.set_plot_subheader(0, 0, 'unit', 'one', 'two') is None
    assert curves(kept) == [curve] and kept.plot_widget.viewRange() == view
    assert kept.header.left.toolTip() == 'Title'
    assert cells(grid)[0, 1].subheader.left.toolTip() == 'kHz'
    grid.clear_plots()
    grid.set_grid_size(1, 1)
    grid.set_grid_size(3, 4)
    assert cells(grid)[0, 0] is kept and kept.subheader.second_half.toolTip() == 'two'
    assert all((not label.toolTip() for label in (cells(grid)[0, 1].subheader.left, cells(grid)[0, 1].subheader.first_half, cells(grid)[0, 1].subheader.second_half)))
    assert combo(grid, 0) is box and box.currentData() is selected and (len(spy) == 0)
    other = StationPlotGrid()
    try:
        other.set_plot_subheader(0, 0, 'other')
        assert kept.subheader.left.toolTip() == 'unit'
    finally:
        other.deleteLater()


@pytest.mark.parametrize('field', ['left_text', 'first_half_text', 'second_half_text'])
def test_grid_subheader_atomic_diagnostics(grid, field):
    grid.configure_plot(1, 2, kind='curve', title='Old', subheader_second_half_text='old')
    grid.set_curve_data(1, 2, [{'x': [0, 1], 'y': [2, 3]}])
    cell = cells(grid)[1, 2]
    config = cell._configuration
    curve = curves(cell)[0]
    kwargs = dict(left_text='new', first_half_text='new', second_half_text='new')
    kwargs[field] = []
    with pytest.raises(TypeError, match=f'set_plot_subheader.*\\(1, 2\\).*{field}'):
        grid.set_plot_subheader(1, 2, **kwargs)
    assert cell._configuration is config and curves(cell) == [curve]
    assert cell.subheader.second_half.toolTip() == 'old'


@pytest.mark.parametrize('row,column,error', [(True, 0, TypeError), (0, '0', TypeError), (-1, 0, IndexError), (0, 3, IndexError)])
def test_subheader_setter_index_diagnostics(grid, row, column, error):
    with pytest.raises(error, match='set_plot_subheader.*(row|column)'):
        grid.set_plot_subheader(row, column, 'unit', 'one', 'two')
