"""Measure the space needed by the reachable analysis form layouts."""

from contextlib import contextmanager
from itertools import product

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QSizePolicy, QWidget


VisibilityCase = dict[QWidget, bool]


def _layout_nodes(layout, excluded_sections):
    """Yield mounted widgets and layouts from the leaves up."""
    for index in range(layout.count()):
        item = layout.itemAt(index)
        widget = item.widget()
        if widget is not None:
            if widget in excluded_sections:
                continue
            child_layout = widget.layout()
            if child_layout is not None:
                yield from _layout_nodes(child_layout, excluded_sections)
            yield widget
        elif item.layout() is not None:
            yield from _layout_nodes(item.layout(), excluded_sections)
    yield layout


def _visibility_states(widgets, section_contents, registered_groups):
    groups = [({widget: True for widget in section_contents},)]
    groups.extend(registered_groups)
    for widget in widgets:
        provider = getattr(widget, "opening_visibility_cases", None)
        if provider is not None:
            groups.append(provider())

    mounted = set(widgets)
    eligible_groups = []
    for group in groups:
        cases = tuple(
            {widget: visible for widget, visible in case.items() if widget in mounted}
            for case in group
        )
        if any(cases):
            eligible_groups.append(cases)

    yield {}
    seen = set()
    for combination in product(*eligible_groups):
        combined = {
            widget: visible
            for case in combination
            for widget, visible in case.items()
        }
        visibility = {
            widget: visible
            for widget, visible in combined.items()
            if widget.isHidden() == visible
        }
        key = frozenset(visibility.items())
        if key and key not in seen:
            seen.add(key)
            yield visibility


@contextmanager
def _temporary_visibility(visibility):
    previous = {widget: not widget.isHidden() for widget in visibility}
    try:
        for widget, visible in visibility.items():
            if previous[widget] != visible:
                widget.setVisible(visible)
        yield
    finally:
        for widget, visible in reversed(tuple(previous.items())):
            if widget.isHidden() == visible:
                widget.setVisible(visible)


@contextmanager
def _natural_minimum_heights(widgets):
    # The scroll layout raises minimum heights for the current mode.
    # Its old heights must not be carried into a different mode.
    changed = {}
    try:
        for widget in widgets:
            base_height = widget.property("_semanticBaseMinimumHeight")
            if (
                base_height is not None
                and base_height < widget.minimumHeight() < widget.maximumHeight()
                and widget.sizePolicy().verticalPolicy() != QSizePolicy.Fixed
            ):
                changed[widget] = widget.minimumHeight()
                widget.setMinimumHeight(base_height)
        yield
    finally:
        for widget, height in changed.items():
            widget.setMinimumHeight(height)


def _invalidate_layout_tree(nodes):
    for node in nodes:
        if isinstance(node, QWidget):
            node.updateGeometry()
        else:
            node.invalidate()


def _viewport_and_scrollbar_width(area):
    viewport = area.maximumViewportSize()
    policy = area.verticalScrollBarPolicy()
    if policy != Qt.ScrollBarAsNeeded:
        return viewport, 0

    try:
        area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        scrollbar_width = viewport.width() - area.maximumViewportSize().width()
    finally:
        area.setVerticalScrollBarPolicy(policy)
    return viewport, scrollbar_width


def _required_increase(existing_width, viewport_height, scrollbar_width, states):
    first = max(existing_width, max(width for width, _ in states))
    for candidate in range(first, first + scrollbar_width):
        if all(
            width + scrollbar_width <= candidate or heights[candidate] <= viewport_height
            for width, heights in states
        ):
            return candidate - existing_width
    return first + scrollbar_width - existing_width


def measure_opening_width_increase(area, layout, sections, section_contents, registered_groups):
    """Return the smallest increase that fits the form in each reachable layout."""
    excluded_sections = {section for section in sections if section.isHidden()}
    if len(excluded_sections) == len(sections):
        return 0

    viewport, scrollbar_width = _viewport_and_scrollbar_width(area)
    nodes = tuple(_layout_nodes(layout, excluded_sections))
    widgets = tuple(dict.fromkeys(node for node in nodes if isinstance(node, QWidget)))
    existing_width = viewport.width()
    states = []
    try:
        with _natural_minimum_heights(widgets):
            for visibility in _visibility_states(widgets, section_contents, registered_groups):
                with _temporary_visibility(visibility):
                    _invalidate_layout_tree(nodes)
                    hint = layout.totalSizeHint()
                    minimum = layout.totalMinimumSize()
                    width = max(hint.width(), minimum.width())
                    height = max(hint.height(), minimum.height())
                    # Only candidates in this range need a height check.
                    start = max(existing_width, width)
                    heights = dict.fromkeys(range(start, start + scrollbar_width), height)
                    if layout.hasHeightForWidth():
                        heights = {
                            candidate: max(height, layout.totalHeightForWidth(candidate))
                            for candidate in heights
                        }
                    states.append((width, heights))
    finally:
        _invalidate_layout_tree(nodes)

    return _required_increase(existing_width, viewport.height(), scrollbar_width, states)
