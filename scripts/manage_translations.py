"""Update, validate and compile the application's Qt translation catalog.

Usage: python scripts/manage_translations.py --check
       python scripts/manage_translations.py --update
       python scripts/manage_translations.py --compile --lrelease PATH
"""

import argparse
import ast
import os
import re
import shutil
import string
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "ui/i18n/resources/app_en_US.ts"
# These values remain untranslated in configuration/state. Their consumers
# translate only at the display boundary, so extraction must retain the source.
DYNAMIC_FIELDS = {
    "ui/ui_analysis_config/sound_quality_config_dialog.py": {"tooltips"},
    "ui/sequence/workbench_status.py": {"WorkbenchStatus"},
    "ui/i18n/display.py": {"PLOT_TITLES"},
    "ui/ui_analysis_config/curve_color_config_widget.py": {"_LINE_NAMES"},
    "base/ai/result_summary.py": {"AI_HEADER", "SCORE_LABELS"},
    "base/product_test/config_model.py": {"SIGNAL_TYPES"},
    "consts/acoustic_analysis/curve_style_consts.py": {"CURVE_COLOR_FIELDS", "PRESET_CURVE_COLORS"},
    "consts/running_consts.py": {"MODULES_LOAD"},
    "consts/ui_style_const.py": {"MOTOR_STATION_STATUS_COLORS"},
    "consts/harmonic_detection_consts.py": {"HARMONIC_DETECTION_METHOD_LABELS"},
    "consts/acoustic_analysis/common_consts.py": {"SOUND_QUALITY_ANALYSES", "SUPPORTED_ANALYSIS_ITEMS"},
    "ui/ui_analysis_config/common_widgets.py": {"SEMANTIC_GROUP_TITLES", "OCTAVE_SMOOTHING_LABELS", "DISPLAY_MODES"},
    "ui/ui_analysis_config/fba_config_dialog.py": {"STRATEGY_LABELS"},
    "ui/ui_analysis_config/loudness_config_dialog.py": {"METHOD_VALUE_TO_LABEL", "SPECIFIC_PROFILE_VALUE_TO_LABEL"},
    "ui/ui_analysis_config/fft_config_dialog.py": {"BASELINE_DISPLAY_MODES"},
    "ui/archive_audio_filter_dialog.py": {"_SELECT_FIELDS"},
    "ui/operation_sequence.py": {"SUPPORTED_ACQ_ITEMS"},
    "ui/serial_discrete_input_config_dialog.py": {"NO_PORTS_TEXT"},
    "ui/ui_analysis_config/threshold_config_widget.py": {"MANUAL_SEGMENT_ROW_LABELS"},
    "ui/ui_analysis_config/reference_spectrum_config_dialog.py": {"SMOOTHING_OPTIONS"},
}


def source_messages():
    messages = {}
    paths = [ROOT / "main_window.py", ROOT / "main_window_Launcher.py",
             *sorted((ROOT / "ui").rglob("*.py"))]
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", "")
            index = 1 if name == "QT_TRANSLATE_NOOP" else 0
            if name not in {"tr", "admission_text", "QT_TRANSLATE_NOOP"} or len(node.args) <= index:
                continue
            arg = node.args[index]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                messages.setdefault(arg.value, []).append((path, node.lineno))
    for name, fields in DYNAMIC_FIELDS.items():
        path = ROOT / name
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.ClassDef) and node.name in fields:
                values = [stmt.value for stmt in node.body if isinstance(stmt, ast.Assign)]
            elif isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id in fields for target in node.targets
            ):
                values = [node.value]
            else:
                continue
            for expression in values:
                for value in ast.walk(expression):
                    if isinstance(value, ast.Constant) and isinstance(value.value, str) and re.search(r"[\u4e00-\u9fff]", value.value):
                        messages.setdefault(value.value, []).append((path, value.lineno))
    return messages


def placeholders(text):
    return sorted((field, spec, conversion) for _, field, spec, conversion
                  in string.Formatter().parse(text) if field is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--lrelease", default=shutil.which("lrelease"))
    args = parser.parse_args()
    tree = ET.parse(CATALOG)
    context = tree.find("context")
    existing = {m.findtext("source"): m for m in context.findall("message")}
    messages = source_messages()
    if args.update:
        for source, locations in messages.items():
            message = existing.get(source)
            if message is None:
                message = ET.SubElement(context, "message")
                ET.SubElement(message, "source").text = source
                ET.SubElement(message, "translation", type="unfinished")
            for location in message.findall("location"):
                message.remove(location)
            for path, line in locations:
                ET.SubElement(message, "location", filename=Path(os.path.relpath(path, CATALOG.parent)).as_posix(),
                              line=str(line))
        ET.indent(tree)
        tree.write(CATALOG, encoding="utf-8", xml_declaration=True)
        existing = {m.findtext("source"): m for m in context.findall("message")}
    errors = []
    for source in messages.keys() - existing.keys():
        errors.append(f"Missing source: {source!r}")
    for source, message in existing.items():
        translation = message.find("translation")
        text = translation.text or ""
        if not text or translation.get("type") == "unfinished":
            errors.append(f"Unfinished: {source!r}")
            continue
        if placeholders(source) != placeholders(text):
            errors.append(f"Placeholder mismatch: {source!r}")
        if re.findall(r"%[sd]", source) != re.findall(r"%[sd]", text):
            errors.append(f"Percent placeholder mismatch: {source!r}")
    if errors:
        print("\n".join(errors))
        return 1
    print(f"Validated {len(existing)} translations; {len(messages)} literal source messages")
    if args.compile:
        if not args.lrelease:
            parser.error("Qt lrelease is required; pass --lrelease PATH")
        subprocess.run([args.lrelease, str(CATALOG), "-qm",
                        str(CATALOG.with_suffix(".qm"))], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
