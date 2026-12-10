"""Voltage fields on product test conditions."""
import re


def validate_input_voltage(voltage):
    if not isinstance(voltage, str):
        raise ValueError("电压必须是文字，可留空")
    # Preserve unit text, positive ranges and negative scientific exponents.
    if re.search(r"(^|[^0-9.eE])[-−－]\s*(?:\d|\.\d)", voltage):
        raise ValueError("电压不能为负值")


def input_voltage_fields(condition):
    result = {}
    if "input_voltage" in condition:
        voltage = condition["input_voltage"]
        if not isinstance(voltage, str):
            raise ValueError("电压必须是文字，可留空")
        result["input_voltage"] = voltage.strip()
    return result
