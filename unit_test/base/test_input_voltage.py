import pytest

from base.input_voltage import validate_input_voltage


@pytest.mark.parametrize("voltage", ["-12", " -0.5V ", "-.5V", "−12V", "－12V", "DC -12V", "12V/-5V"])
def test_negative_input_voltage_is_rejected(voltage):
    with pytest.raises(ValueError, match="电压不能为负值"):
        validate_input_voltage(voltage)


@pytest.mark.parametrize("voltage", ["", "  ", "0", "12", " 230Vac/50Hz ", "110-240Vac", "1e-3V"])
def test_nonnegative_input_voltage_formats_remain_valid(voltage):
    validate_input_voltage(voltage)
