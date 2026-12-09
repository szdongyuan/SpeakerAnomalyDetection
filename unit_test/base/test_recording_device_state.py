from dataclasses import replace

import pytest

from base.recording_device_state import RecordingDeviceState, recording_device_ref


@pytest.mark.parametrize("device,reference", [
    ({"backend": "vkinging", "machine_id": "A"}, "vkinging:A"),
    ({"name": "Microphone", "hostapi": 0}, None),
    ({"name": "Microphone", "hostapi": 1, "hostapi_name": "MME"}, "sounddevice-api:MME:Microphone"),
    (None, None), ({"backend": "vkinging"}, None),
    ({"name": "Microphone"}, None), ({"name": "Microphone", "hostapi": True}, None),
    ({"backend": "unknown", "name": "Microphone", "hostapi": 0}, None),
])
def test_identity_uses_backend_and_exact_device_reference(device, reference):
    assert recording_device_ref(device) == reference


@pytest.mark.parametrize("state,expected", [
    (RecordingDeviceState(), "未选择输入设备"),
    (RecordingDeviceState("vkinging:B", "Same name", "ready", (0,)), "未选用"),
    (RecordingDeviceState("vkinging:A", "Device A", "preparing"), "正在准备"),
    (RecordingDeviceState("vkinging:A", "Device A", "unavailable"), "设备不可用"),
    (RecordingDeviceState("vkinging:A", "Device A", "ready", (1,)), "通道未勾选或不可用"),
    (RecordingDeviceState("vkinging:A", "Renamed A", "ready", (0,)), ""),
])
def test_binding_status_distinguishes_selection_readiness_and_channel(state, expected):
    binding = {"device_ref": "vkinging:A", "physical_channel_index": 0, "device_name": "Old name"}
    assert state.binding_status(binding) == expected


def test_station_binding_survives_api_reordering_and_rejects_an_api_switch():
    device = {"name": "USB Mic", "hostapi": 1, "hostapi_name": "WASAPI", "physical_channels": [0]}
    binding = RecordingDeviceState.from_device(device).hardware_channels()[0]
    reordered = RecordingDeviceState.from_device({**device, "hostapi": 2})
    switched = RecordingDeviceState.from_device({**device, "hostapi_name": "MME"})
    assert reordered.binding_status(binding) == ""
    assert switched.binding_status(binding) == "未选用"
    legacy = {**binding, "device_ref": "sounddevice:1:USB Mic"}
    for state in (RecordingDeviceState.from_device(device), reordered, switched):
        assert not state.matches(legacy["device_ref"])
        assert state.binding_status(legacy) == "请在硬件设置中选择声卡"
    explicit = RecordingDeviceState.from_device({**device, "hostapi": 2, "explicit_input_selection": True})
    assert explicit.binding_status(legacy) == ""
    assert not explicit.matches("sounddevice:1:Other Mic")
    assert explicit.binding_status({**legacy, "physical_channel_index": 2}) == "通道未勾选或不可用"
    assert replace(reordered, status="preparing").binding_status(legacy) == "正在准备"


def test_offline_device_never_exposes_cached_channels_as_available():
    state = RecordingDeviceState.from_device({
        "backend": "vkinging", "machine_id": "A", "name": "Device A",
        "physical_channels": [0, 1], "available": False,
    })
    assert state.device_ref == "vkinging:A"
    assert state.status == "unavailable"
    assert state.hardware_channels() == []
