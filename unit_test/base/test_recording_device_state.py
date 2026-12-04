import pytest

from base.recording_device_state import RecordingDeviceState, recording_device_ref


@pytest.mark.parametrize("device,reference", [
    ({"backend": "vkinging", "machine_id": "A"}, "vkinging:A"),
    ({"name": "Microphone", "hostapi": 0}, "sounddevice:0:Microphone"),
    ({"backend": "sounddevice", "name": "Microphone", "hostapi": 1}, "sounddevice:1:Microphone"),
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
    (RecordingDeviceState("vkinging:A", "Device A", "ready", (1,)), "通道不存在"),
    (RecordingDeviceState("vkinging:A", "Renamed A", "ready", (0,)), ""),
])
def test_binding_status_distinguishes_selection_readiness_and_channel(state, expected):
    binding = {"device_ref": "vkinging:A", "physical_channel_index": 0, "device_name": "Old name"}
    assert state.binding_status(binding) == expected


def test_offline_device_never_exposes_cached_channels_as_available():
    state = RecordingDeviceState.from_device({
        "backend": "vkinging", "machine_id": "A", "name": "Device A",
        "physical_channels": [0, 1], "available": False,
    })
    assert state.device_ref == "vkinging:A"
    assert state.status == "unavailable"
    assert state.hardware_channels() == []
