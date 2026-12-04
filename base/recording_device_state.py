"""Shared input identity and read-only state for recording and product configuration."""

from dataclasses import dataclass


def recording_device_ref(device):
    if not device:
        return None
    backend = device.get("backend", "sounddevice")
    if backend == "vkinging":
        identity = device.get("machine_id")
        return f"vkinging:{identity}" if isinstance(identity, str) and identity.strip() else None
    if backend == "sounddevice":
        name, hostapi = device.get("name"), device.get("hostapi")
        if isinstance(name, str) and name.strip() and type(hostapi) is int and hostapi >= 0:
            return f"sounddevice:{hostapi}:{name}"
    return None


def recording_device_name(device):
    if not device:
        return ""
    name = device.get("name")
    identity = device.get("machine_id")
    if isinstance(name, str) and name.strip() and not (identity and identity in name):
        return name.strip()
    return ""


@dataclass(frozen=True)
class RecordingDeviceState:
    device_ref: str | None = None
    device_name: str = ""
    status: str = "unselected"
    channels: tuple[int, ...] = ()
    detail: str = ""

    @classmethod
    def from_device(cls, device):
        reference = recording_device_ref(device)
        if reference is None:
            return cls()
        name = recording_device_name(device)
        if device.get("available") is False:
            return cls(reference, name, "unavailable", detail="设备不可用，请检查连接。")
        channels = device.get("physical_channels")
        if channels is None:
            channels = range(int(device.get("max_input_channels", 0)))
        return cls(reference, name, "ready", tuple(channels))

    def hardware_channels(self):
        if self.status != "ready":
            return []
        display_name = self.device_name or "设备名称未提供"
        return [{"device_ref": self.device_ref, "physical_channel_index": index,
                 **({"device_name": self.device_name} if self.device_name else {}),
                 "label": f"{display_name} / 输入通道 {index + 1}"}
                for index in self.channels]

    def binding_status(self, hardware):
        if not hardware["device_ref"]:
            return ""
        if self.status == "unselected":
            return "未选择输入设备"
        if self.device_ref is None:
            return "正在准备" if self.status == "preparing" else "设备不可用"
        if hardware["device_ref"] != self.device_ref:
            return "未选用"
        if self.status != "ready":
            return {"preparing": "正在准备", "unavailable": "设备不可用", "closed": "应用正在退出"}[self.status]
        if hardware["physical_channel_index"] not in self.channels:
            return "通道不存在"
        return ""
