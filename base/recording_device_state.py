"""Shared input identity and read-only state for recording and product configuration."""

from dataclasses import dataclass
from urllib.parse import quote


def legacy_soundcard_name(ref):
    backend, _, tail = (ref or "").partition(":")
    index, _, name = tail.partition(":")
    return name if backend == "sounddevice" and index.isdecimal() and name else None


def recording_device_ref(device):
    if not device:
        return None
    backend = device.get("backend", "sounddevice")
    if backend == "vkinging":
        identity = device.get("machine_id")
        return f"vkinging:{identity}" if isinstance(identity, str) and identity.strip() else None
    if backend == "sounddevice":
        name, api = device.get("name"), device.get("hostapi_name")
        if isinstance(name, str) and name.strip() and isinstance(api, str) and api.strip():
            return f"sounddevice-api:{quote(api, safe='')}:{name}"
    return None


def compatible_station_refs(refs):
    """A mixed-format binding can only be confirmed against prepared hardware."""
    refs = set(refs)
    if len(refs) <= 1:
        return True
    if len(refs) != 2:
        return False
    parts = dict(ref.split(":", 1) for ref in refs if ":" in ref)
    index, _, old_name = parts.get("sounddevice", "").partition(":")
    api, _, new_name = parts.get("sounddevice-api", "").partition(":")
    return bool(api and index.isdecimal() and new_name and new_name == old_name)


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
    legacy_input_name: str | None = None

    @classmethod
    def from_device(cls, device, *, channels=None):
        reference = recording_device_ref(device)
        if reference is None:
            name = recording_device_name(device)
            return cls(device_name=name, status="unavailable") if name else cls()
        name = recording_device_name(device)
        if device.get("available") is False:
            return cls(reference, name, "unavailable", detail="设备不可用，请检查连接。")
        if channels is None:
            channels = device.get("physical_channels")
        if channels is None:
            channels = range(int(device.get("max_input_channels", 0)))
        # A numeric product binding supplies the name and channel only. The verified
        # selection in Hardware supplies the API; an OS default cannot supply it.
        legacy_name = None
        if reference.startswith("sounddevice-api:") and device.get("explicit_input_selection") is True:
            legacy_name = name
        return cls(reference, name, "ready", tuple(channels), legacy_input_name=legacy_name)

    def matches(self, ref):
        if ref and ref == self.device_ref:
            return True
        return bool(self.legacy_input_name) and legacy_soundcard_name(ref) == self.legacy_input_name

    def hardware_channels(self):
        if self.status != "ready" or self.device_ref is None:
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
        if not self.matches(hardware["device_ref"]):
            if legacy_soundcard_name(hardware["device_ref"]) != self.device_name:
                return "未选用"
            if self.status == "ready":
                return "请在硬件设置中选择声卡"
        if self.status != "ready":
            return {"preparing": "正在准备", "unavailable": "设备不可用", "closed": "应用正在退出"}[self.status]
        if hardware["physical_channel_index"] not in self.channels:
            return "通道未勾选或不可用"
        return ""
