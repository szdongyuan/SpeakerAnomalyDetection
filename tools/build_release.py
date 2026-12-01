"""Build a reproducible production bundle and optionally its per-user installer."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def verify_dependencies():
    for line in (ROOT / "deployment/requirements-win-py312.lock").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        package, version = line.split("==", 1)
        if metadata.version(package) != version:
            raise RuntimeError(f"Build dependency differs from lock: {package}=={version}")
    if sys.version_info[:2] != (3, 12) or sys.platform != "win32":
        raise RuntimeError("Production builds require Windows x64 with Python 3.12")
    import struct
    if struct.calcsize("P") != 8:
        raise RuntimeError("Production builds require 64-bit Python")


def build(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installer", action="store_true")
    parser.add_argument("--iscc", type=Path)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args(argv)
    verify_dependencies()
    sys.path.insert(0, str(ROOT))
    from PyQt5.QtCore import QFile
    from ui.ui_src import ui_resources
    icon = QFile(":/ui/icon/ting.ico")
    if not icon.open(QFile.ReadOnly):
        raise RuntimeError("Compiled application icon is missing")
    (ROOT / "tmp").mkdir(exist_ok=True)
    (ROOT / "tmp/release-icon.ico").write_bytes(bytes(icon.readAll()))
    bundle = ROOT / "dist/release/SpeakerAnomalyDetection"
    if bundle.exists() and not args.rebuild:
        raise RuntimeError("Release bundle exists; explicitly use --rebuild to replace it")
    subprocess.run([sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm", "--distpath", str(ROOT / "dist/release"),
                    "--workpath", str(ROOT / "build/release"), str(ROOT / "deployment/windows.spec")], cwd=ROOT, check=True)
    version = json.loads((ROOT / "deployment/version.json").read_text(encoding="utf-8"))["version"]
    manifest = {"version": version, "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT)),
                "python": sys.version, "dependencies": {}, "hardware_validation": "pending", "files": {}}
    for line in (ROOT / "deployment/requirements-win-py312.lock").read_text(encoding="utf-8").splitlines():
        if "==" in line:
            package, dependency_version = line.split("==", 1)
            manifest["dependencies"][package] = dependency_version
    forbidden = {"TEST_ACCOUNT.json", "system_data.db", "audio_data.db", "last_audio_devices.json"}
    for path in bundle.rglob("*"):
        if path.is_file():
            if path.name in forbidden:
                raise RuntimeError(f"Production bundle contains live or trial data: {path}")
            value = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    value.update(block)
            manifest["files"][path.relative_to(bundle).as_posix()] = value.hexdigest()
    (bundle / "BUILD_INFO.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.copy2(ROOT / "deployment/README.md", bundle / "DEPLOYMENT.md")
    if args.installer:
        candidates = [args.iscc, Path("C:/Program Files (x86)/Inno Setup 6/ISCC.exe"), Path("C:/Program Files/Inno Setup 6/ISCC.exe")]
        compiler = next((path for path in candidates if path and path.is_file()), None)
        if compiler is None:
            raise RuntimeError("Bundle built; install Inno Setup 6.5+ and pass --iscc to compile the installer")
        subprocess.run([str(compiler), f"/DAppVersion={version}", f"/DBundleDir={bundle}", str(ROOT / "deployment/installer.iss")], check=True)
    print(bundle / "SpeakerAnomalyDetection.exe")


if __name__ == "__main__":
    build()
