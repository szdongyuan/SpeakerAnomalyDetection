"""Production onedir build; only versioned deployment inputs are bundled."""

import ast
from pathlib import Path

root = Path(SPECPATH).parent
tree = ast.parse((root / "consts/running_consts.py").read_text(encoding="utf-8"))
modules = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "MODULES_LOAD" for target in node.targets))
hidden = [module for _, module in modules if module]
hidden += ["tools.deployment_smoke", "base.deployment.ui"]
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs
data = collect_data_files("librosa")
data += [(str(root / "translations/app_en_US.qm"), "translations")]
data += [(str(root / "deployment/defaults"), "deployment/defaults")]
data += [(str(root / "deployment" / name), "deployment") for name in ("version.json", "system_schema.sql", "audio_schema.sql")]
analysis = Analysis([str(root / "main_window_Launcher.py")], pathex=[str(root)],
                    binaries=collect_dynamic_libs("onnxruntime"), datas=data, hiddenimports=hidden, hookspath=[], runtime_hooks=[],
                    excludes=["PySide6", "PySide2", "PyQt6", "torch", "torchvision", "torchaudio", "jax", "jaxlib", "pytest", "IPython", "notebook"],
                    noarchive=False)
pyz = PYZ(analysis.pure)
exe = EXE(pyz, analysis.scripts, [], exclude_binaries=True, name="SpeakerAnomalyDetection",
          console=False, debug=False, strip=False, upx=False,
          icon=str(root / "tmp/release-icon.ico"))
deployment_cli = EXE(pyz, analysis.scripts, [], exclude_binaries=True, name="SpeakerDeployment",
                     console=True, debug=False, strip=False, upx=False,
                     icon=str(root / "tmp/release-icon.ico"))
collection = COLLECT(exe, deployment_cli, analysis.binaries, analysis.datas, strip=False, upx=False, name="SpeakerAnomalyDetection")
