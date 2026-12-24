"""Build a clean Windows onedir trial bundle without local recordings or databases."""

import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
import hashlib
import secrets
import stat


def build():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.argv[0] = str(root / "main_window_Launcher.py")
    tag = "polarity-cn-20261201"
    destination = root / "dist" / tag
    target = destination / "SpeakerPolarityTest"
    prepare_only = "--prepare-only" in sys.argv
    if target.exists() and "--rebuild" not in sys.argv and not prepare_only:
        raise SystemExit(f"Build destination already exists: {target}; use --rebuild to update this test bundle")
    if not target.resolve().is_relative_to((root / "dist").resolve()):
        raise SystemExit("Build destination is outside the workspace distribution directory")
    if target.exists():
        for path in target.rglob("*"):
            if path.is_file() and not path.is_symlink():
                path.chmod(path.stat().st_mode | stat.S_IWRITE)
    modules = ast.parse((root / "consts/running_consts.py").read_text(encoding="utf-8"))
    entries = next(ast.literal_eval(node.value) for node in modules.body
                   if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODULES_LOAD" for t in node.targets))
    command = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--windowed",
        "--name", "SpeakerPolarityTest", "--distpath", str(destination),
        "--workpath", str(root / "build" / tag), "--specpath", str(root / "tmp" / tag),
        "--icon", str(root / "ui/ui_pic/logo_pic/ting.ico"), "--collect-data", "librosa",
        "--runtime-hook", str(root / "tools/trial_runtime_hook.py")]
    for _, module in entries:
        if module:
            command.extend(["--hidden-import", module])
    for module in ("PySide6", "PySide2", "PyQt6", "torch", "torchvision", "torchaudio", "jax", "jaxlib", "pytest", "IPython", "notebook"):
        command.extend(["--exclude-module", module])
    command.append(str(root / "main_window_Launcher.py"))
    if prepare_only:
        if not (target / "SpeakerPolarityTest.exe").is_file():
            raise SystemExit("--prepare-only requires an existing compiled test executable")
    else:
        subprocess.run(command, cwd=root, check=True)
    config_dir = target / "ui/ui_config"
    config_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(root / "ui/ui_pic", target / "ui/ui_pic", dirs_exist_ok=True, copy_function=shutil.copyfile,
                    ignore=shutil.ignore_patterns("Thumbs.db", "*.db"))
    from base.core_algorithm.polarity import DEFAULT_POLARITY_CONFIG
    stimulus = dict(total_time=1.0, repeat_times=1, voltage=0.1, voltage_type="RMS",
                    stimulus_method="chirp", stimulus_type="log", start_freq=100,
                    stop_freq=8000, sample_rate=48000, use_custom_stimulus=False)
    detail = dict(stimulus_info=stimulus, stimulus_signal_path=None, load_stimulus_signal_path=None,
                  use_streaming_recording=False, recording_start_delay_ms=100.0)
    name = "极性检测 (POL) 1"
    def trial_sequence(stimulus_detail):
        return [{"seq1": {"acq": {"name": "播放与录制", "mode": "PLAY_AND_RECORD", "detail": stimulus_detail},
            "analysis_list": {"display_sequence": [name], "auto_analysis": True,
                name: dict(DEFAULT_POLARITY_CONFIG, type="POL", golden_sample_checked=True)}}}]

    sequence = trial_sequence(detail)
    step_detail = dict(detail, stimulus_info=dict(stimulus, stimulus_method="step", num_steps=10))
    from base.stimulus_signal.frequency_stepped import generate_frequency_stepped
    stepped = generate_frequency_stepped(sample_rate=48000, min_duration=.03, min_cycles=3,
        frequency_mode="custom_log", start_freq=100, stop_freq=8000, num_steps=10, generate_waveform=False)
    sc_detail = dict(detail, stimulus_info=dict(stepped.metadata,
        voltage=.1, voltage_type="RMS", use_custom_stimulus=False))
    files = {
        "polarity_trial.json": sequence,
        "polarity_step_trial.json": trial_sequence(step_detail),
        "polarity_sc_trial.json": trial_sequence(sc_detail),
        "sequence_config.json": sequence,
        "none_path.json": [],
        "analysis_default_config.json": {"POL": dict(DEFAULT_POLARITY_CONFIG, golden_sample_checked=True)},
        "default_stimulus.json": dict(detail, stimulus_info=dict(stimulus, use_custom_stimulus=True)),
        "sequence_config_registry.json": {"极性试测-扫频": "ui/ui_config/polarity_trial.json",
            "极性试测-步进": "ui/ui_config/polarity_step_trial.json",
            "极性试测-step(sc)": "ui/ui_config/polarity_sc_trial.json",
            "using_config_path": "ui/ui_config/polarity_trial.json"},
        "recorded_number.json": {"product_model": "polarity_trial", "current_recorded_count": 0,
            "scanner_barcode": "", "scanner_barcode_check": False, "datetime": "2026-12-01"},
        "mark_result.json": {"total": 0, "ok": 0, "ng": 0, "not_labels": 0, "datatime": "2026-12-01"},
    }
    for filename, payload in files.items():
        (config_dir / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (config_dir / "tcp_config.txt").write_text("ip = 127.0.0.1\nport = 50000\n", encoding="utf-8")
    ai_config_dir = target / "configs/ai_model_config"
    ai_config_dir.mkdir(parents=True, exist_ok=True)
    for path in root.glob("config*.yml"):
        shutil.copy2(path, target / path.name)
        shutil.copy2(path, ai_config_dir / path.name)
    from base.db_manager import DataSave
    from base.system_intervction.hardware_intervction import get_mac_address
    database = DataSave(str(target / "database/system_data.db"))
    code, message = database.create_system_tables()
    if code != 0:
        raise RuntimeError(message)
    account_file = target / "TEST_ACCOUNT.json"
    credentials = (json.loads(account_file.read_text(encoding="utf-8")) if account_file.exists()
                   else dict(username="polarity_test", password=secrets.token_urlsafe(12), role="Engineer"))
    password_hash = hashlib.sha1((get_mac_address() + credentials["username"] + credentials["password"]).encode("utf-8")).hexdigest()
    database.connection.execute("INSERT OR REPLACE INTO system_info_table(name, value) VALUES (?, ?)",
                                ("current_version", "2026.12.01-POL-cn-trial"))
    database.connection.execute("INSERT OR REPLACE INTO users_table(user_name, password, access_level) VALUES (?, ?, ?)",
        (credentials["username"], password_hash, credentials["role"]))
    database.connection.commit()
    database.close()
    account_file.write_text(json.dumps(credentials, indent=2), encoding="utf-8")
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=root, text=True).strip()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    (target / "BUILD_INFO.json").write_text(json.dumps(dict(branch=branch, commit=commit,
        uncommitted=bool(subprocess.check_output(["git", "diff", "--name-only"], cwd=root).strip()),
        python=sys.version, kind="onedir", hardware_validation="pending"), indent=2), encoding="utf-8")
    shutil.copy2(root / "POLARITY_TESTING.md", target / "POLARITY_TESTING.md")
    print(target / "SpeakerPolarityTest.exe")


if __name__ == "__main__":
    build()
