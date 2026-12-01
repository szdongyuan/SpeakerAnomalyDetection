# Deployment validation on 2026-12-01

Application source: `9759e901a8f1acd3129657071a1e1d16574f967c`. Target branch baseline: `61fc42b4d943c8237eecb82914b0350dbfd3812c` (`develop`). The release was built from a clean tracked worktree. Subsequent validation-document commits do not change application code.

## Environment

Windows x64, CPython 3.12.2, PyQt5 5.15.11, TensorFlow 2.17.0, NumPy 1.26.4, SciPy 1.14.1, PyQtGraph 0.12.4, pytest 9.1.1, PyInstaller 6.12.0 and Inno Setup 6.7.3. Dependency versions are recorded in `requirements-win-py312.lock` and the release `BUILD_INFO.json`.

All deployment tests used isolated temporary user/data roots. Existing application accounts, calibration and recordings were not used as test fixtures.

## Automated tests

| Check | Result |
| --- | --- |
| Deployment, file operations and database guards | 50 passed, including 33 new deployment cases |
| Full application suite | 3148 passed, 25 failed, 1 skipped; 3174 collected |
| Untouched develop in a separate exported directory | 3115 passed, 26 failed |
| Comparison of failing test identities | Zero new failures; all 25 current failures also fail on the baseline |
| Python compilation and Git whitespace checks | Passed |
| Original login implementation | `ui/login_window.py` unchanged from develop; target-PC encoder exercised in tests and smoke |

The 25 baseline failures comprise 24 adaptive-waveform tests using APIs/behavior unavailable in the installed PyQtGraph 0.12.4 environment, and `test_mel_is_integrated_into_the_spec_analysis_item`, whose static AST assertion also fails on the untouched base. The full suite is not reported as green. The baseline additionally failed a cross-drive golden-reference case that was skipped in the modified-suite environment; this is not counted as a fixed test.

Reproduction commands, from the repository root:

```powershell
$env:SPEAKER_USER_ROOT = Join-Path (Get-Location) 'tmp/validation-user'
$env:SPEAKER_DATA_ROOT = Join-Path (Get-Location) 'tmp/validation-data'
$env:SPEAKER_TEST_MODE = '1'
$env:QT_QPA_PLATFORM = 'offscreen'
.venv/Scripts/python.exe tools/configure_deployment.py
.venv/Scripts/python.exe -m pytest unit_test/base/test_deployment.py unit_test/base/test_file_ops.py unit_test/base/test_db_manager_directory_guards.py -q
.venv/Scripts/python.exe -m pytest unit_test -q --junitxml=tmp/validation-full.xml
```

Covered deployment boundaries include repeated initialization, existing Engineer-only accounts, unchanged MAC-based password computation, interrupted initialization, corrupt/missing databases and configuration, unsupported newer formats, verified backups, multi-component failure recovery, explicit restore interruption, lock contention, insufficient disk space, legacy-reference conversion, paired golden JSON/WAV files, incomplete-import activation refusal, relative sequence-registry storage and explicit relocation.

## Frozen bundle and installer

| Check | Result |
| --- | --- |
| Production onedir build with a clean PyInstaller cache | Passed |
| Bytecode comparison with current source | All 29 changed packaged components/default-template checks matched |
| Release manifest after frozen smoke | All 1384 recorded files matched; no modified or unexpected files |
| Isolated frozen smoke | Initialization, real existing credential check and main-window rendering passed; no audio I/O |
| Standalone deployment CLI | Initialized isolated data without Python environment configuration |
| Installer compilation | Passed; per-user Inno Setup installer |
| Fresh installation | Passed in an isolated workspace target |
| Same-version covering installation | Preserved the account hash, custom FFT setting, user model and recording |
| Uninstallation | Removed installed binaries and preserved business data and root selection |
| Reinstallation | Reused the selected business root and preserved the same values/files |
| Final test cleanup | Test installation uninstalled; isolated business data and validation logs retained |

The first sandboxed installation attempt could not write the current user's Start menu and uninstall registry entry; Inno Setup rolled it back. The full cycle was then run outside the sandbox against the isolated target and succeeded. This tests the actual installer and its per-user registration, rather than extracting bundle files alone.

Installer: `SpeakerAnomalyDetection-Setup-0.26.12.01.exe`, 493836179 bytes. SHA-256: `61cbbb511285345b1f1d33211d70f3561def4db11352c0d9dfcd117164a35682`.

Source review reported no remaining explicit P1/P2 blockers after fixing the identified initialization, import, path and recovery boundaries.

## Remaining release acceptance

An independent PC without development software, the minimum supported Windows build, vendor sound-card/ASIO drivers, physical recording/playback and hardware calibration still require release acceptance on the actual target hardware. They are not inferred from the headless smoke or this host's installer cycle. See `README.md` for deployment and recovery procedures.
