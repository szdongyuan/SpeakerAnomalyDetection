# Deployment validation on 2026-12-01

Latest results: see the PyQtGraph 0.13.7 revalidation dated 2026-12-02 at the end of this record. The 2026-12-01 results below are historical.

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

## PyQtGraph 0.13.7 revalidation on 2026-12-02

The main virtual environment and production dependency lock now use PyQtGraph 0.13.7 with the existing NumPy 1.26.4. `pip check` and the production build's dependency-version check pass. This update supersedes the earlier plotting dependency and installer artifact, while preserving the dated installation/data-retention evidence above.

Upgrading resolves all 24 previous waveform failures. Full regression initially exposed four additional golden dual-plot X-range failures: PyQtGraph's bidirectional range propagation fed a temporary axis-geometry adjustment back into the primary plot. Range restoration now temporarily blocks both ViewBoxes and restores their prior link state in `finally`; normal zoom linking remains active. An asymmetric-axis-width regression covers the trigger without relaxing the existing tests.

| Check | Result |
| --- | --- |
| Waveform and golden dual-plot layout tests | 71 passed |
| Full suite after compatibility fix | 3173 passed, 1 failed, 1 skipped; 3175 collected |
| Remaining failure | Existing `test_mel_is_integrated_into_the_spec_analysis_item` static AST parsing assumption; unchanged in this update |
| Source startup smoke | Passed with PyQtGraph 0.13.7, final partial peak bucket retained, original samples unchanged, existing login verified and main window initialized |
| Clean production build and installer compilation | Passed |
| Frozen startup smoke | Passed with actual bundled PyQtGraph 0.13.7 and final partial peak bucket retained |
| Release integrity after smoke | 1399 recorded files matched, with no modified or unexpected files |
| Independent compatibility review | No P1/P2 findings; link state and user zoom behavior preserved |

Application build source: `8e2650b78e6b18dc7740a128e99400bfd667dc17`, with a clean tracked worktree. Rebuilt installer: `SpeakerAnomalyDetection-Setup-0.26.12.01.exe`, 494747321 bytes, SHA-256 `68d9a13909d3d6be9bbd1666bebdf9f183e1c0e8626a677a9b8cb7aeacecf5b3`. Installer registration/data-retention code is unchanged; the complete install/upgrade/uninstall/reinstall cycle remains recorded under 2026-12-01. Actual target hardware and independent clean-PC acceptance remain release checks.

## Post-install onboarding on 2026-12-02

Version `0.26.12.02` adds a localized installation-completion guide. Without a deployment record, the default checked action opens the existing new-data/import choice and continues to login after configuration. With a deployment record, the action explains that startup will check and reuse the saved business data. The installer only reads the record's presence; damaged records or missing data remain subject to the application's existing refusal and recovery handling. Silent installations do not launch the application.

| Check | Result |
| --- | --- |
| Deployment integration tests, including post-install entry scenarios | 41 passed |
| New-user initialization | Default and custom roots initialized, administrator provisioned before login |
| Existing-user import | Original account hash and user configuration retained; source unchanged |
| Upgrade startup | Saved root reused without first-run dialogs; account and configuration unchanged |
| Cancellation | Cancelling the initial choice, source selection or custom target selection created no data |
| Missing established database | Startup refused without creating an empty replacement; deployment lock released |
| Actual Inno Pascal functions in an isolated harness | 6 passed: English and Chinese with absent, ready and corrupt deployment records |

The Inno harness compiled the production custom messages and onboarding functions, checked the selected action and finished-page text, verified that the record was unchanged, and checked that localized text left room for the launch option without overlapping it. The completion page recalculates text height and launch-option placement; built-in restart instructions are retained when a restart is required. Independent source review found no remaining P1/P2 findings. Rebuilt installer hashes and frozen/installation-cycle results are recorded beside each installer in its build receipt. The earlier full-suite baseline and remaining hardware acceptance requirements still apply.

## Occupied import target recovery on 2026-12-02

An offsite screenshot showed `Import target must be empty; preserve failed imports before retrying`. The source/target paths and any earlier import failure were unavailable, so the original reason for the occupied directory remains unconfirmed. Four isolated GUI regressions reproduced the same exception for existing user files and a preserved failed-import report, both when continuing and cancelling.

Version `0.26.12.03` checks the selected target before publishing the business root or taking locks. An occupied target produces a Chinese explanation with its full path and any existing import-report path, then allows another directory selection or cancellation. Repeated occupied selections remain protected. The importer repeats the check under its lock, so bypassing the GUI or a target becoming occupied after preflight cannot overwrite existing files. Existing deployment records still follow the regular reuse path.

Deployment integration tests: **47 passed**, including six new occupied-target UI/core regressions. Existing file bytes, failed reports and unactivated state were checked explicitly. Independent source review found no P1/P2 findings. This fixes the blocked target-selection flow; missing source references or another original import error still require their own diagnosis using the preserved report. Frozen bundle verification and installer SHA-256 are recorded in the versioned build receipt.

## Installation-only migration and supplied accounts on 2026-12-02

Version `0.26.12.04` supersedes the earlier first-start onboarding and administrator-provisioning flow. Installation/update asks whether to import old data, defaulting to keeping the current deployment. After installing files, Setup waits for `--install-setup` configuration, optionally with `--migrate-data`, before its completion page. Successful configuration enables normal application launch; cancellation or failure explains how to resume through the installer and does not launch the application. Silent installation performs neither interactive configuration nor migration.

Ordinary startup has no migration, data-configuration or account-creation prompts and does not perform data-format upgrades or interrupted-upgrade recovery. A configured compatible database reaches the original login workflow. Unconfigured, missing or outdated data requires installation configuration. No deployment UI or CLI asks for a username/password or creates an administrator: installations without accounts select a separately supplied `system_data.db`. Its users are imported transactionally into an empty account table while retaining the current hardware, calibration and metadata tables. Existing accounts cannot be replaced through this operation. Password hashes and original MAC-bound login behavior remain unchanged.

GUI import continues when referenced files are unavailable, preserving all database records and listing missing paths in the report. Strict import remains the CLI default unless `--allow-missing-files` is supplied. Existing referenced files outside standard directories, including root-level model files, are collected. Corrupt databases/configuration, unsafe links and copy errors still stop import. Import selection is committed only after the full GUI configuration succeeds, preserving an earlier deployment on cancellation or account-database validation failure.

| Check | Result |
| --- | --- |
| Deployment, supplied-account and startup-routing integration tests | 71 passed |
| Offsite missing-file shape | 47 missing audio references and one missing model imported with all records and 48 report entries retained |
| Supplied-account safety | Existing users protected; empty/corrupt/newer supplied databases rejected; hardware/calibration/metadata preserved |
| Cancelled/failed replacement deployment | Previous bootstrap selection retained through account-selection cancellation and validation failure |
| Ordinary startup | No installation/credential prompts; format migration deferred; compatible supplied database recognized |
| Inno control-flow harness | 16 passed across two languages, import/no-import, successful/cancelled/failed configuration and silent installation |
| Source smoke with missing audio/model records | Existing login and main-window initialization passed |
| Independent source review | No remaining P1/P2 findings after pointer-commit and account-table fixes |

`tools/validate_installer_flow.py` compiles the production Pascal logic and messages, with process execution and silent-state queries stubbed. It verifies command routing, waiting for configuration, launch eligibility, default import refusal, cancellation handling and repeatable finished-page layout. It is not an independent interactive-PC acceptance test. Final frozen smoke, packaged-code/integrity checks and installer hashes are recorded in the versioned build receipt. Actual sound-card operation and independent target-PC acceptance remain pending.

## Legacy UI scale regression on 2026-12-02

Version `0.26.12.05` restores the legacy application's actual pixel-size baseline. Comparison with old source `3f9e772` confirmed that the QSS, compiled Qt resources and scale module were unchanged. The deployment launcher created QApplication earlier, however: the old launcher imported custom widgets before application creation and cached a scale of 1.0, while the new ordering calculated scale from screen height. A 2160-pixel screen could therefore change a 20-pixel font to 30 pixels and a 180-pixel button to 270 pixels. This was a startup regression, not a missing migrated theme.

The default project scale is now deterministically 1.0, preserving the existing scaling API while removing screen-height and import-order dependence. Tests cover application present/absent at 720, 1080, 1440 and 2160 screen heights, plus actual custom-control fonts. Existing control-height, count-board splitter and deployment regressions also passed: **119 tests passed**. Source smoke now creates QApplication before importing business UI, matching production, and verifies scale 1.0, 20-pixel control fonts and 180-by-80 count buttons. Login, missing-file startup and main-window initialization passed. Independent review found no P1/P2 issues.

Installer, account and migration behavior remain as described for `0.26.12.04`. Final frozen measurements, source/bundle integrity and installer SHA-256 are recorded in the versioned build receipt.

## Updated develop release on 2026-12-02

Version `0.26.12.06` includes develop commit `855416c8350a3311789b1cd938a707f5b92e45f9`, which preserves scalar polarity fields in the production CSV spool and rebuilt Excel output. The local packaging branch retains the confirmed installation-only migration, supplied-account database workflow, missing-file reports and legacy UI scale fixes.

Related export, deployment, custom-control and layout tests: **264 passed**. Production deployment smoke now exercises CSV spool export and Excel reconstruction using the bundled exporter, checking polarity, result, correlation and delay values in addition to startup, login, missing-file tolerance and legacy control dimensions. Final installer extraction, bundle/source integrity, hashes and transfer ZIP verification are recorded in the versioned build receipt. Physical hardware and independent target-PC acceptance remain pending.
