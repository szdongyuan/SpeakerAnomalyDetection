# Windows 单用户部署与升级

本流程面向单个 Windows 用户。安装包包含 Python 运行时和依赖；目标电脑无需安装 Python。账号登录界面、角色权限、密码计算及 MAC 绑定方式保持原样。

界面主题属于程序内置资源，业务数据导入会复制 `ui/ui_config/` 中的配置。`0.26.12.05` 修复启动顺序导致的界面额外放大，恢复旧版实际使用的字号和控件比例；升级时选择“不迁移”即可继续使用已配置的数据，无需再次导入。

## 目录

| 内容 | 默认位置 |
| --- | --- |
| 程序 | `%LOCALAPPDATA%\Programs\SpeakerAnomalyDetection` |
| 用户部署记录 | `%LOCALAPPDATA%\SpeakerAnomalyDetection\bootstrap.json` |
| 数据库、配置、模型、音频、业务日志和备份 | `%LOCALAPPDATA%\SpeakerAnomalyDetection\data` |

安装配置时可以选择专用的其他本地数据目录，例如 `D:\AcousticData`。整套数据共用一个根目录，保留 `database/`、`ui/ui_config/`、`configs/`、`models/`、`audio_data/` 和 `log/` 结构。不能选安装目录、磁盘根目录或网络共享。数据目录不可用时应重新连接数据盘或恢复原目录，不能新建空库代替历史数据。

## 新电脑首次部署

1. 使用目标 Windows 用户运行安装包。默认按用户安装，无需管理员权限。
2. 安装或更新过程中选择是否迁移旧数据。默认“不迁移”：已有部署沿用原数据，新部署配置全新数据；选择“需要迁移”时按下文导入。
3. 程序文件安装后，安装器等待数据配置完成。新部署在此步骤选择数据目录，创建两个数据库和默认配置。
4. 软件不创建管理员，也不要求客户设置用户名或密码。已有账号数据库直接沿用；没有旧数据库时，由交付方另行提供适用于目标电脑的 `system_data.db`，在安装配置步骤选择该文件。校验后事务性导入账号、权限和密码摘要，保留当前系统库中的硬件、校准和其他业务表。
5. 安装配置成功后显示完成页，可启动软件进入原有登录流程。普通启动（包括首次启动）不询问迁移，也不要求设置用户名和密码。通过原界面选择声卡、通道并完成适用的校准。

已有账号的部署继续使用原登录流程。交付数据库仅可用于当前尚无账号的部署，不会替换已有账号；已有账号的管理仍通过原权限流程。交付方需按原 MAC 绑定规则准备适用于目标电脑的账号数据库，软件不会修改该规则。

安装完成页可以取消勾选启动软件。如果安装配置取消或失败，程序文件保留，完成页说明需要重新运行安装包，且不会自动启动软件。普通启动不会补做配置；未完成配置时会提示重新运行安装包。静默安装不询问迁移、不运行交互式配置，也不启动软件；部署人员须通过下方工具显式完成初始化、交付数据库导入和必要升级。

驱动按实际硬件交付：USB 声卡、ASIO 和其他厂商驱动独立检查与安装。软件安装和冻结烟测不能代替实际录放及校准验收。

## 导入旧版本数据

先退出旧软件并停止采集，保留原目录。运行安装包，在业务数据页面选择“需要迁移”；程序文件安装后选择旧程序/数据目录，再选择新的空数据目录。导入复制数据库、配置、模型、音频和配套参考文件，转换已知内部路径，校验后才激活新目录。源文件不会被删除。已有部署选择再次迁移时，新目标必须为空；成功后切换部署记录，原业务目录保留，失败或取消时仍使用原部署记录。

同一电脑迁移保留原账号和密码摘要。新电脑不能直接沿用另一台电脑绑定的账号；如需跨机复制业务数据，使用下面的显式业务导入选项，并导入交付方为目标电脑提供的账号数据库。更换设备后核验设备匹配和校准，不能仅按旧设备序号继续测试。

安装界面的迁移允许引用文件缺失：继续复制现有文件，保留全部数据库记录，并在 `import-report.json` 的 `missing_references` 中列出缺失路径。完成后提示缺失数量和报告位置；缺失文件暂时不可用，可稍后按路径补齐。旧根目录中被引用的现有文件（例如 `test_model.keras`）也会收集。数据库损坏、无效配置、文件复制失败等错误仍会停止迁移，保留失败报告和源文件。命令行默认仍严格检查，使用 `--allow-missing-files` 才允许缺失。

如果目标目录已有文件，图形引导会显示该目录的完整路径，并让用户重新选择另一个专用空目录；取消则退出导入。已有内容和失败报告不会被清空或覆盖。原先的失败目标无需删除，可保留用于排查；再次选择非空目录时会继续提示。已发现的导入报告路径也会显示在提示中。

## 升级与恢复

升级前退出软件；新安装包替换程序文件，保留用户部署记录及业务目录。在安装配置步骤检查数据库和配置格式，必要时创建 `backups/<批次>/` 一致快照并升级。已有账号、校准、生产参数、队列、模型和录音不由默认模板覆盖。

每次安装或更新都提供是否迁移旧数据的选择，默认沿用现有数据。普通启动只检查并使用已配置的数据目录，不显示新建/导入或账号创建窗口。记录损坏、目录不可用或数据格式待升级时会提示检查失败，要求修复原目录或重新运行安装包，不会自动迁移、升级或改用空数据。若已配置的目录原先尚无账号，交付方直接放入兼容版本的有效账号数据库后，普通启动可以识别该数据库并进入原有登录流程。

两个数据库各有结构版本；程序版本来自随包的 `deployment/version.json`。旧程序遇到不支持的新数据版本会拒绝写入。未完成格式升级保留 `.upgrade.json`；重新运行安装包，在配置步骤恢复完整升级前快照并重新检查，普通启动拒绝使用混合版本。

备份仅复制数据库、配置和可能修改的元数据，不在每次升级时复制全部历史音频。它是升级恢复点，不是完整灾备；定期另行备份整个业务数据目录和外部引用文件。备份不会自动清理。

显式恢复会替换备份中覆盖的数据库/配置。新版本已经产生业务记录时，先保存当前完整数据，再由部署人员确定恢复方式；不能直接覆盖而丢弃新增记录。

## 开发与部署人员命令

以下示例使用源码环境；安装后的成品使用同目录的 `SpeakerDeployment.exe` 替换 `.venv/Scripts/python.exe tools/configure_deployment.py`，不需要 Python。部署工具只接受交付数据库文件，不设置用户名或密码。Windows 成品也提供“首次部署配置”快捷方式，或运行 `SpeakerAnomalyDetection.exe --configure-deployment`。

```powershell
# 初始化默认数据目录，并导入另行交付的账号数据库。
.venv/Scripts/python.exe tools/configure_deployment.py
.venv/Scripts/python.exe tools/configure_deployment.py --account-database D:/Delivery/system_data.db

# 首次选择自定义业务根目录。
.venv/Scripts/python.exe tools/configure_deployment.py --data-root D:/AcousticData

# 同机导入或迁移整个根目录：停止旧软件，目标必须为空。
.venv/Scripts/python.exe tools/configure_deployment.py --data-root D:/AcousticData --import-from D:/OldApplication

# 允许缺失文件；已有部署改用另一来源时显式增加 --replace-deployment，原数据保留。
.venv/Scripts/python.exe tools/configure_deployment.py --data-root D:/NewAcousticData --import-from D:/OldApplication --allow-missing-files --replace-deployment

# 跨机业务导入：明确排除旧账号，使用交付方提供的目标电脑账号数据库。
.venv/Scripts/python.exe tools/configure_deployment.py --data-root D:/AcousticData --import-from D:/OldApplication --business-only --allow-missing-files --account-database D:/Delivery/system_data.db

# 显式恢复同一数据目录中的迁移快照；先保存新增业务数据。
.venv/Scripts/python.exe tools/configure_deployment.py --restore-backup D:/AcousticData/backups/BATCH_ID --confirm-restore

# 原目录已在外部完整移动、原位置不再存在时，显式重新定位。
.venv/Scripts/python.exe tools/configure_deployment.py --data-root E:/AcousticData --relocate
```

源码运行的目录也按单用户方案解析，不依赖启动工作目录。`SPEAKER_USER_ROOT` 和 `SPEAKER_DATA_ROOT` 仅用于隔离诊断/测试或部署人员明确指定环境；普通安装不需要这些环境变量。测试若将数据放在源码目录的 `tmp/` 下，还需设置 `SPEAKER_TEST_MODE=1`；该例外在冻结成品中无效。

## 正式构建

验证目标为 Windows 10/11 x64、CPython 3.12。使用干净环境安装锁定依赖，按下列流程构建。`deployment/defaults/` 是受版本管理的干净模板，不从打包机现场数据取默认值；未指定交付模型时，安装后由用户导入/训练模型。

绘图库固定为 PyQtGraph 0.13.7。自适应波形组件使用 0.13 系列的数据处理接口，0.12.4 不会执行其尾部分组与非有限值保护逻辑。开发和打包环境都应按锁文件安装，构建脚本会检查实际版本。

```powershell
py -3.12 -m venv .venv-release
.venv-release/Scripts/python.exe -m pip install -r deployment/requirements-win-py312.lock
.venv-release/Scripts/python.exe tools/build_release.py

# 安装 Inno Setup 6.5 或更新版本后，同时编译安装包。
.venv-release/Scripts/python.exe tools/build_release.py --rebuild --installer --iscc 'C:/Program Files (x86)/Inno Setup 6/ISCC.exe'
```

输出：`dist/release/SpeakerAnomalyDetection/` 与 `dist/installer/SpeakerAnomalyDetection-Setup-<版本>.exe`。已有输出目录必须明确传 `--rebuild` 才替换。更新版本时修改 `deployment/version.json`；格式变更还需要对应数据库或配置迁移，不能仅提升程序版本。

`BUILD_INFO.json` 记录源码提交、构建环境、文件摘要和待验证的硬件状态。正式包禁止包含现场数据库、最近设备、试用账号文件或明文凭据。试用包构建脚本继续独立使用，不能作为正式安装包的替代。

安装器包含简体中文与英文。中文安装消息文件固定取自 [Inno Setup 6.7.3 源码](https://github.com/jrsoftware/issrc/blob/is-6_7_3/Files/Languages/Unofficial/ChineseSimplified.isl)，保留原作者声明，仅规范化行尾空白；上游原版 SHA-256 为 `7d544b9bb1d142cfa11f2e5d3cc8abe2e55f8e066c5124e3772675aa236e1278`，无需构建机另行下载语言文件。

## 井利 ONNX 模型推理

1. 打开「功能 → AI 模型训练与推理 → 模型管理 → 注册模型」，选择井利目录内的 `.onnx`。同目录需保留原名的 `.onnx.data` 权重。
2. 程序优先查找模型旁的同名 `.yaml` 或 `.yml`，也会查找上级目录和业务目录中的 `configs/ai_model_config`。找不到时可手动选择。配置引用的 `.npz` 统计文件应放在配置旁。
3. 确认名称和备注。输入维度 `176400 x 1` 和输出维度 `2` 自动填写。注册时会将上述四个文件复制到业务目录下的独立模型目录。更改显示名称不影响权重文件名，删除注册只清理本地副本。
4. 返回「基础模型」选择已注册模型。点击「ONNX 音频推理」可多选录音，查看逐条判定与 OK、NG 分数并导出 CSV。点击「停止」会在当前录音处理完后停止，可导出已完成的结果。有标签的数据也可通过「评估」查看准确率与混淆矩阵。ONNX 不提供训练。
5. 在测试序列中添加 AI 分析，选择同一模型和所需通道，保存后即可随录音或导入音频执行判定。推理失败会显示错误并阻止汇总为 OK。

当前支持井利 ConvNeXtV2 双分类导出。程序使用 ONNX Runtime 的 CPU 后端，将音频重采样到 44.1 kHz，取前 4 秒，短音频尾部补零。CQT 使用 640 个频带、每倍频程 64 个频带、最低频率 20.5 Hz、帧移 128 点。与井利旧版的逐频带归一化一致，幅度以固定参考值 1.0 转为 dB，设置 `top_db=None`，再按 NPZ 中各频带的均值与标准差归一化。输入张量为 `1 × 1 × 640 × 1379`。

两个 logits 按 `[OK, NG]` 顺序做 softmax，OK 分数达到配置中的 `inference.acc_req` 时判为 OK。正式使用前请用已知标签的井利录音与原始推理结果核对预处理、输出顺序和阈值。

## 验证

```powershell
# 部署、账号数据库导入及安装/普通启动分流测试。
.venv/Scripts/python.exe -m pytest unit_test/base/test_deployment.py unit_test/base/test_deployment_onboarding.py -q

# 原生 Inno 控件/流程测试；外部进程执行和静默状态用桩替代。
.venv/Scripts/python.exe tools/validate_installer_flow.py --iscc 'C:/Program Files (x86)/Inno Setup 6/ISCC.exe'

# 使用隔离临时目录验证初始化、原账号规则、波形尾部尖峰和主界面，不录放音。
$env:SPEAKER_SMOKE_REPORT = 'D:/checks/deployment-smoke-report.json'
dist/release/SpeakerAnomalyDetection/SpeakerAnomalyDetection.exe --deployment-smoke-test
```

烟测生成 JSON 报告和界面截图，并关闭临时日志后清理测试数据。它不会连接生产库；报告路径由部署人员选择，应位于可写目录。

自动化测试覆盖路径含义、初始化幂等、账号保留、旧数据导入、版本拒绝、备份校验和失败恢复。另在干净电脑检查安装、实际登录、设备选择、录放、分析、模型加载、保存、归档、升级、卸载与重装；记录厂商驱动和实物校准结果。

## 卸载与重装

卸载默认删除程序和快捷方式，保留用户部署记录、自定义业务目录和备份。重装后按原记录继续使用已有数据。需要清理业务数据时，由数据所有者先备份并明确确认清理范围，再手动处理；卸载器不会递归删除用户选择的磁盘目录。
