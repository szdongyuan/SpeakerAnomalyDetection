# Windows 单用户部署与升级

本流程面向单个 Windows 用户。安装包包含 Python 运行时和依赖；目标电脑无需安装 Python。账号登录界面、角色权限、密码计算及 MAC 绑定方式保持原样。

## 目录

| 内容 | 默认位置 |
| --- | --- |
| 程序 | `%LOCALAPPDATA%\Programs\SpeakerAnomalyDetection` |
| 用户部署记录 | `%LOCALAPPDATA%\SpeakerAnomalyDetection\bootstrap.json` |
| 数据库、配置、模型、音频、业务日志和备份 | `%LOCALAPPDATA%\SpeakerAnomalyDetection\data` |

首次启动可以选择专用的其他本地数据目录，例如 `D:\AcousticData`。整套数据共用一个根目录，保留 `database/`、`ui/ui_config/`、`configs/`、`models/`、`audio_data/` 和 `log/` 结构。不能选安装目录、磁盘根目录或网络共享。数据目录不可用时应重新连接数据盘或恢复原目录，不能新建空库代替历史数据。

## 新电脑首次部署

1. 使用目标 Windows 用户运行安装包。默认按用户安装，无需管理员权限。
2. 安装完成页保留勾选“立即配置新数据或迁移旧数据”，点击“完成”后进入部署引导。新用户选择“新建数据”，保留默认数据目录或选择专用空目录；已有旧版数据的用户选择“导入旧数据”，按下文迁移。
3. 程序自动创建两个数据库和干净的默认配置。
4. 在目标电脑配置初始管理员；输入用户名和密码并确认密码。密码按当前电脑的原 MAC 绑定规则保存，不写入明文文件。
5. 进入现有登录窗口，选择管理员并登录。通过现有界面选择声卡、通道并完成适用的校准。

已有账号的部署继续使用原登录流程。初始账号工具不能用于重置已有账号；已有账号的管理仍需通过原权限流程。MAC 无法获取时，先修复目标机器网卡环境，再重新启动配置。

安装完成页可以取消勾选启动操作；稍后从快捷方式启动时仍会进入尚未完成的部署流程。取消部署选择不会创建新数据。静默安装不会自动启动软件，首次手动启动时按同一流程配置。

驱动按实际硬件交付：USB 声卡、ASIO 和其他厂商驱动独立检查与安装。软件安装和冻结烟测不能代替实际录放及校准验收。

## 导入旧版本数据

先退出旧软件并停止采集，保留原目录。首次启动选择“导入旧数据”，明确选择旧程序/数据目录，再选择新的空数据目录。导入复制数据库、配置、模型、音频和配套参考文件，转换已知内部路径，校验后才激活新目录。源文件不会被删除。

同一电脑迁移保留原账号和密码摘要。新电脑不能直接沿用另一台电脑绑定的账号；如需跨机复制业务数据，使用下面的显式业务导入选项，然后在目标电脑创建初始账号。更换设备后核验设备匹配和校准，不能仅按旧设备序号继续测试。

迁移失败时保留目标中的 `import-report.json` 和源文件。文件缺失或目标非空时不会激活新数据。修复缺失引用后，选择另一个专用空目标重试，或先人工归档失败目标。

如果目标目录已有文件，图形引导会显示该目录的完整路径，并让用户重新选择另一个专用空目录；取消则退出导入。已有内容和失败报告不会被清空或覆盖。原先的失败目标无需删除，可保留用于排查；再次选择非空目录时会继续提示。已发现的导入报告路径也会显示在提示中。

## 升级与恢复

升级前退出软件；新安装包替换程序文件，保留用户部署记录及业务目录。新版本在开放登录/采集前检查数据库和配置格式，必要时创建 `backups/<批次>/` 一致快照并迁移。已有账号、校准、生产参数、队列、模型和录音不由默认模板覆盖。

检测到现有部署记录时，安装完成页显示“启动软件，沿用现有数据和配置”。启动后直接检查并使用记录中的数据目录，不再显示新建/导入选择。记录损坏或原数据目录不可用时会提示检查失败，不会改用空数据。安装完成页只识别部署记录是否存在，实际完整性检查由程序执行。

两个数据库各有结构版本；程序版本来自随包的 `deployment/version.json`。旧程序遇到不支持的新数据版本会拒绝写入。未完成迁移保留 `.upgrade.json`；下一次启动先恢复完整迁移前快照，再重新检查，禁止使用混合版本。

备份仅复制数据库、配置和可能修改的元数据，不在每次升级时复制全部历史音频。它是升级恢复点，不是完整灾备；定期另行备份整个业务数据目录和外部引用文件。备份不会自动清理。

显式恢复会替换备份中覆盖的数据库/配置。新版本已经产生业务记录时，先保存当前完整数据，再由部署人员确定恢复方式；不能直接覆盖而丢弃新增记录。

## 开发与部署人员命令

以下示例使用源码环境；安装后的成品使用同目录的 `SpeakerDeployment.exe` 替换 `.venv/Scripts/python.exe tools/configure_deployment.py`，不需要 Python。密码通过隐藏输入读取，不能以命令行参数或脚本明文传递。Windows 成品也提供“首次部署配置”快捷方式，或运行 `SpeakerAnomalyDetection.exe --configure-deployment`。

```powershell
# 初始化默认数据目录；需要时单独创建初始管理员。
.venv/Scripts/python.exe tools/configure_deployment.py
.venv/Scripts/python.exe tools/configure_deployment.py --create-admin

# 首次选择自定义业务根目录。
.venv/Scripts/python.exe tools/configure_deployment.py --data-root D:/AcousticData

# 同机导入或迁移整个根目录：停止旧软件，目标必须为空。
.venv/Scripts/python.exe tools/configure_deployment.py --data-root D:/AcousticData --import-from D:/OldApplication

# 跨机业务导入：明确排除旧账号，然后在目标电脑配置管理员。
.venv/Scripts/python.exe tools/configure_deployment.py --data-root D:/AcousticData --import-from D:/OldApplication --business-only --create-admin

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

## 验证

```powershell
# 使用隔离临时目录验证初始化、原账号规则、波形尾部尖峰和主界面，不录放音。
$env:SPEAKER_SMOKE_REPORT = 'D:/checks/deployment-smoke-report.json'
dist/release/SpeakerAnomalyDetection/SpeakerAnomalyDetection.exe --deployment-smoke-test
```

烟测生成 JSON 报告和界面截图，并关闭临时日志后清理测试数据。它不会连接生产库；报告路径由部署人员选择，应位于可写目录。

自动化测试覆盖路径含义、初始化幂等、账号保留、旧数据导入、版本拒绝、备份校验和失败恢复。另在干净电脑检查安装、实际登录、设备选择、录放、分析、模型加载、保存、归档、升级、卸载与重装；记录厂商驱动和实物校准结果。

## 卸载与重装

卸载默认删除程序和快捷方式，保留用户部署记录、自定义业务目录和备份。重装后按原记录继续使用已有数据。需要清理业务数据时，由数据所有者先备份并明确确认清理范围，再手动处理；卸载器不会递归删除用户选择的磁盘目录。
