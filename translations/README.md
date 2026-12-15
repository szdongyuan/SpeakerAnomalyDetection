# 桌面端语言切换

界面支持简体中文和英语，初始语言为简体中文。语言按本机 Windows 用户及应用用户目录保存，同一目录下的业务账号共用一个语言偏好。开发环境可通过 `SPEAKER_USER_ROOT` 隔离。

## 模块职责

| 模块 | 职责 |
| --- | --- |
| `base/language_manager.py` | 读取和原子写入用户目录下 `preferences.json` 的 `language` 字段。提供 `translate()`，管理随 Qt 应用存活的翻译器 |
| `base/font_manager.py` | 英文界面优先使用系统字体 Microsoft YaHei UI。下拉菜单 15px，菜单栏和正文 18px，主要标题 20px，OK/NG 64px 粗体 |
| `ui/language_selector.py` | 通过主菜单的「外观 → 语言设置」（Appearance → Language）选择语言，保存后询问是否重启。默认稍后重启，登录页沿用启动时的语言 |
| `ui/sequence/item_labels.py` | 统一测试队列、配置窗口标题和 Excel 导出选项的分析项名称。仅转换与类型匹配的默认名称和编号，保留原始配置键 |
| `main_window.py` | 检查播放、录制、分析和训练状态，空闲时执行已有关闭与保存流程 |
| `main_window_Launcher.py` | 在部署检查前安装翻译器，主事件循环结束后释放部署锁，按退出码决定是否启动新进程 |
| `translations/app_en_US.ts` 和 `.qm` | 分别作为英文译文源文件和 Qt 运行时资源。正式版通过 `deployment/windows.spec` 包含 `.qm`，试用版脚本未配置此资源 |

## 字体资源

英文界面使用 Windows 系统字体 Microsoft YaHei UI。系统缺少该字体时回退到 Segoe UI。安装包无需附带字体文件。中文版沿用原有字体和字号。

## 交互流程

```mermaid
flowchart TD
    A[外观 → 语言设置 → 选择新语言] --> B{偏好保存成功}
    B -->|否| C[提示错误并恢复选项]
    B -->|是| D{是否立即重启}
    D -->|稍后或关闭弹窗| E[保留本次界面语言]
    D -->|立即| F{有任务运行}
    F -->|是| G[提示任务结束后手动重启] --> E
    F -->|否| H{正常关闭成功}
    H -->|否| E
    H -->|是| I[退出事件循环并释放部署锁]
    I --> J{新进程启动成功}
    J -->|否| K[提示手动启动]
    J -->|是| L[加载偏好及翻译资源]
    E -->|下次启动| L
    L -->|无法读取或资源无效| M[回退到中文]
    L -->|成功| N[按首选语言显示]
```

## 维护与验证

1. 界面固定文案通过 `translate("登录")` 等调用显示，在 `app_en_US.ts` 的 `Speaker` 上下文中维护对应条目。带参数的文本先翻译模板再填值，保留参数编号、格式、换行和必要空格。
2. 选择控件把原始标识存入 `Qt.UserRole`，业务逻辑读取 `currentData()` 或模型的原始值。配置键、数据库字段、通信报文、用户输入及文件路径均保持原值。
3. 使用 Qt 5 的 `lrelease translations/app_en_US.ts -qm translations/app_en_US.qm` 编译资源。运行时无需安装翻译工具。
4. 运行 `python -m pytest -q unit_test/ui/test_language_switch.py unit_test/ui/test_main_window_startup_device_recovery.py`，检查译文与参数一致性、菜单交互和登录页语言、重启保护和异常回退。
5. 发布前在打包程序中双向切换，验证登录、主菜单、序列配置读写、任务中重启拦截及高 DPI 下的文字显示。
