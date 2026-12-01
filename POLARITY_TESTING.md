# Speaker polarity trial

This version compares a single loudspeaker with a known correctly wired golden unit using the same broadband chirp, conventional step or frequency-stepped (step(sc)) signal. The default correlation threshold of 0.8 and residual delay range of +/-5 ms are trial settings, not validated production limits.

## 操作步骤

1. 保留完整程序目录，运行 `SpeakerPolarityTest.exe`。测试包使用独立测试数据库，不包含原项目的录音、硬件校准或账户数据。选择“工程师”，使用程序目录 `TEST_ACCOUNT.json` 中的随机测试账号密码登录；该账号按现有程序机制绑定打包时的本机。
2. 在“硬件”中选择输入麦克风及输出设备，完成适用的输出校准。固定麦克风位置、功放和接线链路，使用单个被测扬声器。
3. 打开“功能 → 测试队列”，选择播放与录制模式，使用宽带扫频、普通步进或 step(sc) 激励。可新增“极性检测 (POL)”分析项，双击配置阈值、残余延迟范围、最低电平和分析窗口。步进信号的分析窗口应覆盖多个频段；只截取一个单频段或存在半周期定位歧义时，仍按“无法判定 / NG”处理。
4. 放入已确认正接的黄金样品，点击“录制黄金样本”，确认正接后录制并保存 JSON，再保存测试队列。JSON 与对应 WAV 应一起保留。
5. 正接测试样品应显示“同极性 / OK”；将同一样品的扬声器接线反接后，应显示“反极性 / NG”。静音、削波或相似度不足显示“无法判定 / NG”。
6. 分别验证阻塞录制和流式录制。记录固定工装下多次正接、反接及正常产品差异的结果，再调整相关度阈值。不得把噪声或无法判定当作正常极性。

新版测试包提供“极性试测-扫频”“极性试测-步进”和“极性试测-step(sc)”三个配置。每种激励需要分别录制黄金样本；修改步进频率、时长、重复次数或步进类型后，也需要重新录制。

少量频点或具有明显周期性的步进组合，即使覆盖多个频段也可能存在定位歧义，此时参考校验会要求更换激励或调整窗口，不能强行判为正常极性。

合入前复查修复版会额外检查允许范围外是否存在更强的延迟匹配，并对最终对齐的有效片段检查最低电平。跨盘保存 JSON 时，WAV 路径使用绝对路径；同盘优先使用相对路径。分析窗口参数限制为 0～3600 秒，阈值 1.000 仅允许浮点舍入量级的比较容差。

Changing the stimulus waveform, sample rate or input channel requires a matching new golden reference. The measurement indicates polarity relative to the golden unit; it does not independently calibrate the absolute polarity of the amplifier, microphone and sound card chain.

TCP and MES retain the existing overall OK/NG protocol. The analysis window shows the reason for NG. Excel's selected POL test output contains polarity, result, correlation, delay and reason. Existing configurations without POL are unaffected.

The optional `SPEAKER_LANGUAGE=en_US` environment variable selects English translations for the new polarity controls; the rest of the application's existing UI keeps its current language.

## Build and diagnostics

Build with the existing project environment from the feature branch:

```powershell
.venv/Scripts/python.exe tools/build_test_exe.py
```

The script creates a new `dist/polarity-release-fixes-20261201/SpeakerPolarityTest` folder and refuses to overwrite an existing bundle unless `--rebuild` is specified. Keep its `_internal` folder alongside the executable. `BUILD_INFO.json` identifies the branch and source commit.

`SpeakerPolarityTest.exe --smoke-test` imports the packaged application modules, checks normal/reversed numerical cases and renders the POL settings without recording or playback. It writes `smoke-report.json` and a settings screenshot in the current directory. Set `SPEAKER_SMOKE_REPORT` to choose another report path.
