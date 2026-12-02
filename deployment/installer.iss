; Per-user installer. Business data is created by the application, never by Setup.
#ifndef AppVersion
  #define AppVersion "0.26.12.04"
#endif
#ifndef BundleDir
  #define BundleDir "..\dist\release\SpeakerAnomalyDetection"
#endif

[Setup]
AppId={{2BB7A6BD-D59B-4DE4-B8F8-0D6FF2456BB7}
AppName=希听声学检测
AppVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\SpeakerAnomalyDetection
DefaultGroupName=希听声学检测
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=..\dist\installer
OutputBaseFilename=SpeakerAnomalyDetection-Setup-{#AppVersion}
Compression=lzma2/fast
SolidCompression=yes
UninstallDisplayIcon={app}\SpeakerAnomalyDetection.exe
CloseApplications=yes
RestartApplications=no
DisableProgramGroupPage=yes
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "chinesesimp"; MessagesFile: "languages\ChineseSimplified.isl"

[CustomMessages]
english.LaunchApplication=Launch application
chinesesimp.LaunchApplication=启动软件
english.MigrationTitle=Business data
chinesesimp.MigrationTitle=业务数据
english.MigrationDescription=Choose whether to import data from an earlier version.
chinesesimp.MigrationDescription=请选择本次安装或更新是否需要迁移旧版本数据。
english.MigrationQuestion=This choice is only shown during installation or update. Normal application startup does not ask to migrate data. Missing files can be listed in the import report while available data and historical records are retained.
chinesesimp.MigrationQuestion=仅在安装或更新时询问迁移，普通启动不会询问。迁移时允许文件缺失，现有数据和历史记录会保留，缺失文件会记录在报告中。
english.KeepCurrentData=Do not import; use existing data or a supplied database
chinesesimp.KeepCurrentData=不迁移：沿用现有数据，或导入交付方提供的新数据库
english.ImportExistingData=Import data from an earlier version during this installation
chinesesimp.ImportExistingData=需要迁移：在本次安装过程中选择旧版本数据目录
english.FinishedReady=Installation and database configuration are complete.%n%nStartup goes directly to the existing login workflow. The software does not create an administrator or ask to set a username or password. Run this installer again if you need to import data later.
chinesesimp.FinishedReady=程序安装及数据库配置已完成。%n%n启动后进入原有登录流程。软件不创建管理员，也不要求设置用户名或密码。以后需要迁移时，请重新运行安装包并选择迁移选项。
english.FinishedMigration=Installation and data import are complete.%n%nAvailable files and historical records were retained. Missing files are listed in the import report. Startup uses the supplied accounts through the existing login workflow, without migration or account-creation prompts.
chinesesimp.FinishedMigration=程序安装和数据迁移已完成。%n%n现有文件和历史记录已保留，缺失文件详见导入报告。启动后使用数据库中的账号进入原有登录流程，不询问迁移或创建账号。
english.FinishedIncomplete=Program files were installed, but database configuration was not completed.%n%nRun this installer again to complete configuration using your existing database or a new database supplied by your delivery team. Normal startup does not configure data or create accounts.
chinesesimp.FinishedIncomplete=程序文件已安装，但数据库配置尚未完成。%n%n请重新运行安装包，使用原数据库或交付方提供的新数据库完成配置。普通启动不配置数据、不创建账号。
english.SetupIncomplete=Data/account configuration was cancelled or failed. Program files are installed and existing data is preserved. Run this installer again to complete configuration.
chinesesimp.SetupIncomplete=数据或账号配置已取消或失败。程序文件已安装，原数据会保留。请重新运行安装包完成配置。

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Files]
Source: "{#BundleDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\希听声学检测"; Filename: "{app}\SpeakerAnomalyDetection.exe"
Name: "{group}\首次部署配置"; Filename: "{app}\SpeakerAnomalyDetection.exe"; Parameters: "--configure-deployment"
Name: "{autodesktop}\希听声学检测"; Filename: "{app}\SpeakerAnomalyDetection.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\SpeakerAnomalyDetection.exe"; Description: "{cm:LaunchApplication}"; Check: CanLaunchApplication; Flags: nowait postinstall skipifsilent runasoriginaluser

; No user data directories are installed, overwritten, or recursively deleted.

[Code]
var
  MigrationPage: TInputOptionWizardPage;
  InstallConfigurationComplete: Boolean;

procedure InitializeWizard;
begin
  MigrationPage := CreateInputOptionPage(wpSelectTasks,
    CustomMessage('MigrationTitle'), CustomMessage('MigrationDescription'),
    CustomMessage('MigrationQuestion'), True, False);
  MigrationPage.Add(CustomMessage('KeepCurrentData'));
  MigrationPage.Add(CustomMessage('ImportExistingData'));
  MigrationPage.Values[0] := True;
end;

function ShouldMigrateData: Boolean;
begin
  Result := False;
  if not WizardSilent then
    if MigrationPage <> nil then
      Result := MigrationPage.Values[1];
end;

function CanLaunchApplication: Boolean;
begin
  Result := InstallConfigurationComplete;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Parameters: String;
  ResultCode: Integer;
begin
  if (CurStep = ssPostInstall) and not WizardSilent then
  begin
    Parameters := '--install-setup';
    if ShouldMigrateData then
      Parameters := Parameters + ' --migrate-data';
    InstallConfigurationComplete := False;
    if ExecAsOriginalUser(ExpandConstant('{app}\SpeakerAnomalyDetection.exe'),
      Parameters, ExpandConstant('{app}'), SW_SHOWNORMAL, ewWaitUntilTerminated, ResultCode) then
      InstallConfigurationComplete := ResultCode = 0;
    if not InstallConfigurationComplete then
      MsgBox(CustomMessage('SetupIncomplete'), mbInformation, MB_OK);
  end;
end;

procedure CurPageChanged(CurPageID: Integer);
var
  RunListTop: Integer;
begin
  if (CurPageID = wpFinished) and not WizardForm.YesRadio.Visible then
  begin
    if not InstallConfigurationComplete then
      WizardForm.FinishedLabel.Caption := CustomMessage('FinishedIncomplete')
    else if ShouldMigrateData then
      WizardForm.FinishedLabel.Caption := CustomMessage('FinishedMigration')
    else
      WizardForm.FinishedLabel.Caption := CustomMessage('FinishedReady');
    { Reflow localized text and keep the launch option below it. }
    WizardForm.AdjustLabelHeight(WizardForm.FinishedLabel);
    RunListTop := WizardForm.FinishedLabel.Top + WizardForm.FinishedLabel.Height + ScaleY(8);
    WizardForm.IncTopDecHeight(WizardForm.RunList, RunListTop - WizardForm.RunList.Top);
  end;
end;
