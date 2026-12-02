; Per-user installer. Business data is created by the application, never by Setup.
#ifndef AppVersion
  #define AppVersion "0.26.12.02"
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
english.ConfigureOrMigrate=Configure new data or import existing data now
chinesesimp.ConfigureOrMigrate=立即配置新数据或迁移旧数据
english.LaunchWithExistingData=Launch using existing data and settings
chinesesimp.LaunchWithExistingData=启动软件，沿用现有数据和配置
english.FinishedFresh=Installation is complete.%n%nNext, choose New data for a new deployment, or Import old data to migrate an earlier version. Close the old application before importing. After setup, continue to login.%n%nIf you skip this step, the same guide will appear when you next start the application.
chinesesimp.FinishedFresh=程序安装完成。%n%n接下来，新用户请选择“新建数据”；已有旧版数据的用户请选择“导入旧数据”。导入前请先关闭旧软件。配置完成后进入登录。%n%n如暂不配置，下次启动软件时仍会显示此引导。
english.FinishedExisting=Installation is complete. An existing deployment record was found.%n%nThe application will check and continue using your existing data and settings. You do not need to create data or import it again.
chinesesimp.FinishedExisting=程序安装完成，已检测到现有部署记录。%n%n启动软件后将检查并继续使用原有数据和配置，无需重新新建或导入数据。

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Files]
Source: "{#BundleDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\希听声学检测"; Filename: "{app}\SpeakerAnomalyDetection.exe"
Name: "{group}\首次部署配置"; Filename: "{app}\SpeakerAnomalyDetection.exe"; Parameters: "--configure-deployment"
Name: "{autodesktop}\希听声学检测"; Filename: "{app}\SpeakerAnomalyDetection.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\SpeakerAnomalyDetection.exe"; Description: "{code:GetPostInstallAction}"; Flags: nowait postinstall skipifsilent runasoriginaluser

; No user data directories are installed, overwritten, or recursively deleted.

[Code]
function HasDeploymentRecord: Boolean;
var
  UserRoot: String;
begin
  UserRoot := GetEnv('SPEAKER_USER_ROOT');
  if UserRoot = '' then
    UserRoot := ExpandConstant('{localappdata}\SpeakerAnomalyDetection');
  Result := FileExists(AddBackslash(UserRoot) + 'bootstrap.json');
end;

function GetPostInstallAction(Param: String): String;
begin
  if HasDeploymentRecord then
    Result := CustomMessage('LaunchWithExistingData')
  else
    Result := CustomMessage('ConfigureOrMigrate');
end;

procedure CurPageChanged(CurPageID: Integer);
var
  RunListTop: Integer;
begin
  if (CurPageID = wpFinished) and not WizardForm.YesRadio.Visible then
  begin
    if HasDeploymentRecord then
      WizardForm.FinishedLabel.Caption := CustomMessage('FinishedExisting')
    else
      WizardForm.FinishedLabel.Caption := CustomMessage('FinishedFresh');
    { Reflow localized text and keep the launch option below it. }
    WizardForm.AdjustLabelHeight(WizardForm.FinishedLabel);
    RunListTop := WizardForm.FinishedLabel.Top + WizardForm.FinishedLabel.Height + ScaleY(8);
    WizardForm.IncTopDecHeight(WizardForm.RunList, RunListTop - WizardForm.RunList.Top);
  end;
end;
