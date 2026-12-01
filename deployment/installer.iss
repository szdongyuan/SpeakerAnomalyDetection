; Per-user installer. Business data is created by the application, never by Setup.
#ifndef AppVersion
  #define AppVersion "0.26.12.01"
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

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Files]
Source: "{#BundleDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\希听声学检测"; Filename: "{app}\SpeakerAnomalyDetection.exe"
Name: "{group}\首次部署配置"; Filename: "{app}\SpeakerAnomalyDetection.exe"; Parameters: "--configure-deployment"
Name: "{autodesktop}\希听声学检测"; Filename: "{app}\SpeakerAnomalyDetection.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\SpeakerAnomalyDetection.exe"; Description: "Launch application"; Flags: nowait postinstall skipifsilent runasoriginaluser

; No user data directories are installed, overwritten, or recursively deleted.
