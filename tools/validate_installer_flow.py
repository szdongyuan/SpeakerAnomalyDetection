"""Run production Inno control flow with isolated process-execution stubs."""

import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iscc", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    work = root / "tmp/install-flow-validation"
    work.mkdir(parents=True, exist_ok=True)
    source = (root / "deployment/installer.iss").read_text(encoding="utf-8")
    messages = source.split("[CustomMessages]\n", 1)[1].split("\n[Tasks]", 1)[0]
    code = source.split("[Code]\n", 1)[1]
    code = code.replace("procedure InitializeWizard;", "procedure InitializeProductionWizard;")
    code = code.replace("procedure CurStepChanged(", "procedure ProductionStepChanged(")
    code = code.replace("WizardSilent", "ValidationSilent").replace("ExecAsOriginalUser(", "ValidationExec(").replace("MsgBox(", "ValidationMsgBox(")
    harness = work / "install-flow.iss"
    harness.write_text(f'''[Setup]
AppName=Speaker installation flow validation
AppVersion=1
Uninstallable=no
CreateAppDir=no
DefaultDirName={work / 'mock-application'}
PrivilegesRequired=lowest
OutputDir={work}
OutputBaseFilename=install-flow
DisableWelcomePage=yes
DisableReadyPage=yes
DisableFinishedPage=yes
WizardStyle=modern
[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "chinesesimp"; MessagesFile: "{root / 'deployment/languages/ChineseSimplified.isl'}"
[CustomMessages]
{messages}
[Code]
var
  ExecutionCount, NotificationCount: Integer;
  ExecutedParameters: String;

function ValidationSilent: Boolean;
begin
  Result := GetEnv('VALIDATION_SILENT') = '1';
end;

function ValidationExec(const Filename, Parameters, WorkingDir: String;
  ShowCmd: Integer; Wait: TExecWait; var ResultCode: Integer): Boolean;
begin
  ExecutionCount := ExecutionCount + 1;
  ExecutedParameters := Parameters;
  if Wait <> ewWaitUntilTerminated then
    RaiseException('Installer must wait for configuration');
  ResultCode := StrToInt(GetEnv('VALIDATION_EXIT_CODE'));
  Result := True;
end;

function ValidationMsgBox(const Text: String; Typ: TMsgBoxType; Buttons: Integer): Integer;
begin
  NotificationCount := NotificationCount + 1;
  Result := IDOK;
end;

{code}

procedure InitializeWizard;
begin
  InitializeProductionWizard;
  if not MigrationPage.Values[0] or ShouldMigrateData then
    RaiseException('Default selection must preserve current data');
  MigrationPage.Values[0] := GetEnv('VALIDATION_MIGRATE') <> '1';
  MigrationPage.Values[1] := GetEnv('VALIDATION_MIGRATE') = '1';
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  WantsMigration, ExpectedComplete: Boolean;
  ExpectedParameters, ExpectedText: String;
  PreviousTop, PreviousHeight: Integer;
begin
  if CurStep <> ssPostInstall then
    Exit;
  WantsMigration := GetEnv('VALIDATION_MIGRATE') = '1';
  if ShouldMigrateData <> (WantsMigration and not ValidationSilent) then
    RaiseException('Wrong migration selection');
  ProductionStepChanged(ssPostInstall);
  ExpectedComplete := (not ValidationSilent) and (GetEnv('VALIDATION_EXIT_CODE') = '0');
  if CanLaunchApplication <> ExpectedComplete then
    RaiseException('Incorrect launch eligibility');
  if ValidationSilent then
  begin
    if (ExecutionCount <> 0) or (NotificationCount <> 0) then
      RaiseException('Silent install must not configure or prompt');
  end
  else
  begin
    ExpectedParameters := '--install-setup';
    if WantsMigration then
      ExpectedParameters := ExpectedParameters + ' --migrate-data';
    if (ExecutionCount <> 1) or (ExecutedParameters <> ExpectedParameters) then
      RaiseException('Incorrect installation configuration command');
    if ExpectedComplete and (NotificationCount <> 0) then
      RaiseException('Successful configuration must not show an error');
    if not ExpectedComplete and (NotificationCount <> 1) then
      RaiseException('Incomplete configuration must be explained');
  end;
  if not ExpectedComplete then
    ExpectedText := CustomMessage('FinishedIncomplete')
  else if WantsMigration then
    ExpectedText := CustomMessage('FinishedMigration')
  else
    ExpectedText := CustomMessage('FinishedReady');
  CurPageChanged(wpFinished);
  if WizardForm.FinishedLabel.Caption <> ExpectedText then
    RaiseException('Wrong completion explanation');
  if WizardForm.RunList.Top < WizardForm.FinishedLabel.Top + WizardForm.FinishedLabel.Height then
    RaiseException('Completion text overlaps the launch option');
  if WizardForm.RunList.Height < ScaleY(24) then
    RaiseException('Insufficient launch-option space');
  PreviousTop := WizardForm.RunList.Top;
  PreviousHeight := WizardForm.RunList.Height;
  CurPageChanged(wpFinished);
  if (PreviousTop <> WizardForm.RunList.Top) or (PreviousHeight <> WizardForm.RunList.Height) then
    RaiseException('Repeated layout must not accumulate offsets');
  if not SaveStringToFile(GetEnv('VALIDATION_REPORT'), 'passed', False) then
    RaiseException('Cannot write validation result');
end;
''', encoding="utf-8-sig")
    subprocess.run([str(args.iscc.resolve()), str(harness)], check=True, stdout=subprocess.DEVNULL)
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0
    results = []
    for language in ("english", "chinesesimp"):
        for migrate in (False, True):
            for silent, exit_code in ((False, 0), (False, 2), (False, 1), (True, 0)):
                name = f"{language}-{int(migrate)}-{int(silent)}-{exit_code}"
                report = work / f"{name}.result"
                environment = dict(os.environ, VALIDATION_MIGRATE=str(int(migrate)), VALIDATION_SILENT=str(int(silent)), VALIDATION_EXIT_CODE=str(exit_code), VALIDATION_REPORT=str(report))
                process = subprocess.run([str(work / "install-flow.exe"), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", f"/LANG={language}", f"/LOG={work / (name + '.log')}"], env=environment, startupinfo=startup, timeout=60)
                assert process.returncode == 0, (name, process.returncode)
                assert report.read_text() == "passed", name
                results.append({"language": language, "migrate": migrate, "silent": silent, "configuration_exit": exit_code, "passed": True})
    result = {"success": True, "process_execution": "stubbed", "cases": results}
    (work / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
