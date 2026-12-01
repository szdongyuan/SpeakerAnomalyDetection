param(
    [ValidateSet('extract', 'merge', 'compile', 'all')][string]$Action = 'all',
    [string]$MsysRoot = 'C:/msys64',
    [string]$Toolchain = 'ucrt64'
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$toolRoot = Join-Path $MsysRoot "$Toolchain/bin"
$localeRoot = Join-Path $repoRoot 'src/locale'
New-Item -ItemType Directory -Force -Path $localeRoot | Out-Null
$template = Join-Path $localeRoot 'messages.pot'
if ($Action -in @('extract', 'all')) {
    $sources = @('base/i18n.py', 'base/polarity_messages.py', 'ui/polarity_analysis_window.py',
        'ui/ui_analysis_config/polarity_config_dialog.py', 'ui/operation_sequence.py', 'ui/sequence/sequence_widget.py')
    & (Join-Path $toolRoot 'xgettext.exe') --language=Python --from-code=UTF-8 --keyword=tr_ --no-location --sort-output --package-name=SpeakerAnomalyDetection --output=$template @sources
    if ($LASTEXITCODE -ne 0) { throw 'gettext extraction failed' }
}
foreach ($language in @('en_US', 'zh_CN')) {
    $catalogDir = Join-Path $localeRoot "$language/LC_MESSAGES"
    New-Item -ItemType Directory -Force -Path $catalogDir | Out-Null
    $catalog = Join-Path $catalogDir 'messages.po'
    if ($Action -in @('merge', 'all')) {
        if (Test-Path -LiteralPath $catalog) {
            & (Join-Path $toolRoot 'msgmerge.exe') --update --backup=none $catalog $template
        } else {
            & (Join-Path $toolRoot 'msginit.exe') --no-translator --locale=$language --input=$template --output-file=$catalog
        }
        if ($LASTEXITCODE -ne 0) { throw 'gettext merge failed' }
    }
    if ($Action -in @('compile', 'all')) {
        $outputFile = Join-Path $catalogDir 'messages.mo'
        & (Join-Path $toolRoot 'msgfmt.exe') --check "--output-file=$outputFile" $catalog
        if ($LASTEXITCODE -ne 0) { throw 'gettext compilation failed' }
    }
}
