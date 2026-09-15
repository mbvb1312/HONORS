param(
    [string]$Scene,
    [switch]$SkipExisting
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$python = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
$evaluator = Join-Path $PSScriptRoot "evaluate_all.py"
$analyzer = Join-Path $PSScriptRoot "analyze_stride_r_study.py"

$arguments = @(
    $evaluator,
    "--arch",
    "STRIDE_R_POINT,STRIDE_R_SWEPT,STRIDE_R_PURITY,STRIDE_R,STRIDE_CFPT"
)
if ($Scene) {
    $arguments += @("--scene", $Scene)
}
if ($SkipExisting) {
    $arguments += "--skip-existing"
}

& $python @arguments
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

& $python $analyzer
exit $LASTEXITCODE
