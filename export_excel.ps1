# 导出最新一次运行的结果到 Excel
# 由「导出Excel结果.bat」调用；也可以直接右键用 PowerShell 运行
param([string]$Run = "")

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$condaPy = Join-Path $env:USERPROFILE "miniforge3\envs\cellpose_cf\python.exe"
if (Test-Path $venvPy) {
    $py = $venvPy
} elseif (Test-Path $condaPy) {
    $py = $condaPy
} else {
    $py = "python"
}

$script = Join-Path $PSScriptRoot "app\scripts\make_excel_report.py"

if ($Run -and $Run.Trim() -ne "") {
    & $py $script --run $Run --open
} else {
    & $py $script --open
}

if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "没有生成成功，请检查上方报错信息或依赖环境。" -ForegroundColor Red
    Read-Host "按回车关闭"
} else {
    Write-Host ""
    Write-Host "结果就在 统计结果\ 文件夹里（也放在这次运行的目录下）。" -ForegroundColor Green
    Start-Sleep -Seconds 2
}
