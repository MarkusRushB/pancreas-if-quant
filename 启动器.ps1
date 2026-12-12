param([switch]$CheckOnly)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$candidates = [System.Collections.Generic.List[string]]::new()

if ($env:PANCREAS_COLOCALIZATION_PYTHON) {
    $candidates.Add($env:PANCREAS_COLOCALIZATION_PYTHON)
}
$candidates.Add((Join-Path $root 'runtime\python.exe'))
$candidates.Add((Join-Path $env:USERPROFILE 'miniforge3\envs\cellpose_cf\python.exe'))
$candidates.Add((Join-Path $env:USERPROFILE 'anaconda3\envs\cellpose_cf\python.exe'))
$candidates.Add((Join-Path $env:USERPROFILE 'miniconda3\envs\cellpose_cf\python.exe'))

try {
    Get-Command python.exe -ErrorAction Stop | ForEach-Object { $candidates.Add($_.Source) }
} catch {
}

$python = $null
foreach ($candidate in $candidates) {
    if (-not $candidate -or -not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
        continue
    }
    & $candidate -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" 2>$null
    if ($LASTEXITCODE -eq 0) {
        $python = $candidate
        break
    }
}

if (-not $python) {
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show(
        "未找到可用的 Python 3.10+ 环境。`n请安装项目的 cellpose_cf 环境，或设置 PANCREAS_COLOCALIZATION_PYTHON。",
        "四色荧光统计工具",
        'OK',
        'Error'
    ) | Out-Null
    exit 1
}

$vendor = Join-Path $root 'vendor'
if (Test-Path -LiteralPath $vendor) {
    if ($env:PYTHONPATH) {
        $env:PYTHONPATH = "$vendor;$env:PYTHONPATH"
    } else {
        $env:PYTHONPATH = $vendor
    }
}
$env:MPLCONFIGDIR = Join-Path $root 'cache\matplotlib'
New-Item -ItemType Directory -Force -Path $env:MPLCONFIGDIR | Out-Null

$arguments = @(Join-Path $root 'launcher.py')
if ($CheckOnly) {
    $arguments += '--check'
}
& $python @arguments
exit $LASTEXITCODE
