# AnnoLab 打包脚本 —— 在 conda 环境中执行
#   powershell -ExecutionPolicy Bypass -File build_exe.ps1
#   换成自己的环境：.\build_exe.ps1 -EnvName annolab
# 产物：dist\AnnoLab\AnnoLab.exe（整个 dist\AnnoLab 目录拷到目标机器即可运行）
param(
    [string]$EnvName = "base",
    [string]$Conda = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

# 没显式传 -Conda 就自己找：环境变量 > PATH > 当前解释器前缀 > 常规安装位置 > 各盘根目录
if (-not $Conda) {
    if ($env:ANNOLAB_CONDA) { $Conda = $env:ANNOLAB_CONDA }
    elseif ($env:CONDA_EXE)  { $Conda = $env:CONDA_EXE }
    elseif ($env:CONDA_PREFIX) {
        $c = Join-Path $env:CONDA_PREFIX "Scripts\conda.exe"
        if (Test-Path $c) { $Conda = $c }
    }
}

if (-not $Conda) {
    $found = Get-Command conda -ErrorAction SilentlyContinue
    if ($found) { $Conda = $found.Source }
}

# 问一下 python 自己装在哪个前缀里（conda 环境里跑这个脚本时最准）
if (-not $Conda) {
    foreach ($pyName in @("python", "python3")) {
        $py = Get-Command $pyName -ErrorAction SilentlyContinue
        if (-not $py) { continue }
        try { $basePrefix = (& $py.Source -c "import sys;print(sys.base_prefix)" 2>$null | Out-String).Trim() }
        catch { $basePrefix = "" }
        if (-not $basePrefix) { continue }
        $roots = @($basePrefix)
        $parent = Split-Path $basePrefix -Parent
        if ((Split-Path $parent -Leaf) -eq "envs") { $roots += (Split-Path $parent -Parent) }
        foreach ($r in $roots) {
            foreach ($rel in @("Scripts\conda.exe", "condabin\conda.bat")) {
                $c = Join-Path $r $rel
                if (Test-Path $c) { $Conda = $c; break }
            }
            if ($Conda) { break }
        }
        if ($Conda) { break }
    }
}

# 常规安装位置
if (-not $Conda) {
    foreach ($p in @(
        "$env:ProgramData\anaconda3\Scripts\conda.exe",
        "$env:ProgramData\miniconda3\Scripts\conda.exe",
        "$env:USERPROFILE\anaconda3\Scripts\conda.exe",
        "$env:USERPROFILE\miniconda3\Scripts\conda.exe",
        "$env:USERPROFILE\miniforge3\Scripts\conda.exe"
    )) { if (Test-Path $p) { $Conda = $p; break } }
}

# 最后扫各盘根目录（很多人装在 D:\、E:\）
if (-not $Conda) {
    foreach ($drive in (Get-PSDrive -PSProvider FileSystem | Select-Object -ExpandProperty Root)) {
        foreach ($name in @("anaconda3", "miniconda3", "miniforge3")) {
            $c = Join-Path (Join-Path $drive $name) "Scripts\conda.exe"
            if (Test-Path $c) { $Conda = $c; break }
        }
        if ($Conda) { break }
    }
}

if (-not $Conda) {
    Write-Host "[AnnoLab] 未找到 conda。请显式指定："
    Write-Host '  .\build_exe.ps1 -Conda "D:\your\anaconda3\Scripts\conda.exe"'
    exit 1
}
Write-Host "使用 conda: $Conda"

Write-Host "[1/4] 检查 PyInstaller ..."
& $Conda run -n $EnvName python -c "import PyInstaller" 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "未安装 PyInstaller，正在安装 ..."
    & $Conda run -n $EnvName python -m pip install pyinstaller
}

Write-Host "[2/4] 定位 Qt 运行库 ..."
# Anaconda 把 Qt / shiboken 的 DLL 放在 <env>\Library\bin，PyInstaller 不会自动收集
$prefix = (& $Conda run -n $EnvName python -c "import sys; print(sys.prefix)").Trim()
$libbin = Join-Path $prefix "Library\bin"
Write-Host "    env = $prefix"

$extra = @()
foreach ($pattern in @("shiboken6*.dll", "pyside6*.dll")) {
    Get-ChildItem $libbin -Filter $pattern -ErrorAction SilentlyContinue | ForEach-Object {
        $extra += "--add-binary"; $extra += "$($_.FullName);."
    }
}
foreach ($name in @("Qt6Core", "Qt6Gui", "Qt6Widgets", "Qt6Svg", "Qt6Network", "Qt6DBus", "Qt6PrintSupport")) {
    $dll = Join-Path $libbin "$name.dll"
    if (Test-Path $dll) { $extra += "--add-binary"; $extra += "$dll;." }
}

Write-Host "[3/4] 打包 ..."
$args = @(
    "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed",
    "--name", "AnnoLab",
    "--add-data", "assets;assets",
    "--hidden-import", "PySide6.QtSvg",
    "--hidden-import", "PySide6.QtPrintSupport",
    "--exclude-module", "PyQt5", "--exclude-module", "PyQt6", "--exclude-module", "PySide2",
    "--exclude-module", "tkinter",
    "--exclude-module", "torch", "--exclude-module", "torchvision", "--exclude-module", "torchaudio",
    "--exclude-module", "matplotlib", "--exclude-module", "pandas", "--exclude-module", "scipy"
) + $extra + @("main.py")

& $Conda run -n $EnvName python @args

Write-Host "[4/4] 完成：dist\AnnoLab\AnnoLab.exe"
Write-Host "把整个 dist\AnnoLab 目录拷到目标电脑即可（无需安装 Python）。"
