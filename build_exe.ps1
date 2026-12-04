# AnnoLab 打包脚本 —— 在 conda 环境中执行
#   powershell -ExecutionPolicy Bypass -File build_exe.ps1
#   换成自己的环境：.\build_exe.ps1 -EnvName annolab
# 产物：dist\AnnoLab\AnnoLab.exe（整个 dist\AnnoLab 目录拷到目标机器即可运行）
param(
    [string]$EnvName = "base",
    [string]$Conda = "E:\anaconda3\Scripts\conda.exe"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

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
foreach ($name in @("Qt6Core", "Qt6Gui", "Qt6Widgets", "Qt6Svg", "Qt6Network", "Qt6DBus")) {
    $dll = Join-Path $libbin "$name.dll"
    if (Test-Path $dll) { $extra += "--add-binary"; $extra += "$dll;." }
}

Write-Host "[3/4] 打包 ..."
$args = @(
    "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed",
    "--name", "AnnoLab",
    "--add-data", "assets;assets",
    "--hidden-import", "PySide6.QtSvg",
    "--exclude-module", "PyQt5", "--exclude-module", "PyQt6", "--exclude-module", "PySide2",
    "--exclude-module", "tkinter",
    "--exclude-module", "torch", "--exclude-module", "torchvision", "--exclude-module", "torchaudio",
    "--exclude-module", "matplotlib", "--exclude-module", "pandas", "--exclude-module", "scipy"
) + $extra + @("main.py")

& $Conda run -n $EnvName python @args

Write-Host "[4/4] 完成：dist\AnnoLab\AnnoLab.exe"
Write-Host "把整个 dist\AnnoLab 目录拷到目标电脑即可（无需安装 Python）。"
