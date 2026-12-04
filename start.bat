@echo off
rem AnnoLab launcher
rem 优先使用 conda 环境 annolab；没有该环境时直接用 Anaconda base 的 Python。
setlocal
set "CONDA=E:\anaconda3\Scripts\conda.exe"
set "ENVNAME=annolab"
cd /d "%~dp0"

if not exist "%CONDA%" (
    echo [AnnoLab] 未找到 Anaconda: %CONDA%
    echo 请修改本文件里的 CONDA 路径。
    pause
    exit /b 1
)

"%CONDA%" env list | findstr /r /c:"^%ENVNAME% " >nul
if errorlevel 1 (
    echo [AnnoLab] 未找到 conda 环境 %ENVNAME%，改用 Anaconda base 的 Python 启动。
    "E:\anaconda3\python.exe" main.py %*
) else (
    "%CONDA%" run -n %ENVNAME% python main.py %*
)

if errorlevel 1 pause
