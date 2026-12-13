@echo off
chcp 936 >nul
rem AnnoLab launcher
rem 依次尝试 conda 环境 annolab / base，再退回到可用的 python。
rem 只在候选解释器真的能 import PySide6 时才使用，避免命中商店占位符。
setlocal enabledelayedexpansion
set "ENVNAME=annolab"
cd /d "%~dp0"
set "PYEXE="

rem 1) 定位 conda
if defined ANNOLAB_CONDA set "CONDA=%ANNOLAB_CONDA%"
if not defined CONDA for /f "delims=" %%i in ('where conda 2^>nul') do if not defined CONDA set "CONDA=%%i"
if not defined CONDA if exist "%ProgramData%\anaconda3\condabin\conda.bat" set "CONDA=%ProgramData%\anaconda3\condabin\conda.bat"
if not defined CONDA if exist "%USERPROFILE%\anaconda3\condabin\conda.bat" set "CONDA=%USERPROFILE%\anaconda3\condabin\conda.bat"
if not defined CONDA if exist "%USERPROFILE%\miniconda3\condabin\conda.bat" set "CONDA=%USERPROFILE%\miniconda3\condabin\conda.bat"
if not defined CONDA if exist "E:\anaconda3\condabin\conda.bat" set "CONDA=E:\anaconda3\condabin\conda.bat"

rem 2) 在 conda 环境里找可用的解释器
if defined CONDA (
    for %%e in (%ENVNAME% base) do (
        if not defined PYEXE (
            for /f "delims=" %%p in ('"%CONDA%" run -n %%e python -c "import sys;print(sys.executable)" 2^>nul') do (
                if not defined PYEXE (
                    "%%p" -c "import PySide6" >nul 2>nul
                    if not errorlevel 1 set "PYEXE=%%p"
                )
            )
        )
    )
)

rem 3) 没有可用的 conda 环境时，直接找能用的 python
if not defined PYEXE (
    for %%p in (
        "%USERPROFILE%\anaconda3\python.exe"
        "%ProgramData%\anaconda3\python.exe"
        "E:\anaconda3\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    ) do (
        if not defined PYEXE if exist %%p (
            %%p -c "import PySide6" >nul 2>nul
            if not errorlevel 1 set "PYEXE=%%p"
        )
    )
)
if not defined PYEXE (
    for /f "delims=" %%p in ('where python 2^>nul') do (
        if not defined PYEXE (
            echo %%p | findstr /i "WindowsApps" >nul || (
                "%%p" -c "import PySide6" >nul 2>nul
                if not errorlevel 1 set "PYEXE=%%p"
            )
        )
    )
)

if not defined PYEXE goto :nopython

echo [AnnoLab] 使用解释器: !PYEXE!
"!PYEXE!" main.py %*
if errorlevel 1 pause
exit /b 0

:nopython
echo [AnnoLab] 未找到安装了 PySide6 的 Python。
echo          请在 Anaconda Prompt 中执行: conda create -n annolab python=3.10
echo          conda activate annolab ^&^& pip install PySide6 opencv-python numpy
echo          也可手动指定: set ANNOLAB_CONDA=D:\anaconda3\condabin\conda.bat
pause
exit /b 1
