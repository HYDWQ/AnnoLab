@echo off
chcp 936 >nul
rem AnnoLab launcher
rem 依次尝试：显式指定的解释器 -> conda 环境 annolab/base -> 常见安装位置 -> PATH。
rem 每个候选都要真的 import PySide6 才算通过，避免命中应用商店的占位符 python.exe。
setlocal enabledelayedexpansion
set "ENVNAME=annolab"
cd /d "%~dp0"
set "PYEXE="

rem 1) 显式指定优先
if defined ANNOLAB_PYTHON call :try "%ANNOLAB_PYTHON%"

rem 2) 定位 conda
set "CONDA=%ANNOLAB_CONDA%"
if not defined CONDA for /f "delims=" %%i in ('where conda 2^>nul') do if not defined CONDA set "CONDA=%%i"
if not defined CONDA if exist "%ProgramData%\anaconda3\condabin\conda.bat" set "CONDA=%ProgramData%\anaconda3\condabin\conda.bat"
if not defined CONDA if exist "%ProgramData%\miniconda3\condabin\conda.bat" set "CONDA=%ProgramData%\miniconda3\condabin\conda.bat"
if not defined CONDA if exist "%USERPROFILE%\anaconda3\condabin\conda.bat" set "CONDA=%USERPROFILE%\anaconda3\condabin\conda.bat"
if not defined CONDA if exist "%USERPROFILE%\miniconda3\condabin\conda.bat" set "CONDA=%USERPROFILE%\miniconda3\condabin\conda.bat"
if not defined CONDA if exist "E:\anaconda3\condabin\conda.bat" set "CONDA=E:\anaconda3\condabin\conda.bat"

rem 3) 在 conda 环境里找
if defined CONDA if not defined PYEXE for %%e in (%ENVNAME% base) do call :tryenv "%%e"

rem 4) 常见安装位置
if not defined PYEXE for %%p in (
    "%USERPROFILE%\anaconda3\python.exe"
    "%ProgramData%\anaconda3\python.exe"
    "E:\anaconda3\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
) do call :try "%%~p"

rem 5) 最后扫 PATH
if not defined PYEXE for /f "delims=" %%p in ('where python 2^>nul') do call :try "%%~p"

if not defined PYEXE goto :nopython
echo [AnnoLab] 使用解释器: !PYEXE!
"!PYEXE!" main.py %*
if errorlevel 1 pause
exit /b 0

rem ---------------------------------------------------------------------------
:tryenv
rem %~1 = conda 环境名
if defined PYEXE exit /b 0
for /f "delims=" %%q in ('"%CONDA%" run -n %~1 python -c "import sys;print(sys.executable)" 2^>nul') do call :try "%%~q"
exit /b 0

:try
rem %~1 = 候选解释器路径
if defined PYEXE exit /b 0
if "%~1"=="" exit /b 0
if not exist "%~1" exit /b 0
echo %~1 | findstr /i /c:"WindowsApps" >nul && exit /b 0
"%~1" -c "import PySide6" >nul 2>nul
if errorlevel 1 exit /b 0
set "PYEXE=%~1"
exit /b 0

:nopython
echo [AnnoLab] 未找到安装了 PySide6 的 Python。
echo          建议在 Anaconda Prompt 中执行:
echo            conda create -n annolab python=3.10 -y
echo            conda activate annolab ^&^& pip install PySide6 opencv-python numpy
echo          或手动指定 conda:
echo            set ANNOLAB_CONDA=D:\anaconda3\condabin\conda.bat
pause
exit /b 1
