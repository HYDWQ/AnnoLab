@echo off
chcp 936 >nul
rem AnnoLab launcher
rem 优先用 conda 环境 annolab；找不到 conda 时退回 PATH 里的 python。
setlocal
set "ENVNAME=annolab"
cd /d "%~dp0"

rem 1) 环境变量优先：set ANNOLAB_CONDA=D:\anaconda3\Scripts\conda.exe
if defined ANNOLAB_CONDA set "CONDA=%ANNOLAB_CONDA%"

rem 2) 否则从 PATH 里找 conda
if not defined CONDA for /f "delims=" %%i in ('where conda 2^>nul') do if not defined CONDA set "CONDA=%%i"

rem 3) 都没有就试几个常见安装位置
if not defined CONDA if exist "%ProgramData%\anaconda3\Scripts\conda.exe" set "CONDA=%ProgramData%\anaconda3\Scripts\conda.exe"
if not defined CONDA if exist "%ProgramData%\miniconda3\Scripts\conda.exe" set "CONDA=%ProgramData%\miniconda3\Scripts\conda.exe"
if not defined CONDA if exist "%USERPROFILE%\anaconda3\Scripts\conda.exe" set "CONDA=%USERPROFILE%\anaconda3\Scripts\conda.exe"
if not defined CONDA if exist "%USERPROFILE%\miniconda3\Scripts\conda.exe" set "CONDA=%USERPROFILE%\miniconda3\Scripts\conda.exe"
if not defined CONDA if exist "%USERPROFILE%\miniforge3\Scripts\conda.exe" set "CONDA=%USERPROFILE%\miniforge3\Scripts\conda.exe"

if not defined CONDA goto :nopython

"%CONDA%" env list | findstr /r /c:"^%ENVNAME% " >nul
if errorlevel 1 goto :plainpython

"%CONDA%" run -n %ENVNAME% python main.py %*
if errorlevel 1 pause
exit /b 0

:plainpython
echo [AnnoLab] 未找到 conda 环境 %ENVNAME%，改用当前 python 启动。
python main.py %*
if errorlevel 1 pause
exit /b 0

:nopython
echo [AnnoLab] 未找到 conda，尝试直接用 python 启动 ...
where python >nul 2>nul
if errorlevel 1 goto :nothing
python main.py %*
if errorlevel 1 pause
exit /b 0

:nothing
echo [AnnoLab] 未找到 conda 或 python，请先安装 Anaconda 或 Python 3.10+。
echo          也可以手动指定：set ANNOLAB_CONDA=D:\anaconda3\Scripts\conda.exe
pause
exit /b 1
