@echo off
setlocal EnableExtensions EnableDelayedExpansion
title NutriScope
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "NOPAUSE="
set "ARGS="

:collect
if "%~1"=="" goto discover
if /i "%~1"=="nopause" (set "NOPAUSE=1") else (set ARGS=%ARGS% %1)
shift
goto collect

:discover
set "PY="

if exist "%LOCALAPPDATA%\Programs\Python\Python314\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python314\python.exe"

if not defined PY (
  for /f "delims=" %%D in ('dir /b /ad /o-n "%LOCALAPPDATA%\Programs\Python\Python3*" 2^>nul') do (
    if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\%%D\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\%%D\python.exe"
  )
)

if not defined PY (
  for /f "delims=" %%i in ('where python 2^>nul') do (
    if not defined PY (
      echo %%i | findstr /i "WindowsApps" >nul || set "PY=%%i"
    )
  )
)

if not defined PY (
  for /f "delims=" %%i in ('where python3 2^>nul') do (
    if not defined PY (
      echo %%i | findstr /i "WindowsApps" >nul || set "PY=%%i"
    )
  )
)

if not defined PY (
  for /f "delims=" %%i in ('where py 2^>nul') do if not defined PY set "PY=%%i"
)

if not defined PY (
  echo.
  echo   [!!] Python was not found on this computer.
  echo        Install it from https://www.python.org/downloads/
  echo        and tick "Add python.exe to PATH" during setup.
  echo.
  if not defined NOPAUSE pause
  exit /b 1
)

if defined NOPAUSE set "NUTRISCOPE_NOPAUSE=1"

"%PY%" "%~dp0run.py"%ARGS%
set "RC=%ERRORLEVEL%"

if not "%RC%"=="0" (
  if defined NOPAUSE (
    >> "%~dp0nutriscope-error.log" echo [%DATE% %TIME%] exit code %RC%
  ) else (
    echo.
    echo   NutriScope closed with code %RC%.
    pause
  )
)

endlocal & exit /b %RC%