@echo off
setlocal
cd /d "%~dp0"

rem ---- find Python ----
set "PY="
set "PYW="
where py >nul 2>nul && (set "PY=py -3" & set "PYW=pyw -3")
if not defined PY (
  where python >nul 2>nul && (set "PY=python" & set "PYW=pythonw")
)
if not defined PY (
  echo.
  echo  Python is not installed.
  echo  Download it from https://www.python.org/downloads/
  echo  and tick "Add python.exe to PATH" during installation.
  echo.
  pause
  exit /b 1
)

rem ---- first run: install the packages once ----
if not exist "%~dp0.deps_ok" (
  echo First run: installing the required packages, please wait...
  %PY% -m pip install --upgrade numpy imageio-ffmpeg || (pause & exit /b 1)
  %PY% -m pip install --upgrade onnxruntime
  %PY% -m pip install --upgrade webrtcvad-wheels
  echo ok> "%~dp0.deps_ok"
)

rem ---- run: no files = window; dropped files = sync them ----
if "%~1"=="" (
  start "" %PYW% "%~dp0subsync.py"
) else (
  %PY% "%~dp0subsync.py" %*
  echo.
  pause
)
