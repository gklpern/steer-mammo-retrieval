@echo off
rem STEER demo: starts a local web server in this folder and opens the browser. Close this window to stop.
rem Uses the python on PATH; set STEER_PYTHON to use another interpreter.
cd /d "%~dp0"
if "%STEER_PYTHON%"=="" set STEER_PYTHON=python
start "" http://127.0.0.1:8765/
"%STEER_PYTHON%" -m http.server 8765 --bind 127.0.0.1
