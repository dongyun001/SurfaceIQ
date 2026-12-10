@echo off
title SurfaceIQ Roughness
cd /d "%~dp0"
if "%~1"=="" (
    start "" venv\Scripts\pythonw.exe src\gui_roughness.py
) else (
    start "" venv\Scripts\pythonw.exe src\gui_roughness.py --image "%~1"
)
