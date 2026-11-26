@echo off
title Smart Dice Board Game - Interactive GUI Demo
cd /d "%~dp0"
set PYTHONPATH=.
echo Starting Smart Dice Board Game GUI Demo...
"C:\Users\Dell\.conda\envs\pytgpu\python.exe" gui_demo.py
if errorlevel 1 pause
