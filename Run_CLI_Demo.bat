@echo off
title Smart Dice Board Game - Course Project Demonstration
color 0B
cd /d "%~dp0"
set PYTHONPATH=.
echo =================================================================
echo   SMART DICE BOARD GAME - DEEP REINFORCEMENT LEARNING DEMO
echo =================================================================
echo.
"C:\Users\Dell\.conda\envs\pytgpu\python.exe" demo.py
echo.
echo =================================================================
echo Demonstration finished. Press any key to exit.
echo =================================================================
pause >nul
