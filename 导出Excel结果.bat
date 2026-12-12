@echo off
rem Export the latest fluorescence run to Excel. (Jingjing 2026-10-30)
rem Drag a fluorescence_batch_* folder onto this file to export that run.

setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0export_excel.ps1" -Run "%~1"
