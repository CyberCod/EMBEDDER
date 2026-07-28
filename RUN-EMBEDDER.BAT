@echo off
setlocal

echo =========================================
echo Running Memory Builder: Processing files...
echo =========================================

python memory_builder.py

echo.
echo =========================================
echo Memory Builder Complete.
echo Output saved to RESULT.jsonl
echo =========================================
pause
