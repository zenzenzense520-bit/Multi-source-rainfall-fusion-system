@echo off
set MYSQL_HOME=D:\MySQL\8.4
set PORT=3307

echo [INFO] Stopping MySQL on port %PORT%...
"%MYSQL_HOME%\bin\mysqladmin.exe" -u root -pmysql84 -h 127.0.0.1 -P %PORT% shutdown
if %ERRORLEVEL% equ 0 (
    echo [OK] MySQL stopped.
) else (
    echo [WARN] Could not stop MySQL gracefully.
)
pause
