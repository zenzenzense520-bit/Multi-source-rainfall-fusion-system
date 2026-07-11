@echo off
set MYSQL_HOME=D:\MySQL\8.4
set MYSQL_DATA=D:\MySQL\data
set PORT=3307

echo ============================================
echo   MySQL 8.4.10 - D:\MySQL\8.4
echo   Port: %PORT%  |  Root??: mysql84
echo ============================================

REM Check if MySQL is already running on the port
netstat -ano | findstr ":%PORT% " >nul 2>&1
if %ERRORLEVEL% equ 0 (
    echo [INFO] MySQL is already running on port %PORT%.
    goto CONNECT
)

REM Start MySQL
echo [INFO] Starting MySQL on port %PORT%...
start /B "" "%MYSQL_HOME%\bin\mysqld.exe" --port=%PORT% --mysqlx_port=33071 --shared-memory --shared-memory-base-name=MYSQL84 --basedir=%MYSQL_HOME% --datadir=%MYSQL_DATA% --character-set-server=utf8mb4

REM Wait for startup
timeout /t 5 /nobreak >nul

:VERIFY
"%MYSQL_HOME%\bin\mysql.exe" -u root -pmysql84 --host=127.0.0.1 --port=%PORT% -e "SELECT CONCAT('MySQL ', VERSION(), ' is running!') AS status;" 2>nul
if %ERRORLEVEL% neq 0 (
    echo [INFO] Waiting for MySQL to start...
    timeout /t 3 /nobreak >nul
    goto VERIFY
)

:CONNECT
echo.
echo [OK] Connect using:
echo      mysql -u root -pmysql84 -h 127.0.0.1 -P %PORT%
echo.
echo [NOTE] To stop: run stop_mysql.bat

"%MYSQL_HOME%\bin\mysql.exe" -u root -pmysql84 --host=127.0.0.1 --port=%PORT%
