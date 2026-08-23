@echo off
setlocal
echo ========================================
echo  fast_core C++ extension build
echo ========================================

cd /d "%~dp0\.."

REM 检查 g++ 是否可用
set GPP=C:\Program Files (x86)\Dev-Cpp\MinGW64\bin\g++.exe
if exist "%GPP%" (
    echo [OK] Found g++: %GPP%
) else (
    echo [FAIL] g++ not found at %GPP%
    exit /b 1
)

REM 检查 Python include
for /f "tokens=*" %%i in ('uv run python -c "import sysconfig; print(sysconfig.get_path('include'))"') do set PYINC=%%i
echo [INFO] Python include: %PYINC%

if not exist "%PYINC%\Python.h" (
    echo [FAIL] Python.h not found
    exit /b 1
)

REM 编译
echo [BUILD] Compiling fast_core.cpp ...
"%GPP%" -std=c++14 -O3 -shared -fPIC -I"%PYINC%" ^
    codes2/cpp_core/fast_core.cpp ^
    -o codes2/cpp_core/fast_core.pyd ^
    -L"C:\Program Files\WindowsApps\PythonSoftwareFoundation.Python.3.11_3.11.2544.0_x64__qbz5n2kfra8p0" ^
    -lpython311

if %ERRORLEVEL% neq 0 (
    echo [FAIL] Compilation failed
    exit /b 1
)

echo [OK] fast_core.pyd built successfully
echo [INFO] Output: codes2/cpp_core/fast_core.pyd

REM 复制到 site-packages 使其可导入
for /f "tokens=*" %%i in ('uv run python -c "import site; print(site.getsitepackages()[0])"') do set SITEPKG=%%i
copy /Y "codes2\cpp_core\fast_core.pyd" "%SITEPKG%\fast_core.pyd" >nul
echo [OK] Copied to %SITEPKG%\fast_core.pyd

endlocal
