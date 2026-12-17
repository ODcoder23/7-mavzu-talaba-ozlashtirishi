@echo off
setlocal EnableExtensions
title 7-mavzu: Talaba o'zlashtirishini bashorat qilish
rem ==========================================================================
rem  7-mavzu dashboardini bir bosishda ishga tushirish (Windows)
rem    1) Loyiha shu fayl yonida bo'lmasa - GitHub'dan yuklab oladi
rem    2) Python 3.10+ bo'lmasa - Python 3.12 ni o'rnatadi
rem    3) Virtual muhit va kutubxonalarni o'rnatadi (faqat birinchi marta)
rem    4) Dashboardni ishga tushiradi va brauzerda ochadi
rem  Ixtiyoriy: NO_BROWSER=1 bo'lsa brauzer ochilmaydi.
rem ==========================================================================
set "PROJ_NAME=7-mavzu-talaba-ozlashtirishi"
set "REPO_ZIP=https://github.com/ODcoder23/7-mavzu-talaba-ozlashtirishi/archive/refs/heads/main.zip"
set "PY_URL=https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe"
set "PORT=8501"
set "APP_URL=http://localhost:8501"
set "PS=powershell -NoProfile -ExecutionPolicy Bypass -Command"

echo.
echo  ==============================================================
echo    7-mavzu: Talaba o'zlashtirishini bashorat qilish
echo    Dashboard avtomatik ishga tushirilmoqda...
echo  ==============================================================
echo.

rem ---------- 1. Loyiha papkasi ----------
set "PARENT=%~dp0"
if "%PARENT:~-1%"=="\" set "PARENT=%PARENT:~0,-1%"
set "PROJ=%PARENT%\%PROJ_NAME%"
if exist "%PARENT%\app\dashboard.py" set "PROJ=%PARENT%"
if exist "%PROJ%\app\dashboard.py" goto :have_project
call :download_project || goto :fail
:have_project
echo [1/4] Loyiha: %PROJ%
cd /d "%PROJ%" || goto :fail

rem ---------- 2. Python ----------
if exist ".venv\Scripts\python.exe" goto :have_venv
set "PYEXE="
for %%V in (3.12 3.13 3.11 3.14 3.10) do if not defined PYEXE call :try_launcher -%%V
if not defined PYEXE call :try_launcher -3
if not defined PYEXE call :try_python_cmd
for %%V in (312 313 311 314 310) do if not defined PYEXE call :try_exe "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"
if not defined PYEXE call :install_python
if not defined PYEXE goto :fail_python
echo [2/4] Python: %PYEXE%

rem ---------- 3. Virtual muhit va kutubxonalar ----------
echo [3/4] Virtual muhit yaratilmoqda...
"%PYEXE%" -m venv .venv || goto :fail
:have_venv
".venv\Scripts\python.exe" -c "import streamlit, sklearn, pandas, plotly, scipy, joblib, openpyxl" >nul 2>&1 && goto :deps_ok
echo [3/4] Kutubxonalar o'rnatilmoqda - faqat birinchi marta, 3-5 daqiqa...
".venv\Scripts\python.exe" -m pip install --upgrade pip --disable-pip-version-check -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt --disable-pip-version-check || goto :fail
:deps_ok
echo [3/4] Kutubxonalar tayyor.

rem ---------- 4. Dashboard ----------
%PS% "try { $null = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 ($env:APP_URL + '/_stcore/health'); exit 0 } catch { exit 1 }" >nul 2>&1 && goto :already_running
if not defined NO_BROWSER start "" /b %PS% "for ($i = 0; $i -lt 300; $i++) { try { $null = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 ($env:APP_URL + '/_stcore/health'); Start-Process $env:APP_URL; break } catch { Start-Sleep -Seconds 1 } }"
echo [4/4] Dashboard ishga tushirilmoqda: %APP_URL%
echo.
echo  Brauzer o'zi ochiladi. Ochilmasa, brauzerga shu manzilni yozing: %APP_URL%
echo  Dashboard ishlab turishi uchun SHU OYNANI YOPMANG.
echo  To'xtatish: shu oynani yoping yoki Ctrl+C bosing.
echo.
".venv\Scripts\python.exe" -m streamlit run app\dashboard.py --server.port %PORT% --server.headless true
goto :end

:already_running
echo [4/4] Dashboard allaqachon ishlab turibdi: %APP_URL%
if not defined NO_BROWSER start "" "%APP_URL%"
timeout /t 5 >nul
goto :end

rem ==========================================================================
:download_project
echo [1/4] Loyiha GitHub'dan yuklab olinmoqda...
set "TMPZIP=%TEMP%\%PROJ_NAME%.zip"
set "TMPEXT=%PARENT%\_%PROJ_NAME%_tmp"
%PS% "$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri $env:REPO_ZIP -OutFile $env:TMPZIP; if (Test-Path $env:TMPEXT) { Remove-Item -Recurse -Force $env:TMPEXT }; Add-Type -AssemblyName System.IO.Compression.FileSystem; [IO.Compression.ZipFile]::ExtractToDirectory($env:TMPZIP, $env:TMPEXT); Move-Item (Join-Path $env:TMPEXT ($env:PROJ_NAME + '-main')) $env:PROJ; Remove-Item -Recurse -Force $env:TMPEXT; Remove-Item -Force $env:TMPZIP"
if exist "%PROJ%\app\dashboard.py" exit /b 0
echo       Loyihani yuklab olib bo'lmadi. Internet aloqasini tekshiring.
exit /b 1

:try_launcher
for /f "usebackq delims=" %%P in (`py %1 -c "import sys; print(sys.executable) if sys.version_info[:2] >= (3, 10) else None" 2^>nul`) do set "PYEXE=%%P"
exit /b 0

:try_python_cmd
for /f "usebackq delims=" %%P in (`python -c "import sys; print(sys.executable) if sys.version_info[:2] >= (3, 10) else None" 2^>nul`) do set "PYEXE=%%P"
exit /b 0

:try_exe
if not exist "%~1" exit /b 0
"%~1" -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" >nul 2>&1 && set "PYEXE=%~1"
exit /b 0

:install_python
echo [2/4] Python 3.10+ topilmadi - Python 3.12 o'rnatilmoqda, 1-3 daqiqa...
where winget >nul 2>&1 && winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
call :try_exe "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if defined PYEXE exit /b 0
echo       python.org saytidan yuklab olinmoqda...
set "PYINST=%TEMP%\python-3.12-installer.exe"
%PS% "$ProgressPreference = 'SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri $env:PY_URL -OutFile $env:PYINST"
if exist "%PYINST%" "%PYINST%" /quiet InstallAllUsers=0 PrependPath=1 Include_test=0 Include_launcher=0
call :try_exe "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
exit /b 0

:fail_python
echo.
echo  XATO: Python o'rnatilmadi. Uni qo'lda o'rnating: https://www.python.org/downloads/
echo  O'rnatishda "Add Python to PATH" belgisini qo'ying, so'ng shu faylni qayta ishga tushiring.
goto :fail_end

:fail
echo.
echo  XATO: ishga tushirib bo'lmadi. Yuqoridagi xabarni o'qing.
:fail_end
echo  Yordam: https://github.com/ODcoder23/7-mavzu-talaba-ozlashtirishi#readme
echo.
pause
exit /b 1

:end
endlocal
