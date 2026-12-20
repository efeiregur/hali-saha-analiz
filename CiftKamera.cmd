@echo off
setlocal
cd /d "%~dp0"
set "video=output_videos\CiftKamera_V2\kisa\pilot.mp4"
if /I "%~1"=="tam" goto full
if exist "%video%" goto play
if not exist "models\ball_v2.pt" goto legacy
echo V4 ve Ball V2 ile 6 saniyelik cift kamera ornegi hazirlaniyor...
".venv\Scripts\python.exe" -B -m halisaha.dual_render --short
if errorlevel 1 goto failed
goto play
:legacy
set "video=output_videos\CiftKamera\pilot.mp4"
if exist "%video%" goto play
echo models\ball_v2.pt bulunamadi.
goto failed
:full
set "video=output_videos\CiftKamera_V2\pilot.mp4"
echo Iki kamera icin bir dakikalik pilot hazirlaniyor...
".venv\Scripts\python.exe" -B -m halisaha.dual_source
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -B -m halisaha.dual_render
if errorlevel 1 goto failed
:play
start "" "%video%"
exit /b 0
:failed
echo Pilot olusturulamadi. Yukaridaki hata mesajini kontrol edin.
pause
exit /b 1
