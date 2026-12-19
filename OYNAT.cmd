@echo off
setlocal
cd /d "%~dp0"
set "video=output_videos\23911040_7v7\analiz.mp4"
if not exist "%video%" set "video=output_videos\Saha2-Stabil\karsilastirma.mp4"
if not exist "%video%" (
  echo Video bulunamadi. OYNAT.cmd dosyasini AIproje klasorunden calistir.
  pause
  exit /b 1
)
for %%P in ("%ProgramFiles%\VideoLAN\VLC\vlc.exe" "%ProgramFiles(x86)%\VideoLAN\VLC\vlc.exe") do (
  if exist "%%~P" (
    start "" "%%~P" --no-one-instance --no-loop --no-repeat --play-and-pause "%video%"
    exit /b 0
  )
)
start "" "%video%"
