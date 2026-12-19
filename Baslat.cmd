@echo off
setlocal
cd /d "%~dp0"
title Hali Saha Analiz
echo Hazir mac videosu icin IZLE.html dosyasina cift tikla.
echo Yeni analiz paneli aciliyor. Bu pencereyi acik tut.
echo Tarayici acilmazsa asagidaki http adresini kopyalayip tarayiciya yapistir.
if not exist ".venv\Scripts\python.exe" (
  echo .venv bulunamadi. README.md icindeki kurulum adimlarini uygula.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -B masaustu.py
if errorlevel 1 pause
