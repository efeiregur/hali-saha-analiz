#!/bin/bash
# PitchVision • macOS / Apple Silicon
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTHONNOUSERSITE=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
unset PYTHONHOME PYTHONPATH
fail() {
  printf '\n%s\n' "$1"
  echo "Hazır gösterim için DEMO.html dosyasını açabilirsin."
  if [ -t 0 ]; then read -r -p "Kapatmak için Enter tuşuna bas. " key || true; fi
  exit 1
}
if [ "$(uname -s)" != Darwin ]; then
  fail "Bu başlatıcı macOS içindir."
fi
if [ "$(uname -m)" != arm64 ]; then
  fail "Apple Silicon üzerinde Terminal'i Rosetta kapalıyken aç."
fi
venv="$PWD/.venv-mac"
py="$venv/bin/python"
if [ ! -x "$py" ]; then
  python_bin=""
  for version in 3.13 3.12 3.11; do
    for candidate in "$HOME/.local/share/uv/python/cpython-$version-macos-aarch64-none/bin/python$version" "/Library/Frameworks/Python.framework/Versions/$version/bin/python$version" "/opt/homebrew/opt/python@$version/bin/python$version" "python$version"; do
      if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys,platform;sys.exit(platform.machine()!="arm64" or not (3,11)<=sys.version_info[:2]<=(3,13))' >/dev/null 2>&1; then
        python_bin="$candidate"
        break 2
      fi
    done
  done
  if [ -z "$python_bin" ]; then
    echo "Python bulunamadı. Açılan sayfadan Download macOS installer seçeneğiyle Python 3.13 kur."
    open 'https://www.python.org/downloads/release/python-31317/' || true
    fail "Kurulumdan sonra Baslat.command dosyasını tekrar çalıştır."
  fi
  echo "Mac için yerel Python ortamı hazırlanıyor…"
  "$python_bin" -m venv "$venv" || fail "Python ortamı oluşturulamadı. Klasörün yazılabilir olduğunu kontrol et."
fi
if [ ! -f "$venv/.ready" ] || ! cmp -s requirements-mac.txt "$venv/.ready"; then
  echo "İlk kurulum internet gerektirir. Bu pencereyi açık bırak."
  if [ -x "$HOME/.local/bin/uv" ] && "$HOME/.local/bin/uv" pip install --python "$py" -r requirements-mac.txt; then
    echo "Paketler hazır."
  else
    "$py" -m pip install --prefer-binary -r requirements-mac.txt || fail "Kurulum yarıda kaldı. Bağlantıyı kontrol edip tekrar aç."
  fi
  echo "Modeller ve video okuma kontrol ediliyor…"
  "$py" -X utf8 kontrol.py || fail "Kontrol tamamlanamadı. Yukarıdaki hata mesajını sakla."
  cp requirements-mac.txt "$venv/.ready"
fi
printf '\nPitchVision açılıyor. Panel açıkken Terminal de açık kalsın. Çıkış için Ctrl+C.\n'
exec "$py" -X utf8 panel.py
