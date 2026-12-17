#!/usr/bin/env bash
# ==========================================================================
#  7-mavzu dashboardini bir buyruqda ishga tushirish (macOS / Linux)
#  Ishlatish:  bash start.sh
#    1) Loyiha shu fayl yonida bo'lmasa - GitHub'dan yuklab oladi
#    2) Python 3.10+ ni topadi (macOS'da Homebrew bo'lsa - o'rnatadi)
#    3) Virtual muhit va kutubxonalarni o'rnatadi (faqat birinchi marta)
#    4) Dashboardni ishga tushiradi va brauzerda ochadi
#  Ixtiyoriy: NO_BROWSER=1 bo'lsa brauzer ochilmaydi.
# ==========================================================================
set -euo pipefail
NAME="7-mavzu-talaba-ozlashtirishi"
REPO_GIT="https://github.com/ODcoder23/7-mavzu-talaba-ozlashtirishi.git"
REPO_ZIP="https://github.com/ODcoder23/7-mavzu-talaba-ozlashtirishi/archive/refs/heads/main.zip"
PORT=8501
URL="http://localhost:$PORT"

cd "$(dirname "$0")"
if [ -f app/dashboard.py ]; then PROJ="$PWD"; else PROJ="$PWD/$NAME"; fi
if [ ! -f "$PROJ/app/dashboard.py" ]; then
  echo "[1/4] Loyiha GitHub'dan yuklab olinmoqda..."
  if command -v git >/dev/null 2>&1; then
    git clone --depth 1 "$REPO_GIT" "$PROJ"
  else
    tmp="$(mktemp -d)"
    curl -fsSL "$REPO_ZIP" -o "$tmp/loyiha.zip"
    unzip -q "$tmp/loyiha.zip" -d "$tmp"
    mv "$tmp/$NAME-main" "$PROJ"
    rm -rf "$tmp"
  fi
fi
cd "$PROJ"
echo "[1/4] Loyiha: $PROJ"

venv_py() {
  if [ -x .venv/bin/python ]; then echo ".venv/bin/python"
  elif [ -x .venv/Scripts/python.exe ]; then echo ".venv/Scripts/python.exe"; fi
}

if [ -z "$(venv_py)" ]; then
  PY=""
  for c in python3.12 python3.13 python3.11 python3.14 python3.10 python3 python; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)' >/dev/null 2>&1; then
      PY="$c"; break
    fi
  done
  if [ -z "$PY" ]; then
    if [ "$(uname)" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
      echo "[2/4] Python 3.10+ topilmadi - Homebrew orqali Python 3.12 o'rnatilmoqda..."
      brew install python@3.12
      PY="$(brew --prefix)/bin/python3.12"
    else
      echo "XATO: Python 3.10+ topilmadi."
      echo "  macOS: https://www.python.org/downloads/ dan o'rnating"
      echo "  Linux (Ubuntu/Debian): sudo apt install python3 python3-venv"
      echo "So'ng qayta ishga tushiring: bash start.sh"
      exit 1
    fi
  fi
  echo "[2/4] Python: $("$PY" -c 'import sys; print(sys.executable)')"
  echo "[3/4] Virtual muhit yaratilmoqda..."
  "$PY" -m venv .venv
fi

VPY="$(venv_py)"
if ! "$VPY" -c "import streamlit, sklearn, pandas, plotly, scipy, joblib, openpyxl" >/dev/null 2>&1; then
  echo "[3/4] Kutubxonalar o'rnatilmoqda - faqat birinchi marta, 3-5 daqiqa..."
  "$VPY" -m pip install --upgrade pip --disable-pip-version-check -q || true
  "$VPY" -m pip install -r requirements.txt --disable-pip-version-check
fi
echo "[3/4] Kutubxonalar tayyor."

open_url() {
  if command -v open >/dev/null 2>&1; then open "$1"
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$1" >/dev/null 2>&1
  elif command -v cmd.exe >/dev/null 2>&1; then cmd.exe /c start "" "$1"; fi
}

if curl -fs "$URL/_stcore/health" >/dev/null 2>&1; then
  echo "[4/4] Dashboard allaqachon ishlab turibdi: $URL"
  if [ -z "${NO_BROWSER:-}" ]; then open_url "$URL"; fi
  exit 0
fi
if [ -z "${NO_BROWSER:-}" ]; then
  ( for _ in $(seq 1 300); do
      if curl -fs "$URL/_stcore/health" >/dev/null 2>&1; then open_url "$URL"; break; fi
      sleep 1
    done ) &
fi
echo "[4/4] Dashboard ishga tushirilmoqda: $URL"
echo "      Brauzer o'zi ochiladi. To'xtatish: Ctrl+C"
exec "$VPY" -m streamlit run app/dashboard.py --server.port "$PORT" --server.headless true
