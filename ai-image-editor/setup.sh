#!/usr/bin/env bash
# Setup for Linux (and WSL2). Windows users: run setup.bat instead.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for candidate in python3.12 python3.13 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then PY="$candidate"; break; fi
  done
fi
if [ -z "$PY" ]; then
  echo "Python 3 was not found. Install Python 3.12 (with the venv module) and run this again." >&2
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "Creating a virtual environment in .venv ..."
  "$PY" -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip
.venv/bin/python install_torch.py
.venv/bin/python -m pip install --upgrade -r requirements.txt
# Make sure nothing above swapped PyTorch for an incompatible build.
.venv/bin/python install_torch.py

echo
echo "Setup finished. Run ./start.sh to open the editor."
