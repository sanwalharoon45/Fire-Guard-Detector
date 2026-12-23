#!/usr/bin/env bash
# FireGuard - run on macOS / Linux:  bash run_mac_linux.sh
set -e
cd "$(dirname "$0")"
python3 -m pip install -r requirements.txt
echo "Starting FireGuard... open http://127.0.0.1:5000  (login: admin / admin123)"
python3 app.py
