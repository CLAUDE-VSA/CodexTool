#!/bin/sh
# Start de label-viewer standalone (zonder Docker).
# Maakt bij de eerste run een virtuele omgeving aan en installeert de
# dependencies; daarna start het de Streamlit-app op http://localhost:8501.
#
# Gebruik:  ./run.sh
set -e

cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
VENV=.venv

if [ ! -x "$VENV/bin/streamlit" ]; then
    echo "Eerste keer: virtuele omgeving aanmaken en dependencies installeren..."
    "$PY" -m venv "$VENV"
    "$VENV/bin/pip" install --upgrade pip
    "$VENV/bin/pip" install -r requirements.txt
fi

exec "$VENV/bin/streamlit" run label_results_viewer.py \
    --server.address=0.0.0.0 \
    --server.port=8501
