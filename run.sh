#!/bin/bash
# MATIS — Quick start script
# Activates venv and runs the trading system

DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$DIR/venv/bin/python"

if [ ! -f "$PYTHON" ]; then
    echo "❌ Virtual environment not found. Run:"
    echo "   python3.13 -m venv venv"
    echo "   source venv/bin/activate"
    echo "   pip install -r requirements.txt"
    exit 1
fi

echo "⚡ Starting MATIS..."
exec "$PYTHON" "$DIR/main.py" "$@"
