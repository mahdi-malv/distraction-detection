#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Find Python 3.12
PYTHON=""
for candidate in python3.12 /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12; do
    if command -v "$candidate" &>/dev/null; then
        PYTHON="$candidate"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    echo "ERROR: Python 3.12 is required (MediaPipe doesn't support 3.13+)."
    echo "Install it with: brew install python@3.12"
    exit 1
fi

echo "Using Python: $PYTHON ($($PYTHON --version))"

# Create virtual environment
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    "$PYTHON" -m venv .venv
else
    echo "Virtual environment already exists."
fi

# Install dependencies
echo "Installing dependencies..."
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# Download MediaPipe face landmarker model
mkdir -p models
MODEL_PATH="models/face_landmarker.task"
if [ ! -f "$MODEL_PATH" ]; then
    echo "Downloading MediaPipe face landmarker model..."
    curl -L -o "$MODEL_PATH" \
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
    echo "Model downloaded."
else
    echo "Model already downloaded."
fi

# Check ffplay
if ! command -v ffplay &>/dev/null; then
    echo ""
    echo "WARNING: ffplay not found. It is needed for video playback."
    echo "Install it with: brew install ffmpeg"
    exit 1
fi

echo ""
echo "Setup complete! Run the app with:"
echo "  source .venv/bin/activate && python main.py"
