# Camera Distraction Detection

Monitors your webcam and detects when you look away from the screen. When distracted (head turn/tilt), it plays a random video. Looking back at the screen auto-closes the video.

## Requirements

- macOS
- Python 3.12 (MediaPipe doesn't support 3.13+)
- FFmpeg (`brew install ffmpeg`)

## Setup

```bash
bash setup.sh
```

This creates a virtual environment, installs dependencies, and downloads the MediaPipe face landmarker model.

## Usage

```bash
source .venv/bin/activate
python main.py
```

Press `q` in the preview window or `Ctrl+C` to quit.

On first run, macOS will ask for camera permission — grant it in **System Settings > Privacy & Security > Camera**.

## Configuration

Edit `config.py` to tune thresholds:

- `HEAD_YAW_THRESHOLD` — sensitivity for left/right head turns (higher = more lenient)
- `HEAD_PITCH_THRESHOLD` — sensitivity for up/down head tilts (higher = more lenient)
- `DISTRACTED_FRAMES_THRESHOLD` — how many frames of distraction before triggering video (~30 FPS)
- `RETURNED_FRAMES_THRESHOLD` — how many frames of attention before stopping video

## Videos

Place your video files as `vid1.mp4` and `vid2.mp4` in the project root. One is randomly selected each time distraction is detected.
