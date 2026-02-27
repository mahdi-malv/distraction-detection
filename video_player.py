import os
import random
import subprocess

from config import FFPLAY_PATH


class VideoPlayer:
    """Manages ffplay subprocess for fullscreen video playback."""

    def __init__(self, video_dir, video_files):
        self._video_paths = []
        for f in video_files:
            path = os.path.join(video_dir, f)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Video file not found: {path}")
            self._video_paths.append(path)
        self._process = None

    def play_random(self):
        """Launch ffplay with a random video, fullscreen, looping, always on top."""
        if self._process is not None and self._process.poll() is None:
            return  # already playing

        video_path = random.choice(self._video_paths)
        cmd = [
            FFPLAY_PATH,
            "-noborder",
            "-alwaysontop",
            "-loop", "0",
            "-loglevel", "quiet",
            "-infbuf",
            video_path,
        ]

        try:
            self._process = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            print(
                f"ERROR: '{FFPLAY_PATH}' not found. Install ffmpeg: brew install ffmpeg"
            )

    def stop(self):
        """Kill the ffplay process if running."""
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        self._process = None

    def is_playing(self):
        return self._process is not None and self._process.poll() is None

    def cleanup(self):
        self.stop()
