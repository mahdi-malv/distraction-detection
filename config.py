import os

# Paths
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "face_landmarker.task")
VIDEO_DIR = PROJECT_DIR
VIDEO_FILES = ["vid1.mp4", "vid2.mp4"]

# Camera
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# MediaPipe Face Landmarker
NUM_FACES = 1
MIN_FACE_DETECTION_CONFIDENCE = 0.5
MIN_FACE_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# Head pose thresholds (0.0 = facing camera, ~1.0 = fully turned away)
# Only head pose is used — iris tracking was too noisy.
HEAD_YAW_THRESHOLD = 0.45    # left/right head turn (increase to be more lenient)
HEAD_PITCH_THRESHOLD = 0.45  # up/down head tilt (increase to be more lenient)

# Debounce (in frames, ~30 FPS)
DISTRACTED_FRAMES_THRESHOLD = 15   # ~0.5s of distraction before triggering video
RETURNED_FRAMES_THRESHOLD = 8      # ~0.27s of attention before stopping video
NO_FACE_FRAMES_THRESHOLD = 30      # ~1s of no face before treating as distracted

# Video player
FFPLAY_PATH = "ffplay"
