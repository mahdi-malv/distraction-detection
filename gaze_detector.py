import cv2
import math
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    RunningMode,
)

from config import (
    MIN_FACE_DETECTION_CONFIDENCE,
    MIN_FACE_PRESENCE_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    NUM_FACES,
    HEAD_YAW_THRESHOLD,
    HEAD_PITCH_THRESHOLD,
)

# Head pose landmarks
NOSE_TIP = 1
CHIN = 152
LEFT_EYE_OUTER = 263
RIGHT_EYE_OUTER = 33
LEFT_EAR_TRAGION = 234
RIGHT_EAR_TRAGION = 454
FOREHEAD = 10


def compute_head_pose(landmarks):
    """
    Estimate head yaw (left/right turn) and pitch (up/down tilt)
    from face landmarks using simple geometric ratios.

    Returns (yaw, pitch):
        yaw: ~0.0 = facing camera. Negative = turned left, positive = turned right.
             Magnitude roughly in range 0–1, where >0.3 is a clear turn.
        pitch: ~0.0 = level. Negative = looking up, positive = looking down.
               Magnitude roughly in range 0–1, where >0.3 is a clear tilt.
    """
    # --- Yaw: compare nose-to-left-ear vs nose-to-right-ear distance ---
    nose_x = landmarks[NOSE_TIP].x
    left_ear_x = landmarks[LEFT_EAR_TRAGION].x
    right_ear_x = landmarks[RIGHT_EAR_TRAGION].x

    dist_to_left = abs(left_ear_x - nose_x)
    dist_to_right = abs(nose_x - right_ear_x)
    total = dist_to_left + dist_to_right

    if total > 1e-6:
        # 0.5 = symmetric (facing camera), <0.5 = turned right, >0.5 = turned left
        symmetry = dist_to_left / total
        yaw = (symmetry - 0.5) * 2.0  # normalize to roughly -1..+1
    else:
        yaw = 0.0

    # --- Pitch: use forehead-to-nose vs nose-to-chin vertical ratio ---
    forehead_y = landmarks[FOREHEAD].y
    nose_y = landmarks[NOSE_TIP].y
    chin_y = landmarks[CHIN].y

    upper = nose_y - forehead_y
    lower = chin_y - nose_y
    total_v = upper + lower

    if total_v > 1e-6:
        # When looking down, chin gets closer to nose (lower shrinks)
        # When looking up, forehead gets closer to nose (upper shrinks)
        v_ratio = upper / total_v
        pitch = (v_ratio - 0.5) * 2.0  # normalize to roughly -1..+1
    else:
        pitch = 0.0

    return yaw, pitch


def is_distracted(yaw, pitch):
    """Return True if the user's head is turned/tilted away from the screen."""
    if abs(yaw) > HEAD_YAW_THRESHOLD:
        return True
    if abs(pitch) > HEAD_PITCH_THRESHOLD:
        return True
    return False


class GazeDetector:
    """Wraps MediaPipe FaceLandmarker in LIVE_STREAM mode for async gaze detection."""

    def __init__(self, model_path):
        self._latest_result = None
        self._latest_timestamp = 0

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.LIVE_STREAM,
            num_faces=NUM_FACES,
            min_face_detection_confidence=MIN_FACE_DETECTION_CONFIDENCE,
            min_face_presence_confidence=MIN_FACE_PRESENCE_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            result_callback=self._result_callback,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)

    def _result_callback(self, result, output_image, timestamp_ms):
        self._latest_result = result
        self._latest_timestamp = timestamp_ms

    def process_frame(self, frame_bgr, timestamp_ms):
        """Submit a BGR frame for async processing. Timestamps must be monotonically increasing."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._landmarker.detect_async(mp_image, timestamp_ms)

    def get_gaze_state(self):
        """
        Returns (state, ratios):
            state: 'attentive', 'distracted', or 'no_face'
            ratios: (yaw, pitch) tuple or None if no face
        """
        result = self._latest_result
        if result is None or len(result.face_landmarks) == 0:
            return "no_face", None

        landmarks = result.face_landmarks[0]
        yaw, pitch = compute_head_pose(landmarks)
        state = "distracted" if is_distracted(yaw, pitch) else "attentive"
        return state, (yaw, pitch)

    def get_landmarks(self):
        """Return the latest face landmarks (for drawing on preview), or None."""
        result = self._latest_result
        if result is None or len(result.face_landmarks) == 0:
            return None
        return result.face_landmarks[0]

    def close(self):
        self._landmarker.close()
