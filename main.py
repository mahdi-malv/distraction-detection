#!/usr/bin/env python3
"""
Camera Distraction Detection
Monitors gaze via webcam and plays a video when the user looks away from the screen.
"""

import atexit
import signal
import sys
import time

import cv2

from config import (
    CAMERA_HEIGHT,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    MODEL_PATH,
    VIDEO_DIR,
    VIDEO_FILES,
)
from gaze_detector import GazeDetector
from state_machine import DistractionStateMachine, State
from video_player import VideoPlayer


GREEN = "\033[92m"
RESET = "\033[0m"

# Eye landmark indices for drawing bounding rects
RIGHT_EYE_INDICES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]


def draw_eye_rects(frame, landmarks, frame_w, frame_h):
    """Draw green rectangles around both eyes using landmark positions."""
    for indices in (RIGHT_EYE_INDICES, LEFT_EYE_INDICES):
        xs = [int(landmarks[i].x * frame_w) for i in indices]
        ys = [int(landmarks[i].y * frame_h) for i in indices]
        pad = 5
        x1, y1 = max(min(xs) - pad, 0), max(min(ys) - pad, 0)
        x2, y2 = min(max(xs) + pad, frame_w), min(max(ys) + pad, frame_h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)


def main():
    # --- Initialize components ---
    gaze_detector = GazeDetector(MODEL_PATH)
    video_player = VideoPlayer(VIDEO_DIR, VIDEO_FILES)
    atexit.register(video_player.cleanup)

    state_machine = DistractionStateMachine(
        on_start_video=video_player.play_random,
        on_stop_video=video_player.stop,
    )

    # --- Open camera ---
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not cap.isOpened():
        print(
            "ERROR: Could not open camera.\n"
            "Check System Settings > Privacy & Security > Camera."
        )
        sys.exit(1)

    # --- Graceful shutdown ---
    running = True

    def signal_handler(sig, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, signal_handler)

    print("Distraction detector running. Press 'q' to quit.")

    start_time = time.time()
    prev_gaze_state = None

    # --- Main loop ---
    while running:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        timestamp_ms = int((time.time() - start_time) * 1000)

        # Async gaze detection
        gaze_detector.process_frame(frame, timestamp_ms)
        gaze_state, ratios = gaze_detector.get_gaze_state()

        # State machine
        state_machine.update(gaze_state)

        # If video died but state still says playing, relaunch
        if state_machine.state in (
            State.VIDEO_PLAYING,
            State.RETURNING_PENDING,
        ) and not video_player.is_playing():
            video_player.play_random()

        # Print green text on distraction transitions (with debug info)
        if gaze_state == "distracted" and prev_gaze_state != "distracted":
            if ratios:
                yaw, pitch = ratios
                print(f"{GREEN}DISTRACTED  Yaw:{yaw:+.2f} Pitch:{pitch:+.2f}{RESET}")
            else:
                print(f"{GREEN}DISTRACTED  (no face){RESET}")
        prev_gaze_state = gaze_state

        # --- Draw preview ---
        display = frame.copy()
        frame_h, frame_w = display.shape[:2]

        # Draw eye bounding rects
        landmarks = gaze_detector.get_landmarks()
        if landmarks:
            draw_eye_rects(display, landmarks, frame_w, frame_h)

        color = (0, 255, 0) if gaze_state == "attentive" else (0, 0, 255)
        state_label = state_machine.state.value.replace("_", " ").title()
        cv2.putText(
            display, f"State: {state_label}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
        )
        cv2.putText(
            display, f"Gaze: {gaze_state}", (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
        )

        if ratios:
            yaw, pitch = ratios
            cv2.putText(
                display, f"Yaw:{yaw:+.2f} Pitch:{pitch:+.2f}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )
        else:
            cv2.putText(
                display, "No face detected", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )

        cv2.imshow("Distraction Detector", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # --- Cleanup ---
    video_player.cleanup()
    gaze_detector.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Shut down.")


if __name__ == "__main__":
    main()
