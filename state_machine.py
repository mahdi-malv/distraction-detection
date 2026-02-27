from enum import Enum

from config import (
    DISTRACTED_FRAMES_THRESHOLD,
    RETURNED_FRAMES_THRESHOLD,
    NO_FACE_FRAMES_THRESHOLD,
)


class State(Enum):
    ATTENTIVE = "attentive"
    DISTRACTED_PENDING = "distracted_pending"
    VIDEO_PLAYING = "video_playing"
    RETURNING_PENDING = "returning_pending"


class DistractionStateMachine:
    """
    Four-state machine with debounce:
        ATTENTIVE -> DISTRACTED_PENDING -> VIDEO_PLAYING -> RETURNING_PENDING -> ATTENTIVE

    Callbacks fire on confirmed transitions (after debounce thresholds are met).
    """

    def __init__(self, on_start_video, on_stop_video):
        self.state = State.ATTENTIVE
        self._counter = 0
        self._on_start_video = on_start_video
        self._on_stop_video = on_stop_video

    def update(self, gaze_state):
        """
        Call once per frame with gaze_state: 'attentive', 'distracted', or 'no_face'.
        """
        if self.state == State.ATTENTIVE:
            if gaze_state in ("distracted", "no_face"):
                self.state = State.DISTRACTED_PENDING
                self._counter = 1

        elif self.state == State.DISTRACTED_PENDING:
            if gaze_state in ("distracted", "no_face"):
                self._counter += 1
                threshold = (
                    NO_FACE_FRAMES_THRESHOLD
                    if gaze_state == "no_face"
                    else DISTRACTED_FRAMES_THRESHOLD
                )
                if self._counter >= threshold:
                    self.state = State.VIDEO_PLAYING
                    self._counter = 0
                    self._on_start_video()
            else:
                self.state = State.ATTENTIVE
                self._counter = 0

        elif self.state == State.VIDEO_PLAYING:
            if gaze_state == "attentive":
                self.state = State.RETURNING_PENDING
                self._counter = 1

        elif self.state == State.RETURNING_PENDING:
            if gaze_state == "attentive":
                self._counter += 1
                if self._counter >= RETURNED_FRAMES_THRESHOLD:
                    self.state = State.ATTENTIVE
                    self._counter = 0
                    self._on_stop_video()
            else:
                self.state = State.VIDEO_PLAYING
                self._counter = 0
