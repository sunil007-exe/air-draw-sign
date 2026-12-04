"""MediaPipe wrapper: returns a (21, 3) landmark array for one hand."""
import time
import cv2
import numpy as np
import mediapipe as mp
import config as C

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17),
]


class HandTracker:
    """Uses the Tasks API when hand_landmarker.task exists, else legacy Solutions."""

    def __init__(self):
        self.backend = None
        self._last_ts = 0
        self._start = time.monotonic()
        if C.LANDMARKER_PATH.exists():
            self._init_tasks()
        if self.backend is None:
            self._init_solutions()
        if self.backend is None:
            raise RuntimeError(
                "Hand tracking unavailable: put hand_landmarker.task next to main.py "
                "or install a mediapipe version that includes mp.solutions.")

    def _init_tasks(self):
        try:
            vision = mp.tasks.vision
            options = vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(C.LANDMARKER_PATH)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=C.MAX_NUM_HANDS,
                min_hand_detection_confidence=C.MIN_DETECTION_CONFIDENCE,
                min_hand_presence_confidence=C.MIN_TRACKING_CONFIDENCE,
                min_tracking_confidence=C.MIN_TRACKING_CONFIDENCE,
            )
            self.landmarker = vision.HandLandmarker.create_from_options(options)
            self.backend = "tasks"
        except Exception as exc:
            print(f"[hand_tracker] Tasks API failed ({exc}); trying Solutions API")

    def _init_solutions(self):
        solutions = getattr(mp, "solutions", None)
        if solutions is None:
            return
        try:
            self.hands = solutions.hands.Hands(
                max_num_hands=C.MAX_NUM_HANDS,
                model_complexity=0,
                min_detection_confidence=C.MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=C.MIN_TRACKING_CONFIDENCE,
            )
            self.backend = "solutions"
        except Exception as exc:
            print(f"[hand_tracker] Solutions API failed ({exc})")

    def process(self, frame):
        """Return (landmarks (21,3) float32 or None, handedness str or None)."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        try:
            if self.backend == "tasks":
                ts = int((time.monotonic() - self._start) * 1000)
                ts = max(ts, self._last_ts + 1)  # VIDEO mode needs strictly rising timestamps
                self._last_ts = ts
                res = self.landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                if not res.hand_landmarks:
                    return None, None
                lm = res.hand_landmarks[0]
                hand = res.handedness[0][0].category_name if res.handedness else None
            else:
                res = self.hands.process(rgb)
                if not res.multi_hand_landmarks:
                    return None, None
                lm = res.multi_hand_landmarks[0].landmark
                hand = None
                if res.multi_handedness:
                    hand = res.multi_handedness[0].classification[0].label
        except Exception as exc:
            print(f"[hand_tracker] detection error: {exc}")
            return None, None
        pts = np.array([(p.x, p.y, p.z) for p in lm], dtype=np.float32)
        return pts, hand

    def draw(self, frame, pts):
        if pts is None:
            return
        h, w = frame.shape[:2]
        px = [(int(p[0] * w), int(p[1] * h)) for p in pts]
        for a, b in CONNECTIONS:
            cv2.line(frame, px[a], px[b], (0, 255, 0), 2)
        for p in px:
            cv2.circle(frame, p, 3, (0, 0, 255), -1)

    def close(self):
        try:
            if self.backend == "tasks":
                self.landmarker.close()
            elif self.backend == "solutions":
                self.hands.close()
        except Exception:
            pass
