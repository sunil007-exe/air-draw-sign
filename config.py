"""config.py - every tunable value and the gesture dictionary live here.

The desktop app, the ML scripts and the web server all read this file, so a
change here applies everywhere (the web UI fetches it from /api/gestures).
"""
from pathlib import Path

# ---- Paths -----------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DRAWINGS_DIR = BASE_DIR / "drawings"
MODEL_PATH = BASE_DIR / "gesture_model.joblib"
LANDMARKER_PATH = BASE_DIR / "hand_landmarker.task"

# ---- Camera ----------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ---- Recognition timing ----------------------------------------------------
HOLD_SECONDS = 1.0
COOLDOWN_SECONDS = 1.5
VOTE_WINDOW = 10

# ---- Hand tracking ---------------------------------------------------------
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.6
MAX_NUM_HANDS = 1

# ---- ML classifier (optional, FR-16) ---------------------------------------
ML_CONFIDENCE = 0.8       # below this the ML guess is ignored and rules decide
FEATURE_COUNT = 63        # 21 landmarks x (x, y, z)

# ---- Thumb direction -------------------------------------------------------
# Thumbs up/down only count when the thumb tip is this far (in palm sizes)
# above/below its base, so a sideways thumb never triggers Yes/No by accident.
THUMB_DIR_MIN = 0.3

# ---- AirDraw ---------------------------------------------------------------
PINCH_RATIO = 0.25        # pinch starts below this fraction of palm size
PINCH_RELEASE_RATIO = 0.35  # and ends above this (hysteresis stops stroke flicker)
SMOOTH_POINTS = 3
BRUSH_THICKNESS = 6
BRUSH_COLOR = (255, 255, 0)  # BGR -> cyan

# ---- Sentence / speech -----------------------------------------------------
MAX_WORDS = 12
TTS_RATE = 150

# ---- Gesture dictionary (PRD section 6) ------------------------------------
# pattern = (thumb, index, middle, ring, pinky), 1 = extended
# control = None for words, "speak" / "delete" for control gestures
GESTURES = {
    "open_palm":     {"id": 1,  "name": "Open palm",     "word": "Hello",     "speech": "Hello",     "pattern": (1, 1, 1, 1, 1), "control": None},
    "closed_fist":   {"id": 2,  "name": "Closed fist",   "word": "Stop",      "speech": "Stop",      "pattern": (0, 0, 0, 0, 0), "control": None},
    "thumbs_up":     {"id": 3,  "name": "Thumbs up",     "word": "Yes",       "speech": "Yes",       "pattern": (1, 0, 0, 0, 0), "control": None},
    "thumbs_down":   {"id": 4,  "name": "Thumbs down",   "word": "No",        "speech": "No",        "pattern": (1, 0, 0, 0, 0), "control": None},
    "index_finger":  {"id": 5,  "name": "Index finger",  "word": "I / Me",    "speech": "I, me",     "pattern": (0, 1, 0, 0, 0), "control": None},
    "peace_sign":    {"id": 6,  "name": "Peace sign",    "word": "Thank you", "speech": "Thank you", "pattern": (0, 1, 1, 0, 0), "control": None},
    "three_fingers": {"id": 7,  "name": "Three fingers", "word": "Water",     "speech": "Water",     "pattern": (0, 1, 1, 1, 0), "control": None},
    "four_fingers":  {"id": 8,  "name": "Four fingers",  "word": "Help",      "speech": "Help",      "pattern": (0, 1, 1, 1, 1), "control": None},
    "pinky":         {"id": 9,  "name": "Pinky",         "word": "Sorry",     "speech": "Sorry",     "pattern": (0, 0, 0, 0, 1), "control": None},
    "call_sign":     {"id": 10, "name": "Call sign",     "word": "Food",      "speech": "Food",      "pattern": (1, 0, 0, 0, 1), "control": None},
    "l_shape":       {"id": 11, "name": "L shape",       "word": "SPEAK",     "speech": "",          "pattern": (1, 1, 0, 0, 0), "control": "speak"},
    "rock_sign":     {"id": 12, "name": "Rock sign",     "word": "DELETE",    "speech": "",          "pattern": (0, 1, 0, 0, 1), "control": "delete"},
}
GESTURE_KEYS_ORDER = list(GESTURES.keys())


def word_for(key):
    """Display word for a gesture key (falls back to the key itself)."""
    return GESTURES[key]["word"] if key in GESTURES else str(key)


def speech_for(key):
    """Text handed to text-to-speech for a gesture key."""
    return GESTURES[key]["speech"] if key in GESTURES else str(key)
