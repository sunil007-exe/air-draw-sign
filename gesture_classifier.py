"""Finger states -> gesture label (rules), with an optional ML upgrade."""
import numpy as np
import config as C

TIPS = (8, 12, 16, 20)
PIPS = (6, 10, 14, 18)

# pattern -> gesture key for every gesture that is decided by finger states
# alone (the two thumb gestures share a pattern and are split by direction)
_PATTERN_TO_KEY = {
    tuple(g["pattern"]): k
    for k, g in C.GESTURES.items()
    if k not in ("thumbs_up", "thumbs_down")
}


def palm_size(lm):
    """Wrist (0) to middle-finger base (9) in normalized units."""
    return float(np.linalg.norm(np.asarray(lm)[0, :2] - np.asarray(lm)[9, :2]))


def finger_states(lm):
    """Return (thumb, index, middle, ring, pinky) as 0/1 plus thumb direction.

    Fingers: UP when the tip is higher on screen (smaller y) than the PIP joint.
    Thumb: EXTENDED when the tip is farther from the pinky base (17) than the IP
    joint (3), which works for either hand and any rotation.
    """
    lm = np.asarray(lm, dtype=np.float32)
    fingers = [1 if lm[t][1] < lm[p][1] else 0 for t, p in zip(TIPS, PIPS)]
    d_tip = np.linalg.norm(lm[4][:2] - lm[17][:2])
    d_ip = np.linalg.norm(lm[3][:2] - lm[17][:2])
    thumb = 1 if d_tip > d_ip else 0

    thumb_dir = None
    if thumb:
        ps = palm_size(lm) or 1.0
        dy = (lm[4][1] - lm[2][1]) / ps  # negative = tip above its base
        if dy < -C.THUMB_DIR_MIN:
            thumb_dir = "up"
        elif dy > C.THUMB_DIR_MIN:
            thumb_dir = "down"
    return (thumb, *fingers), thumb_dir


def classify_rules(lm):
    """Return a gesture key, or None when the pose matches nothing."""
    pattern, thumb_dir = finger_states(lm)
    if pattern == (1, 0, 0, 0, 0):  # thumb only: up, down, or ambiguous
        return {"up": "thumbs_up", "down": "thumbs_down"}.get(thumb_dir)
    return _PATTERN_TO_KEY.get(pattern)


def extract_features(lm):
    """63 features: landmarks translated to the wrist and scaled by palm size."""
    pts = np.asarray([[p.x, p.y, p.z] if hasattr(p, "x") else p for p in lm],
                     dtype=np.float32)[:, :3]
    pts = pts - pts[0]
    scale = float(np.linalg.norm(pts[9, :2]))
    if scale < 1e-6:
        scale = 1.0
    return (pts / scale).flatten()


class GestureClassifier:
    """mode: 'auto' (ML if a valid model exists, else rules), 'rules', or 'ml'."""

    extract_features = staticmethod(extract_features)

    def __init__(self, mode="auto"):
        self.mode = mode
        self.model = None
        self.load_error = None
        if mode != "rules":
            self._load_model()

    def _load_model(self):
        if not C.MODEL_PATH.exists():
            return
        try:
            import joblib
            payload = joblib.load(str(C.MODEL_PATH))
            if not isinstance(payload, dict) or "model" not in payload:
                raise ValueError("unexpected model file format - retrain with train_model.py")
            if payload.get("feature_count") != C.FEATURE_COUNT:
                raise ValueError("model feature count mismatch - retrain with train_model.py")
            model = payload["model"]
            if not set(model.classes_) <= set(C.GESTURES):
                raise ValueError("model has unknown gesture labels - retrain with train_model.py")
            self.model = model
        except Exception as exc:  # never crash the app over a model file
            self.model = None
            self.load_error = str(exc)

    @property
    def source(self):
        return "ml+rules" if self.model is not None else "rules"

    def classify(self, lm):
        if lm is None:
            return None
        if self.model is not None:
            try:
                proba = self.model.predict_proba(extract_features(lm).reshape(1, -1))[0]
                i = int(np.argmax(proba))
                if proba[i] >= C.ML_CONFIDENCE:
                    return str(self.model.classes_[i])
                if self.mode == "ml":
                    return None
            except Exception:
                if self.mode == "ml":
                    return None
        return classify_rules(lm)
