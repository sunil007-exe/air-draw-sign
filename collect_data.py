"""Collect landmark samples for the ML classifier (FR-16).

  python collect_data.py --generate-all --samples 150     # synthetic bootstrap
  python collect_data.py --gesture open_palm --samples 100  # live webcam capture
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

import config
from gesture_classifier import extract_features

HEADER = ["gesture_id", "gesture_key"] + [f"f_{i}" for i in range(config.FEATURE_COUNT)]


def ensure_csv_header(csv_file: Path):
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    if not csv_file.exists():
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(HEADER)


def append_sample(csv_file: Path, gesture_id: int, gesture_key: str, features):
    with open(csv_file, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([gesture_id, gesture_key] + [f"{v:.6f}" for v in features])


def synthetic_hand(gesture_key, rng):
    """One randomised (21, 3) hand for a gesture: jitter, scale, small rotation,
    and random mirroring so left and right hands are both covered."""
    thumb, idx, mid, rng_f, pnk = config.GESTURES[gesture_key]["pattern"]
    c = np.zeros((21, 3), dtype=np.float32)
    c[0] = [0.5, 0.8, 0]
    c[5], c[9], c[13], c[17] = [0.42, 0.60, 0], [0.48, 0.58, 0], [0.54, 0.60, 0], [0.60, 0.64, 0]
    c[1], c[2] = [0.45, 0.74, 0], [0.38, 0.70, 0]
    if thumb and gesture_key == "thumbs_down":
        c[3], c[4] = [0.32, 0.75, 0], [0.28, 0.84, 0]
    elif thumb and gesture_key == "thumbs_up":
        c[3], c[4] = [0.32, 0.62, 0], [0.28, 0.52, 0]
    elif thumb:                                  # extended sideways / outwards
        c[3], c[4] = [0.30, 0.68, 0], [0.22, 0.64, 0]
    else:                                        # tucked across the palm
        c[3], c[4] = [0.42, 0.68, 0], [0.46, 0.67, 0]

    for (mcp, pip, dip, tip), up, x in zip(
            [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)],
            (idx, mid, rng_f, pnk), (0.42, 0.48, 0.54, 0.60)):
        if up:
            c[pip], c[dip], c[tip] = [x, 0.48, 0], [x, 0.40, 0], [x, 0.32, 0]
        else:
            c[pip], c[dip], c[tip] = [x, 0.62, 0], [x, 0.68, 0], [x, 0.72, 0]

    c += rng.normal(0.0, 0.01, c.shape).astype(np.float32)
    # rotate +-12 degrees and scale about the wrist, then optionally mirror
    a = np.deg2rad(rng.uniform(-12, 12))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
    rel = c[:, :2] - c[0, :2]
    c[:, :2] = c[0, :2] + (rel @ rot.T) * rng.uniform(0.7, 1.3)
    if rng.random() < 0.5:
        c[:, 0] = 1.0 - c[:, 0]
    return c


def run_synthetic_generation(csv_file: Path, samples_per_gesture: int = 120, force: bool = False):
    csv_file = Path(csv_file)
    if csv_file.exists() and not force:
        print(f"{csv_file} already exists - refusing to mix synthetic and real data. "
              "Use --force to overwrite it.")
        return False
    if csv_file.exists():
        csv_file.unlink()
    ensure_csv_header(csv_file)
    rng = np.random.default_rng(42)
    total = 0
    for key in config.GESTURE_KEYS_ORDER:
        gid = config.GESTURES[key]["id"]
        for _ in range(samples_per_gesture):
            append_sample(csv_file, gid, key, extract_features(synthetic_hand(key, rng)))
            total += 1
    print(f"Wrote {total} synthetic samples ({samples_per_gesture} x 12 gestures) to {csv_file}")
    return True


def run_live_collection(gesture_key: str, target_count: int, csv_file: Path):
    import cv2
    from hand_tracker import HandTracker

    if gesture_key not in config.GESTURES:
        print(f"Unknown gesture '{gesture_key}'. Available: {', '.join(config.GESTURE_KEYS_ORDER)}")
        return
    info = config.GESTURES[gesture_key]
    ensure_csv_header(csv_file)

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        print(f"Could not open camera {config.CAMERA_INDEX}.")
        return
    tracker = HandTracker()
    print(f"Collecting '{info['name']}' - SPACE toggles recording, Q stops.")

    recording, collected = False, 0
    while collected < target_count:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        pts, _ = tracker.process(frame)
        tracker.draw(frame, pts)
        if recording and pts is not None:
            append_sample(csv_file, info["id"], gesture_key, extract_features(pts))
            collected += 1
            time.sleep(0.04)
        status = f"RECORDING {collected}/{target_count}" if recording else "PAUSED - press SPACE"
        cv2.putText(frame, f"Gesture: {info['name']}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, status, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0) if recording else (0, 165, 255), 2)
        cv2.imshow("AirDraw - Data Collector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            recording = not recording
        elif key in (ord("q"), 27):
            break
    cap.release()
    tracker.close()
    cv2.destroyAllWindows()
    print(f"Saved {collected} samples for '{gesture_key}' to {csv_file}")


def main():
    p = argparse.ArgumentParser(description="Collect gesture landmark data for ML training.")
    p.add_argument("--gesture", help="gesture key, e.g. open_palm")
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--generate-all", action="store_true", help="synthetic bootstrap dataset")
    p.add_argument("--force", action="store_true", help="overwrite an existing CSV (synthetic only)")
    p.add_argument("--csv", default=str(config.DATA_DIR / "gestures_data.csv"))
    a = p.parse_args()
    csv_file = Path(a.csv)
    if a.generate_all:
        run_synthetic_generation(csv_file, a.samples, a.force)
    elif a.gesture:
        run_live_collection(a.gesture, a.samples, csv_file)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
