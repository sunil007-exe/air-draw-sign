"""AirDraw Sign Language - desktop application."""
import argparse
import datetime
import time
import cv2
import numpy as np

import config as C
from hand_tracker import HandTracker
from gesture_classifier import GestureClassifier
from sentence_builder import SentenceBuilder
from tts_engine import TTSEngine
from airdraw import AirDraw
from ui import draw_overlay

WINDOW = "AirDraw Sign Language"
DEMO_KEYS = {ord(k): C.GESTURE_KEYS_ORDER[i] for i, k in enumerate("1234567890-=")}


class ActionHandler:
    """Single entry point for every confirmed gesture, keyboard shortcut and
    demo key, so other input sources (e.g. a smart band) can plug in later."""

    def __init__(self, builder, tts):
        self.builder, self.tts = builder, tts
        self.instant_speak = False
        self.highlight_until = 0.0
        self.toast, self.toast_until = None, 0.0

    def notify(self, text, seconds=2.0):
        self.toast, self.toast_until = text, time.time() + seconds

    def current_toast(self):
        return self.toast if time.time() < self.toast_until else None

    def speak_sentence(self):
        text = self.builder.speech_text()
        if not text:
            self.notify("Nothing to speak yet")
        else:
            self.tts.speak(text)

    def delete_last(self):
        if self.builder.delete_last():
            self.highlight_until = time.time() + 0.5
        else:
            self.notify("Sentence is empty")

    def handle_gesture(self, key):
        control = C.GESTURES[key]["control"]
        if control == "speak":
            self.speak_sentence()
        elif control == "delete":
            self.delete_last()
        elif self.builder.add_word(key):
            self.highlight_until = time.time() + 0.5
            if self.instant_speak:
                self.tts.speak(C.speech_for(key))
        else:
            self.notify(f"Sentence is full ({C.MAX_WORDS} words)")


def show_message(text, sub="Press Q to quit", lines=()):
    """Blocking message window used when the camera is unavailable (FR-1)."""
    img = np.zeros((C.FRAME_HEIGHT, C.FRAME_WIDTH, 3), dtype=np.uint8)
    cv2.putText(img, text, (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    y = 170
    for line in lines:
        cv2.putText(img, line[:70], (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
        y += 26
    cv2.putText(img, sub, (30, C.FRAME_HEIGHT - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)
    while True:
        cv2.imshow(WINDOW, img)
        if cv2.waitKey(50) & 0xFF in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


def _backends():
    """Camera backends to try, best first for this OS."""
    import sys
    names = {"win32": ["CAP_DSHOW", "CAP_MSMF", "CAP_ANY"],
             "darwin": ["CAP_AVFOUNDATION", "CAP_ANY"]}.get(sys.platform, ["CAP_V4L2", "CAP_ANY"])
    return [(n, getattr(cv2, n)) for n in names if hasattr(cv2, n)]


def open_camera(preferred, verbose=True):
    """Open a camera that really delivers frames.

    Tries each backend for the preferred index, then indices 0-3. Returns
    (capture, index, backend_name) or (None, None, None).
    """
    indices = [preferred] + [i for i in range(4) if i != preferred]
    for idx in indices:
        for name, backend in _backends():
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.FRAME_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.FRAME_HEIGHT)
                for _ in range(20):               # cameras need a moment to warm up
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size:
                        if verbose:
                            print(f"Camera ready: index {idx}, backend {name}")
                        return cap, idx, name
                    time.sleep(0.1)
            cap.release()
    return None, None, None


CAMERA_HELP = ["Close other apps using the camera (Zoom, Teams, browser tabs).",
               "Allow camera access for this terminal/IDE in your OS privacy settings.",
               "Try another device: python main.py --camera 1",
               "Run python main.py --diagnose to see what OpenCV can open."]


def diagnose():
    print("Checking cameras (this takes a few seconds)...")
    found = False
    for idx in range(4):
        for name, backend in _backends():
            cap = cv2.VideoCapture(idx, backend)
            opened = cap.isOpened()
            ok = False
            if opened:
                for _ in range(15):
                    ok, _f = cap.read()
                    if ok:
                        break
                    time.sleep(0.1)
            cap.release()
            status = "WORKS" if ok else ("opens but gives no frames" if opened else "cannot open")
            found = found or ok
            print(f"  index {idx}  {name:<18} {status}")
    if not found:
        print("\nNo working camera found. Likely causes:")
        for line in CAMERA_HELP:
            print("  -", line)


def parse_args():
    p = argparse.ArgumentParser(description="AirDraw Sign Language")
    p.add_argument("--camera", type=int, default=C.CAMERA_INDEX, help="webcam index")
    p.add_argument("--force-rules", action="store_true", help="ignore the ML model")
    p.add_argument("--diagnose", action="store_true", help="test which cameras OpenCV can use")
    return p.parse_args()


def main():
    args = parse_args()
    if args.diagnose:
        diagnose()
        return
    cap, cam_index, _ = open_camera(args.camera)
    if cap is None:
        print("Could not get frames from any camera.")
        for line in CAMERA_HELP:
            print("  -", line)
        show_message("Camera not working", "Press Q to quit", CAMERA_HELP)
        return

    try:
        tracker = HandTracker()
    except Exception as exc:
        cap.release()
        print(exc)
        show_message("Hand tracking unavailable", str(exc)[:70])
        return

    classifier = GestureClassifier("rules" if args.force_rules else "auto")
    if classifier.load_error:
        print(f"[classifier] ML model ignored: {classifier.load_error}")
    print(f"Classifier: {classifier.source}")

    builder = SentenceBuilder()
    tts = TTSEngine()
    actions = ActionHandler(builder, tts)
    air = None
    mode = "WORDS"
    show_cheat = False
    fps, prev, last_tts_error, bad_frames = 0.0, time.time(), None, 0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            bad_frames += 1
            blank = np.zeros((C.FRAME_HEIGHT, C.FRAME_WIDTH, 3), dtype=np.uint8)
            cv2.putText(blank, "Camera lost - reconnecting... (Q to quit)", (30, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            for i, line in enumerate(CAMERA_HELP[:3]):
                cv2.putText(blank, line[:70], (30, 245 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
            cv2.imshow(WINDOW, blank)
            if cv2.waitKey(100) & 0xFF in (ord("q"), 27):
                break
            if bad_frames % 10 == 0:
                cap.release()
                cap, new_index, _ = open_camera(cam_index, verbose=False)
                if cap is None:
                    cap = cv2.VideoCapture()   # keeps the loop alive; retried in 1 s
                else:
                    cam_index = new_index
            continue
        bad_frames = 0

        frame = cv2.flip(frame, 1)
        if air is None or air.mask.shape != frame.shape[:2]:
            air = AirDraw(frame.shape[1], frame.shape[0])

        pts, _ = tracker.process(frame)
        tracker.draw(frame, pts)
        hand_present = pts is not None

        gesture = classifier.classify(pts) if hand_present else None

        if mode == "DRAW":
            air.update(pts, True)
            frame = air.render(frame)
            builder.update(None, False)       # words paused; keeps state reset
            confirmed, progress = None, 0.0
        else:
            air.update(None, False)
            confirmed, progress = builder.update(gesture, hand_present)
            if confirmed:
                actions.handle_gesture(confirmed)

        if tts.error and tts.error != last_tts_error:
            actions.notify("Speech unavailable - text only", 4.0)
        last_tts_error = tts.error

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-3)) if fps else 1.0 / max(now - prev, 1e-3)
        prev = now

        g_name = C.GESTURES[gesture]["name"] if gesture in C.GESTURES else None
        frame = draw_overlay(
            frame, g_name, C.word_for(gesture) if g_name else None, progress, fps, mode,
            builder.display_words(), show_cheat, actions.highlight_until,
            instant_speak=actions.instant_speak, toast=actions.current_toast(),
            hand_present=hand_present, speaking=tts.speaking)
        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            actions.speak_sentence()
        elif key in (8, 127):
            actions.delete_last()
        elif key == ord("c"):
            builder.clear_sentence()
        elif key == ord("d"):
            mode = "DRAW" if mode == "WORDS" else "WORDS"
            builder.reset_hold()
            air.update(None, False)
            actions.notify(f"{mode} mode", 1.2)
        elif key == ord("x"):
            air.clear()
        elif key == ord("u"):
            if not air.undo():
                actions.notify("Nothing to undo", 1.2)
        elif key == ord("s"):
            C.DRAWINGS_DIR.mkdir(exist_ok=True)
            path = C.DRAWINGS_DIR / f"airdraw_{datetime.datetime.now():%Y%m%d_%H%M%S}.png"
            actions.notify(f"Saved {path.name}" if air.save(path) else "Could not save drawing", 2.5)
        elif key == ord("h"):
            show_cheat = not show_cheat
        elif key == ord("m"):
            actions.instant_speak = not actions.instant_speak
            actions.notify("Instant-speak " + ("ON" if actions.instant_speak else "OFF"), 1.5)
        elif key in DEMO_KEYS and mode == "WORDS":
            actions.handle_gesture(DEMO_KEYS[key])

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()
    tts.stop()


if __name__ == "__main__":
    main()
