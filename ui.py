"""OpenCV heads-up display: labels, progress bar, sentence bar, cheat sheet."""
import time
import cv2
import config as C

FONT = cv2.FONT_HERSHEY_SIMPLEX
SHORTCUTS = [
    ("Space", "Speak sentence"), ("Backspace", "Delete last word"),
    ("C", "Clear sentence"), ("D", "Words / Draw mode"),
    ("X", "Clear drawing"), ("U", "Undo stroke"), ("S", "Save drawing"),
    ("M", "Instant-speak"), ("H", "Hide this sheet"), ("Q / Esc", "Quit"),
    ("1-9 0 - =", "Simulate 1-12"),
]


def _panel(frame, x1, y1, x2, y2, alpha=0.55, color=(0, 0, 0)):
    """Semi-transparent filled rectangle."""
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = roi.copy()
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)


def _fit_text(text, max_width, scale, thickness):
    """Drop words from the left until the text fits, prefixing '...'."""
    if cv2.getTextSize(text, FONT, scale, thickness)[0][0] <= max_width:
        return text
    words = text.split(" ")
    while len(words) > 1:
        words.pop(0)
        cand = "... " + " ".join(words)
        if cv2.getTextSize(cand, FONT, scale, thickness)[0][0] <= max_width:
            return cand
    return "... " + words[0]


def draw_overlay(frame, gesture_name, word, progress, fps, mode, sentence_words,
                 show_cheat, highlight_until, instant_speak=False, toast=None,
                 hand_present=True, speaking=False):
    h, w = frame.shape[:2]

    # top left: gesture, word, hold progress
    _panel(frame, 0, 0, 290, 64)
    if gesture_name:
        label = f"{gesture_name}: {word}" if word else gesture_name
        color = (0, 255, 0)
    elif mode == "DRAW":
        label, color = "Pinch to draw", (255, 255, 0)
    else:
        label, color = ("No gesture" if hand_present else "Show one hand"), (180, 180, 180)
    cv2.putText(frame, _fit_text(label, 275, 0.6, 2), (10, 28), FONT, 0.6, color, 2)
    cv2.rectangle(frame, (10, 40), (210, 54), (60, 60, 60), -1)
    cv2.rectangle(frame, (10, 40), (10 + int(200 * max(0.0, min(1.0, progress))), 54), (0, 255, 255), -1)

    # top right: FPS, mode, speech state
    _panel(frame, w - 190, 0, w, 84)
    cv2.putText(frame, f"FPS: {fps:.0f}", (w - 180, 24), FONT, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"MODE: {mode}", (w - 180, 48), FONT, 0.6, (255, 255, 0), 2)
    tts_text = "SPEAKING" if speaking else ("TTS: AUTO" if instant_speak else "TTS: MANUAL")
    cv2.putText(frame, tts_text, (w - 180, 72), FONT, 0.5, (0, 200, 255) if speaking else (200, 200, 200), 1)

    # bottom: sentence bar
    flash = time.time() < highlight_until
    _panel(frame, 0, h - 44, w, h, alpha=0.75)
    header = f"({len(sentence_words)}/{C.MAX_WORDS}) "
    body = " ".join(sentence_words) if sentence_words else "Hold a gesture for 1 second to add a word"
    text = _fit_text(header + body, w - 20, 0.7, 2)
    text_color = (0, 215, 255) if flash else ((255, 255, 255) if sentence_words else (150, 150, 150))
    cv2.putText(frame, text, (10, h - 14), FONT, 0.7, text_color, 2)

    # toast
    if toast:
        size = cv2.getTextSize(toast, FONT, 0.6, 2)[0]
        x = max(10, (w - size[0]) // 2)
        _panel(frame, x - 10, h - 90, x + size[0] + 10, h - 56, alpha=0.8, color=(40, 40, 120))
        cv2.putText(frame, toast, (x, h - 66), FONT, 0.6, (255, 255, 255), 2)

    # cheat sheet
    if show_cheat:
        _panel(frame, 0, 0, w, h, alpha=0.95)
        cv2.putText(frame, "Gestures", (20, 30), FONT, 0.7, (0, 255, 255), 2)
        y = 56
        for g in C.GESTURES.values():
            result = g["word"] if g["control"] is None else f"[{g['word']}]"
            cv2.putText(frame, f"{g['id']:>2}. {g['name']}: {result}", (20, y), FONT, 0.5, (230, 230, 230), 1)
            y += 20
        cv2.putText(frame, "Keys", (w // 2 + 10, 30), FONT, 0.7, (0, 255, 255), 2)
        y = 56
        for key, action in SHORTCUTS:
            cv2.putText(frame, f"{key}: {action}", (w // 2 + 10, y), FONT, 0.5, (230, 230, 230), 1)
            y += 20
    return frame
