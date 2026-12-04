"""AirDraw: pinch to draw, smoothed strokes, undo, PNG export."""
import cv2
import numpy as np
import config as C


class AirDraw:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
        self.mask = np.zeros((h, w), dtype=np.uint8)
        self.strokes = []        # finished strokes
        self.current = []        # stroke in progress
        self.drawing = False
        self.cursor = None       # index fingertip in pixels, for the pen marker
        self._smooth = []

    # ---- geometry (done in pixels so x and y are scaled correctly) ----------
    def _px(self, lm):
        return np.asarray(lm, dtype=np.float32)[:, :2] * np.array([self.w, self.h], dtype=np.float32)

    def palm_size(self, lm):
        px = self._px(lm)
        return float(np.linalg.norm(px[0] - px[9]))

    def pinch_ratio(self, lm):
        px = self._px(lm)
        ps = self.palm_size(lm)
        if ps < 1e-6:
            return float("inf")
        return float(np.linalg.norm(px[4] - px[8]) / ps)

    def is_pinch(self, lm):
        """Starts below PINCH_RATIO; once drawing, only ends above the release ratio."""
        limit = C.PINCH_RELEASE_RATIO if self.drawing else C.PINCH_RATIO
        return self.pinch_ratio(lm) < limit

    def smooth(self, pt):
        self._smooth.append(pt)
        if len(self._smooth) > C.SMOOTH_POINTS:
            self._smooth.pop(0)
        avg = np.mean(np.array(self._smooth, dtype=np.float32), axis=0)
        return int(round(avg[0])), int(round(avg[1]))

    # ---- strokes -----------------------------------------------------------
    def update(self, lm, active):
        """Call every frame. active=False (Words mode) ends any stroke."""
        if lm is None or not active:
            self.cursor = None
            if self.drawing:
                self._end_stroke()
            return
        tip = self._px(lm)[8]
        self.cursor = (int(tip[0]), int(tip[1]))
        if self.is_pinch(lm):
            pt = self.smooth(self.cursor)
            if not self.drawing:
                self.drawing = True
                self.current = [pt]
                cv2.circle(self.canvas, pt, C.BRUSH_THICKNESS // 2, C.BRUSH_COLOR, -1)
                cv2.circle(self.mask, pt, C.BRUSH_THICKNESS // 2, 255, -1)
            else:
                self._segment(self.current[-1], pt)
                self.current.append(pt)
        elif self.drawing:
            self._end_stroke()

    def _segment(self, a, b):
        cv2.line(self.canvas, a, b, C.BRUSH_COLOR, C.BRUSH_THICKNESS, cv2.LINE_AA)
        cv2.line(self.mask, a, b, 255, C.BRUSH_THICKNESS, cv2.LINE_AA)

    def _end_stroke(self):
        if self.current:
            self.strokes.append(self.current)
        self.current = []
        self.drawing = False
        self._smooth = []

    def _redraw(self):
        self.canvas[:] = 0
        self.mask[:] = 0
        for stroke in self.strokes:
            if len(stroke) == 1:
                cv2.circle(self.canvas, stroke[0], C.BRUSH_THICKNESS // 2, C.BRUSH_COLOR, -1)
                cv2.circle(self.mask, stroke[0], C.BRUSH_THICKNESS // 2, 255, -1)
            for a, b in zip(stroke, stroke[1:]):
                self._segment(a, b)

    def clear(self):
        self.canvas[:] = 0
        self.mask[:] = 0
        self.strokes = []
        self.current = []
        self.drawing = False
        self._smooth = []

    def undo(self):
        """Remove the last stroke. Returns True if something was removed."""
        if self.drawing:
            self._end_stroke()
        if not self.strokes:
            return False
        self.strokes.pop()
        self._redraw()
        return True

    # ---- output ------------------------------------------------------------
    def render(self, frame):
        """Blend the canvas over the frame and draw the pen marker."""
        out = frame.copy()
        if out.shape[:2] != self.mask.shape:
            return out
        sel = self.mask > 0
        out[sel] = self.canvas[sel]
        if self.cursor is not None:
            color = (0, 255, 0) if self.drawing else (255, 255, 255)
            cv2.circle(out, self.cursor, C.BRUSH_THICKNESS + 4, color, 2)
        return out

    def save(self, path):
        """Save the drawing as a transparent PNG. Returns True on success."""
        rgba = np.dstack([self.canvas, self.mask])
        return bool(cv2.imwrite(str(path), rgba))
