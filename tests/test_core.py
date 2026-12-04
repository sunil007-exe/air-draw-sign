"""Unit and integration tests. Run: python -m unittest discover -s tests -p "test_*.py" """
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from collect_data import synthetic_hand, run_synthetic_generation
from gesture_classifier import classify_rules, extract_features, GestureClassifier
from sentence_builder import SentenceBuilder


class FakeClock:
    def __init__(self): self.t = 100.0
    def __call__(self): return self.t
    def advance(self, s): self.t += s


def run_frames(builder, clock, gesture, seconds, fps=30, hand=True):
    """Feed frames for `seconds`; return list of confirmations."""
    out = []
    for _ in range(int(seconds * fps)):
        clock.advance(1 / fps)
        confirmed, _ = builder.update(gesture, hand)
        if confirmed:
            out.append(confirmed)
    return out


class ClassifierTests(unittest.TestCase):
    def test_rules_recognise_all_12_gestures(self):
        rng = np.random.default_rng(7)
        for key in C.GESTURE_KEYS_ORDER:
            hits = sum(classify_rules(synthetic_hand(key, rng)) == key for _ in range(60))
            self.assertGreaterEqual(hits / 60, 0.9, f"{key}: {hits}/60")

    def test_unrecognised_pose_returns_none(self):
        # thumb pointing sideways: not clearly up or down, so no Yes/No
        hand = synthetic_hand("thumbs_up", np.random.default_rng(3))
        hand[4, 1] = hand[2, 1]
        hand[3, 1] = hand[2, 1]
        hand[4, 0] = hand[2, 0] - 0.2
        hand[3, 0] = hand[2, 0] - 0.1
        self.assertIsNone(classify_rules(hand))

    def test_feature_vector_shape_and_translation_invariance(self):
        rng = np.random.default_rng(1)
        hand = synthetic_hand("open_palm", rng)
        f1 = extract_features(hand)
        shifted = hand.copy()
        shifted[:, :2] += 0.1
        self.assertEqual(f1.shape, (C.FEATURE_COUNT,))
        np.testing.assert_allclose(f1, extract_features(shifted), atol=1e-5)

    def test_rules_mode_has_no_model(self):
        self.assertEqual(GestureClassifier("rules").source, "rules")

    def test_synthetic_csv_generation(self):
        with tempfile.TemporaryDirectory() as d:
            csv_file = Path(d) / "g.csv"
            self.assertTrue(run_synthetic_generation(csv_file, 3))
            self.assertEqual(len(csv_file.read_text().strip().splitlines()), 1 + 3 * 12)
            self.assertFalse(run_synthetic_generation(csv_file, 3))  # refuses to overwrite


class SentenceBuilderTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.b = SentenceBuilder(self.clock)

    def test_hold_one_second_confirms(self):
        self.assertEqual(run_frames(self.b, self.clock, "open_palm", 1.5), ["open_palm"])

    def test_release_before_hold_never_confirms(self):
        self.assertEqual(run_frames(self.b, self.clock, "open_palm", 0.8), [])
        self.assertEqual(run_frames(self.b, self.clock, None, 1.0), [])

    def test_five_second_hold_fires_once(self):
        self.assertEqual(len(run_frames(self.b, self.clock, "peace_sign", 5)), 1)

    def test_hand_leaving_resets_progress_and_allows_repeat(self):
        run_frames(self.b, self.clock, "open_palm", 1.5)
        _, progress = self.b.update("open_palm", hand_present=False)
        self.assertEqual(progress, 0.0)
        run_frames(self.b, self.clock, None, 1.0, hand=False)   # past the cooldown
        self.assertEqual(len(run_frames(self.b, self.clock, "open_palm", 1.5)), 1)

    def test_gesture_change_confirms_new_gesture(self):
        got = run_frames(self.b, self.clock, "open_palm", 1.5)
        got += run_frames(self.b, self.clock, "three_fingers", 3.0)
        self.assertEqual(got, ["open_palm", "three_fingers"])

    def test_single_noisy_frame_is_voted_out(self):
        got = []
        for i in range(60):
            self.clock.advance(1 / 30)
            g = "pinky" if i == 20 else "open_palm"
            c, _ = self.b.update(g)
            got += [c] if c else []
        self.assertEqual(got, ["open_palm"])

    def test_progress_rises_during_hold(self):
        progress = 0
        for _ in range(15):
            self.clock.advance(1 / 30)
            _, progress = self.b.update("open_palm")
        self.assertTrue(0.3 < progress < 0.7)

    def test_max_words_and_delete(self):
        for _ in range(C.MAX_WORDS):
            self.assertTrue(self.b.add_word("open_palm"))
        self.assertFalse(self.b.add_word("open_palm"))
        self.assertTrue(self.b.delete_last())
        self.assertEqual(len(self.b.get_sentence()), C.MAX_WORDS - 1)

    def test_speech_text_skips_empty_and_maps_words(self):
        for k in ("open_palm", "three_fingers", "peace_sign"):
            self.b.add_word(k)
        self.assertEqual(self.b.speech_text(), "Hello Water Thank you")


class AirDrawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cv2  # noqa: F401
            from airdraw import AirDraw
            cls.AirDraw = AirDraw
        except ImportError:
            raise unittest.SkipTest("OpenCV not installed")

    @staticmethod
    def hand(pinch):
        lm = np.zeros((21, 3), dtype=np.float32)
        lm[0], lm[9] = [0.5, 0.8, 0], [0.5, 0.5, 0]       # palm size 0.3 * h
        lm[8] = [0.5, 0.3, 0]
        lm[4] = [0.5, 0.31, 0] if pinch else [0.7, 0.3, 0]
        return lm

    def test_pinch_draws_and_release_ends_stroke(self):
        a = self.AirDraw(640, 480)
        for x in range(5):
            h = self.hand(True); h[8][0] += x * 0.02; h[4][0] += x * 0.02
            a.update(h, True)
        self.assertTrue(a.drawing)
        a.update(self.hand(False), True)
        self.assertFalse(a.drawing)
        self.assertEqual(len(a.strokes), 1)
        self.assertGreater(int(a.mask.sum()), 0)

    def test_no_connecting_line_between_strokes(self):
        a = self.AirDraw(640, 480)
        for x0 in (0.2, 0.8):
            for i in range(4):
                h = self.hand(True); h[8][0] = h[4][0] = x0 + i * 0.01
                a.update(h, True)
            a.update(self.hand(False), True)
        self.assertEqual(len(a.strokes), 2)
        self.assertEqual(int(a.mask[:, 320].sum()), 0)    # nothing drawn between them

    def test_words_mode_never_draws(self):
        a = self.AirDraw(640, 480)
        a.update(self.hand(True), False)
        self.assertEqual(len(a.strokes), 0)
        self.assertEqual(int(a.mask.sum()), 0)

    def test_undo_clear_and_save(self):
        a = self.AirDraw(640, 480)
        for _ in range(2):
            for i in range(4):
                h = self.hand(True); h[8][0] = h[4][0] = 0.3 + i * 0.02
                a.update(h, True)
            a.update(self.hand(False), True)
        self.assertTrue(a.undo())
        self.assertEqual(len(a.strokes), 1)
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(a.save(Path(d) / "x.png"))
            self.assertTrue((Path(d) / "x.png").stat().st_size > 0)
        a.clear()
        self.assertEqual(int(a.mask.sum()), 0)
        self.assertFalse(a.undo())


if __name__ == "__main__":
    unittest.main()
