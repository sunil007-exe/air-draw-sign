"""Majority vote, hold-to-confirm, fire-once, cooldown and sentence state."""
import time
from collections import Counter, deque
import config as C


class SentenceBuilder:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.history = deque(maxlen=C.VOTE_WINDOW)
        self.words = []              # gesture keys, e.g. ["open_palm", "three_fingers"]
        self._candidate = None
        self._hold_start = None
        self._fired = False
        self._last_fire = -1e9

    # ---- recognition -------------------------------------------------------
    def _vote(self):
        if not self.history:
            return None
        value, count = Counter(self.history).most_common(1)[0]
        return value if count >= len(self.history) // 2 + 1 else None

    def update(self, gesture, hand_present=True):
        """Feed one frame. Returns (confirmed_key_or_None, progress 0..1).

        - A gesture is confirmed once, after HOLD_SECONDS of steady hold.
        - It cannot repeat until the hand leaves or the gesture changes.
        - COOLDOWN_SECONDS must pass between confirmations.
        - Losing the hand resets the progress immediately.
        """
        if not hand_present:
            self.reset_hold()
            return None, 0.0

        self.history.append(gesture)
        voted = self._vote()
        now = self.clock()

        if voted is None:
            self._candidate = self._hold_start = None
            self._fired = False
            return None, 0.0

        if voted != self._candidate:
            self._candidate, self._hold_start, self._fired = voted, now, False
            return None, 0.0

        elapsed = now - self._hold_start
        progress = min(1.0, max(0.0, elapsed / C.HOLD_SECONDS))
        if elapsed >= C.HOLD_SECONDS and not self._fired \
                and (now - self._last_fire) >= C.COOLDOWN_SECONDS:
            self._fired = True
            self._last_fire = now
            return voted, 1.0
        return None, progress

    def reset_hold(self):
        self.history.clear()
        self._candidate = self._hold_start = None
        self._fired = False

    # ---- sentence ----------------------------------------------------------
    def add_word(self, key):
        if len(self.words) >= C.MAX_WORDS:
            return False
        self.words.append(key)
        return True

    def delete_last(self):
        if self.words:
            self.words.pop()
            return True
        return False

    def clear_sentence(self):
        self.words = []

    def get_sentence(self):
        return list(self.words)

    def display_words(self):
        return [C.word_for(k) for k in self.words]

    def speech_text(self):
        return " ".join(C.speech_for(k) for k in self.words if C.speech_for(k))
