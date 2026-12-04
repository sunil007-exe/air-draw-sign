"""Offline text-to-speech on a background thread so video never blocks."""
import queue
import threading
import config as C


class TTSEngine:
    def __init__(self):
        self.q = queue.Queue()
        self.error = None        # last error message, shown by the UI
        self.speaking = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        while True:
            text = self.q.get()
            if text is None:
                break
            self.speaking = True
            try:
                import pyttsx3
                # A fresh engine per utterance avoids the well-known
                # "second runAndWait() hangs" bug on several platforms.
                engine = pyttsx3.init()
                engine.setProperty("rate", C.TTS_RATE)
                engine.say(text)
                engine.runAndWait()
                try:
                    engine.stop()
                except Exception:
                    pass
                self.error = None
            except Exception as exc:
                self.error = str(exc) or exc.__class__.__name__
            finally:
                self.speaking = False

    def speak(self, text, replace=True):
        """Queue text. With replace=True stale pending speech is dropped."""
        text = (text or "").strip()
        if not text:
            return False
        if replace:
            try:
                while True:
                    self.q.get_nowait()
            except queue.Empty:
                pass
        self.q.put(text)
        return True

    def stop(self):
        self.q.put(None)
