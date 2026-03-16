"""
Sound Manager – plays beep / alarm when unmasked person detected
"""
import threading
import time
import os
import math
import struct
import wave
import io
import logging

log = logging.getLogger(__name__)

_pygame_ok = False
try:
    import pygame
    pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
    _pygame_ok = True
except Exception as e:
    log.warning(f"pygame not available: {e}")


def _generate_beep_wav(frequency=880, duration=0.25, volume=0.8, sample_rate=44100):
    """Generate a WAV beep as bytes."""
    n_samples = int(sample_rate * duration)
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        data = b''
        for i in range(n_samples):
            t = i / sample_rate
            # slight fade in/out
            env = 1.0
            fade = 0.05
            if t < fade:
                env = t / fade
            elif t > duration - fade:
                env = (duration - t) / fade
            val = int(32767 * volume * env * math.sin(2 * math.pi * frequency * t))
            data += struct.pack('<h', val)
        wf.writeframes(data)
    return buf.getvalue()


class SoundManager:
    def __init__(self, beep_interval: float = 2.0):
        self._interval = beep_interval
        self._active = False
        self._thread = None
        self._lock = threading.Lock()
        self._sound = None
        self._last_beep = 0.0
        self._load_sound()

    def _load_sound(self):
        if not _pygame_ok:
            return
        try:
            wav_bytes = _generate_beep_wav(frequency=880, duration=0.3, volume=0.9)
            self._sound = pygame.mixer.Sound(io.BytesIO(wav_bytes))
            log.info("Beep sound generated OK")
        except Exception as e:
            log.warning(f"Could not load sound: {e}")

    def play_once(self):
        """Play a single beep immediately (non-blocking)."""
        now = time.time()
        if now - self._last_beep < 0.5:
            return
        self._last_beep = now
        if _pygame_ok and self._sound:
            try:
                self._sound.play()
            except Exception as e:
                log.debug(f"Sound play error: {e}")
        else:
            # Terminal bell fallback
            print("\a", end="", flush=True)

    def start_alarm(self):
        """Start continuous alarm loop."""
        with self._lock:
            if self._active:
                return
            self._active = True
            self._thread = threading.Thread(target=self._alarm_loop, daemon=True)
            self._thread.start()

    def stop_alarm(self):
        """Stop continuous alarm."""
        with self._lock:
            self._active = False

    def _alarm_loop(self):
        while self._active:
            self.play_once()
            time.sleep(self._interval)

    def update(self, has_violation: bool):
        """Call each frame: starts/stops alarm based on violation presence."""
        if has_violation:
            self.start_alarm()
        else:
            self.stop_alarm()

    def set_interval(self, interval: float):
        self._interval = max(0.5, interval)

    @property
    def is_active(self):
        return self._active


# Singleton
sound_manager = SoundManager()
