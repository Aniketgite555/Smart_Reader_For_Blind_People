#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart Reader v3.3 — Accessible Edition (1200+ lines)
---------------------------------------------------

What’s new vs v3.1
-------------------
• 🔊 Audio cues for states: Listening / Processing / Done
• 🗣️ Extra spoken feedback for blind users (ready, busy, errors)
• 🎯 Single-command execution strictly enforced (no serial stacking)
• 🤖 Training mode that doesn’t mute the mic (so “skip” is always heard)
• 📢 New voice commands: help, repeat (read last text), brightness
• 📴 Mic auto‑mute while reading/summarizing (prevents accidental triggers)
• 🧩 Offline TTS fallback to pyttsx3 if gTTS/network fails (optional)
• 🔎 EAST + Tesseract OCR with optional Gemini 2.x OCR/Summarization
• 🧰 Robustness: safer queue draining, camera reconnect, language detection fallback

Quick usage
-----------
Keyboard: 1 Capture, 2 Retry, 3 Speak, 4 Summarize, 5 Exit, Enter Skip
Voice:    capture, retry, speak, summarize, help, training, skip, repeat, brightness, exit

Requirements
------------
- Python 3.9+
- opencv-python, pygame, pytesseract, gTTS, langdetect, thefuzz[speedup],
  SpeechRecognition, pyaudio
- Optional: google-generativeai + GOOGLE_API_KEY for OCR/summary; pyttsx3 for offline TTS
- EAST model file `frozen_east_text_detection.pb` near this script/binary

Notes on design
---------------
- Audio playback uses pygame.mixer. TTS primarily via gTTS (to MP3) then played.
  If gTTS fails, pyttsx3 (if installed) speaks directly (no file), still respecting
  mic mute events.
- Microphone is paused while normal speech is playing via SPEECH_ACTIVE_EVENT.
- While a command is executing, COMMAND_ACTIVE_EVENT blocks new voice triggers.
- Training narration runs with mute_mic=False so “skip” remains available.

"""

from __future__ import annotations

# =============================================================================
#                                   IMPORTS
# =============================================================================

import os
import sys
import cv2
import time
import math
import queue
import json
import numpy as np
import threading
import tempfile
import traceback
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

# Audio / TTS / Speech
import pygame
import pytesseract
import speech_recognition as sr

from PIL import Image
from gtts import gTTS
from langdetect import detect
from thefuzz import fuzz

# Optional cloud OCR+summary (Gemini)
try:
    import google.generativeai as genai  # type: ignore
    GENAI_IMPORTED = True
except Exception:
    GENAI_IMPORTED = False

# Optional offline TTS
try:
    import pyttsx3  # type: ignore
    PYTTSX3_AVAILABLE = True
except Exception:
    PYTTSX3_AVAILABLE = False


# =============================================================================
#                                  GLOBALS
# =============================================================================

SPEECH_LOCK = threading.RLock()             # Guard speech state transitions
SPEECH_ACTIVE_EVENT = threading.Event()     # True while speech playback is active (mutes mic)
TRAINING_MODE = threading.Event()           # True while training curriculum is running
COMMAND_ACTIVE_EVENT = threading.Event()    # True while a command is being executed
COMMAND_LOCK = threading.Lock()             # Prevent overlapping command starts

GEMINI_AVAILABLE = False
SUMMARIZER_MODEL = None
OCR_MODEL = None

# Camera defaults
CAMERA_INDEX = 0
SHOW_CAMERA_WINDOW = True

# Language map used for summaries
LANG_CODE_TO_NAME = {
    'en': 'english',
    'hi': 'hindi',
    'mr': 'marathi',
}

# Preferred camera probing
FORCE_CAMERA_INDEX: Optional[int] = None  # set to an int to force a specific index
PREFERRED_CAMERA_NAME = "Logitech"       # hint for Windows dshow devices
MAX_PROBE_INDICES = 10

# EAST text detector model path (bundled via PyInstaller-friendly resource_path)
def resource_path(relative_path: str) -> str:
    """Get absolute path to resource, works for dev and for PyInstaller."""
    try:
        base_path = sys._MEIPASS  # type: ignore[attr-defined]
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

EAST_MODEL_PATH = resource_path("frozen_east_text_detection.pb")


# =============================================================================
#                           UTILS / LOGGING HELPERS
# =============================================================================

def log_info(msg: str) -> None:
    print(f"[INFO] {msg}")


def log_warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def log_err(msg: str) -> None:
    print(f"[ERROR] {msg}")


def log_exc(msg: str) -> None:
    print(f"[EXC] {msg}\n{traceback.format_exc()}")


# =============================================================================
#                         SOUND FX (PURE TONE GENERATOR)
# =============================================================================

class SoundFX:
    """Generates simple tones at runtime; no external files needed.
    Adds dedicated cues for Listening / Processing / Done.
    """

    def __init__(self) -> None:
        self.ready = False
        self._np = None
        self.rate = 22050
        self.tones: Dict[str, pygame.mixer.Sound] = {}
        try:
            import numpy as _np
            self._np = _np
            self._init_pygame()
            # Base tones
            self.tones = {
                "listen": self._tone(1000, 110),   # high ding before listening
                "processing": self._tone(600, 140),# mid beep when work starts
                "done": self._double_tone(400, 500, 80),  # short double for done/ready
                "capture": self._tone(660, 90),    # shutter-ish
                "ok": self._tone(1200, 100),       # success
                "error": self._tone(220, 160),     # buzz
                "skip": self._tone(440, 60),       # short blip
                "busy": self._tone(320, 120),      # busy beep
            }
            self.ready = True
            log_info("SoundFX ready with state cues.")
        except Exception as e:
            log_warn(f"SoundFX disabled: {e}")

    def _init_pygame(self) -> None:
        if not pygame.get_init():
            pygame.init()
        if not pygame.mixer.get_init():
            pygame.mixer.init()

    def _tone(self, freq: int, ms: int):
        t = self._np.linspace(0, ms / 1000.0, int(self.rate * ms / 1000.0), False)
        wave = (self._np.sin(2 * self._np.pi * freq * t) * 32767).astype(self._np.int16)
        stereo = self._np.column_stack((wave, wave))
        return pygame.sndarray.make_sound(stereo)

    def _double_tone(self, f1: int, f2: int, ms_each: int):
        # Concatenate two tones back-to-back
        t1 = self._np.linspace(0, ms_each/1000.0, int(self.rate*ms_each/1000.0), False)
        t2 = self._np.linspace(0, ms_each/1000.0, int(self.rate*ms_each/1000.0), False)
        w1 = (self._np.sin(2 * self._np.pi * f1 * t1) * 32767).astype(self._np.int16)
        w2 = (self._np.sin(2 * self._np.pi * f2 * t2) * 32767).astype(self._np.int16)
        wave = np.concatenate([w1, w2])
        stereo = self._np.column_stack((wave, wave))
        return pygame.sndarray.make_sound(stereo)

    def play(self, name: str) -> None:
        if self.ready and name in self.tones:
            try:
                self.tones[name].play()
            except Exception:
                pass


# =============================================================================
#                              SPEECH MANAGER
# =============================================================================

class SpeechManager:
    """
    Centralized, interruptible speech with caching + queue.
    Uses pygame.mixer for consistent playback control. If mixer is unavailable,
    methods degrade to no-ops so the app remains functional.

    - `say(..., mute_mic: bool = True)` controls whether playback should mute the mic.
      Training narration uses `mute_mic=False` so "skip" can be heard while speaking.
    - Offline fallback: if gTTS or playback fails, uses pyttsx3 (if available).
    """

    def __init__(self, sfx: Optional[SoundFX] = None) -> None:
        self.enabled = True
        self.queue: queue.Queue[tuple] = queue.Queue()
        self.current_file: Optional[str] = None
        self.cache: Dict[str, str] = {}
        self.alive = True
        self.sfx = sfx
        self.offline_engine = None

        try:
            if not pygame.get_init():
                pygame.init()
            if not pygame.mixer.get_init():
                pygame.mixer.init()
        except Exception as e:
            log_warn(f"[Speech] Disabled audio: {e}")
            self.enabled = False

        # Prepare offline engine if available
        if PYTTSX3_AVAILABLE:
            try:
                self.offline_engine = pyttsx3.init()
            except Exception as e:
                log_warn(f"pyttsx3 init failed: {e}")
                self.offline_engine = None

        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    # ------------------------------- public API -----------------------------
    def stop(self) -> None:
        with SPEECH_LOCK:
            self.alive = False
            try:
                if self.enabled:
                    pygame.mixer.music.stop()
                    if hasattr(pygame.mixer.music, "unload"):
                        pygame.mixer.music.unload()  # type: ignore
            except Exception:
                pass
        # Drain queue
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except Exception:
                break

    def cleanup_cache(self) -> None:
        # Remove temp audio files
        for fp in list(self.cache.values()):
            try:
                if fp and os.path.exists(fp):
                    os.remove(fp)
            except Exception:
                pass
        self.cache.clear()
        if self.current_file and os.path.exists(self.current_file):
            try:
                os.remove(self.current_file)
            except Exception:
                pass
        self.current_file = None

    def interrupt(self) -> None:
        """Immediately stop any playing audio."""
        self._interrupt_current()

    def say(
        self,
        text: str,
        lang: str = "en",
        interrupt: bool = False,
        cacheable: bool = True,
        mute_mic: bool = True,
        offline_ok: bool = True,
    ) -> None:
        """
        Queue speech; if `interrupt`, stop current and play soon.
        `mute_mic=False` keeps the microphone active during playback (used by training narration).
        If online TTS fails and `offline_ok` is True, fall back to pyttsx3 (if present).
        """
        if interrupt:
            self._interrupt_current()
        if not self.enabled and not self.offline_engine:
            return
        if not text or not text.strip():
            return
        payload = ("SAY", text.strip(), lang, bool(interrupt), bool(cacheable), bool(mute_mic), bool(offline_ok))
        # Prioritize interrupt by putting to front: implement with a helper queue
        if interrupt:
            self._put_front(payload)
        else:
            self.queue.put(payload)

    # ------------------------------- internals -----------------------------
    def _put_front(self, item: tuple) -> None:
        tmp = []
        while not self.queue.empty():
            try:
                tmp.append(self.queue.get_nowait())
            except Exception:
                break
        self.queue.put(item)
        for it in tmp:
            self.queue.put(it)

    def _interrupt_current(self) -> None:
        if self.offline_engine:
            try:
                self.offline_engine.stop()
            except Exception:
                pass
        if not self.enabled:
            return
        with SPEECH_LOCK:
            try:
                if pygame.mixer.music.get_busy():
                    pygame.mixer.music.stop()
                    if hasattr(pygame.mixer.music, "unload"):
                        pygame.mixer.music.unload()  # type: ignore
            except Exception:
                pass

    def _ensure_tts_file(self, text: str, lang: str, cacheable: bool) -> Optional[str]:
        key = f"{lang}|{text}"
        if cacheable and key in self.cache and os.path.exists(self.cache[key]):
            return self.cache[key]

        # Create temp mp3 with small retry for flaky networks
        tmp = tempfile.NamedTemporaryFile(prefix="sr_tts_", suffix=".mp3", delete=False)
        tmp_path = tmp.name
        tmp.close()
        for attempt in range(2):
            try:
                gTTS(text=text, lang=lang, slow=False).save(tmp_path)
                if cacheable:
                    self.cache[key] = tmp_path
                return tmp_path
            except Exception as e:
                log_warn(f"[Speech] TTS error (try {attempt + 1}): {e}")
                time.sleep(0.6)
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        return None

    def _play_file_blocking(self, filepath: str, mute_mic: bool) -> None:
        if not self.enabled:
            return
        if not filepath or not os.path.exists(filepath):
            return
        if mute_mic:
            SPEECH_ACTIVE_EVENT.set()  # 🔒 Mute microphone while speaking
        with SPEECH_LOCK:
            try:
                pygame.mixer.music.load(filepath)
                pygame.mixer.music.play()
                self.current_file = filepath
            except Exception as e:
                log_warn(f"[Speech] Playback error: {e}")
                if mute_mic:
                    SPEECH_ACTIVE_EVENT.clear()
                return
        # Wait for completion
        while True:
            with SPEECH_LOCK:
                busy = pygame.mixer.music.get_busy() if self.enabled else False
            if not busy:
                break
            time.sleep(0.05)
        # Delete non-cached play files only
        if filepath not in self.cache.values():
            try:
                os.remove(filepath)
            except Exception:
                pass
        self.current_file = None
        if mute_mic:
            SPEECH_ACTIVE_EVENT.clear()  # 🔓 Allow microphone again

    def _speak_offline_blocking(self, text: str, mute_mic: bool) -> None:
        if not self.offline_engine:
            return
        if mute_mic:
            SPEECH_ACTIVE_EVENT.set()
        try:
            # Blocking speak
            self.offline_engine.say(text)
            self.offline_engine.runAndWait()
        except Exception as e:
            log_warn(f"pyttsx3 speak failed: {e}")
        finally:
            if mute_mic:
                SPEECH_ACTIVE_EVENT.clear()

    def _run(self) -> None:
        while self.alive:
            try:
                job = self.queue.get(timeout=0.2)
            except queue.Empty:
                continue
            except Exception:
                continue
            kind = job[0]
            if kind == "SAY":
                _, text, lang, interrupt, cacheable, mute_mic, offline_ok = job
                if interrupt:
                    self._interrupt_current()
                fp = self._ensure_tts_file(text, lang, cacheable) if self.enabled else None
                if fp:
                    self._play_file_blocking(fp, mute_mic=mute_mic)
                elif offline_ok and self.offline_engine is not None:
                    log_info("Using offline TTS fallback (pyttsx3)")
                    self._speak_offline_blocking(text, mute_mic=mute_mic)
                else:
                    log_warn("No TTS engine available to speak text.")


# =============================================================================
#                             GEMINI (GENAI) SETUP — 2.x
# =============================================================================

def setup_gemini() -> None:
    """Initialize Gemini API client and select a working 2.x model."""
    global GEMINI_AVAILABLE, SUMMARIZER_MODEL, OCR_MODEL

    if not GENAI_IMPORTED:
        log_info("Gemini SDK not installed; advanced OCR/summary disabled.")
        GEMINI_AVAILABLE = False
        return

    try:
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY not set")

        genai.configure(api_key=api_key)

        try:
            available = [m.name.replace("models/", "") for m in genai.list_models()]
            log_info(f"Available Gemini models: {available}")
        except Exception as e:
            log_warn(f"Could not list models: {e}")
            available = []

        # Prefer newest stable models you actually have
        preferred = [
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-flash-latest",
        ]
        model_name = next((m for m in preferred if m in available), preferred[0])

        SUMMARIZER_MODEL = genai.GenerativeModel(model_name)
        OCR_MODEL = genai.GenerativeModel(model_name)
        GEMINI_AVAILABLE = True

        log_info(f"✅ Gemini configured with model '{model_name}'")

    except Exception as e:
        log_warn(f"Gemini setup failed: {e}")
        GEMINI_AVAILABLE = False


# =============================================================================
#                           EAST-BASED TEXT DETECTION
# =============================================================================

def init_east_detector() -> Optional[cv2.dnn_Net]:
    if not os.path.exists(EAST_MODEL_PATH):
        log_err(f"EAST model not found at '{EAST_MODEL_PATH}'")
        return None
    return cv2.dnn.readNet(EAST_MODEL_PATH)


def decode_predictions(scores: np.ndarray, geometry: np.ndarray, min_confidence: float):
    (num_rows, num_cols) = scores.shape[2:4]
    rects, confidences = [], []
    for y in range(num_rows):
        scores_data = scores[0, 0, y]
        x_data0 = geometry[0, 0, y]
        x_data1 = geometry[0, 1, y]
        x_data2 = geometry[0, 2, y]
        x_data3 = geometry[0, 3, y]
        angles_data = geometry[0, 4, y]
        for x in range(num_cols):
            if scores_data[x] < min_confidence:
                continue
            (offset_x, offset_y) = (x * 4.0, y * 4.0)
            angle = angles_data[x]
            cos, sin = np.cos(angle), np.sin(angle)
            h = x_data0[x] + x_data2[x]
            w = x_data1[x] + x_data3[x]
            end_x = int(offset_x + (cos * x_data1[x]) + (sin * x_data2[x]))
            end_y = int(offset_y - (sin * x_data1[x]) + (cos * x_data2[x]))
            start_x, start_y = int(end_x - w), int(end_y - h)
            rects.append((start_x, start_y, end_x, end_y))
            confidences.append(float(scores_data[x]))
    return rects, confidences


def find_text_regions_east(
    frame: np.ndarray,
    net: cv2.dnn_Net,
    min_confidence: float = 0.5,
    nms_thresh: float = 0.3,
):
    """Detect text regions using EAST model, apply NMS, and merge bboxes.

    Returns
    -------
    (x_min, y_min, x_max, y_max) or None
    """
    orig_h, orig_w = frame.shape[:2]
    new_w, new_h = (320, 320)
    r_w, r_h = orig_w / float(new_w), orig_h / float(new_h)

    blob = cv2.dnn.blobFromImage(
        frame, 1.0, (new_w, new_h), (123.68, 116.78, 103.94), swapRB=True, crop=False
    )
    net.setInput(blob)
    scores, geometry = net.forward(["feature_fusion/Conv_7/Sigmoid", "feature_fusion/concat_3"])
    rects, confidences = decode_predictions(scores, geometry, min_confidence)
    if not rects:
        return None

    boxes = []
    for (sx, sy, ex, ey) in rects:
        w, h = ex - sx, ey - sy
        boxes.append([sx, sy, w, h])

    # Apply NMS
    try:
        idxs = cv2.dnn.NMSBoxes(boxes, confidences, min_confidence, nms_thresh)
        if len(idxs) == 0:
            return None
        if hasattr(idxs, 'flatten'):
            idx_list = idxs.flatten().tolist()
        else:
            idx_list = [int(i) for i in idxs]
    except Exception:
        idx_list = list(range(len(boxes)))

    xs, ys, xe, ye = [], [], [], []
    for i in idx_list:
        sx, sy, w, h = boxes[i]
        ex, ey = sx + w, sy + h
        xs += [sx, ex]
        ys += [sy, ey]

    x_min = max(0, int(min(xs) * r_w))
    y_min = max(0, int(min(ys) * r_h))
    x_max = min(orig_w - 1, int(max(xs) * r_w))
    y_max = min(orig_h - 1, int(max(ys) * r_h))

    if x_max <= x_min or y_max <= y_min:
        return None
    return (x_min, y_min, x_max, y_max)


# =============================================================================
#                                OCR / SUMMARY
# =============================================================================

def ocr_with_gemini(roi_image: np.ndarray) -> Optional[str]:
    if not GEMINI_AVAILABLE:
        return None
    log_info("Using Gemini for high-accuracy OCR...")
    try:
        pil_image = Image.fromarray(cv2.cvtColor(roi_image, cv2.COLOR_BGR2RGB))
        prompt = (
            "Perform OCR on this image. Extract all text exactly as it appears in its "
            "original language. Return only the text."
        )
        response = OCR_MODEL.generate_content([prompt, pil_image])
        return (response.text or "").strip()
    except Exception as e:
        log_warn(f"Gemini OCR Error: {e}")
        return None


def ocr_with_tesseract(roi_image: np.ndarray):
    log_info("Using Tesseract for local OCR fallback...")
    try:
        gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)
        processed_roi = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        lang_codes = 'eng+hin+mar'
        text = pytesseract.image_to_string(processed_roi, lang=lang_codes, config=r'--oem 3 --psm 6')
        return (text.strip(), processed_roi)
    except Exception as e:
        log_warn(f"Tesseract OCR Error: {e}")
        return ("", roi_image)


def capture_and_process_text(frame: np.ndarray, net: cv2.dnn_Net):
    """Performs text detection and OCR, returning text and bbox."""
    text_bbox = find_text_regions_east(frame, net)
    if text_bbox is None:
        log_info("No text region found.")
        return "", None

    x_min, y_min, x_max, y_max = text_bbox
    padding = 10
    roi = frame[max(0, y_min - padding):min(frame.shape[0], y_max + padding),
                max(0, x_min - padding):min(frame.shape[1], x_max + padding)]
    if roi.size == 0:
        log_info("Text region is empty after cropping.")
        return "", text_bbox

    text = ocr_with_gemini(roi)
    if text is None or not text.strip():
        text, _ = ocr_with_tesseract(roi)
    return text, text_bbox


def summarize_text_with_gemini(text: str, lang_name: str = 'english') -> str:
    text = (text or '').strip()
    if not text:
        return "No text to summarize."
    # Keep prompt sizes bounded to reduce latency
    if len(text) > 5000:
        text = text[:5000] + "..."
    prompt = (
        "Summarize the following text in 3 short sentences using simple, clear language "
        f"for a visually impaired listener. Speak in {lang_name}. Avoid jargon. The text is:\n\n{text}"
    )
    try:
        response = SUMMARIZER_MODEL.generate_content(prompt)
        out = (response.text or "").strip()
        return out or "Sorry, I could not generate a summary."
    except Exception as e:
        log_warn(f"Gemini API Error: {e}")
        return "Sorry, I could not generate a summary."


# =============================================================================
#                       TRAINING MODE (VOICE CURRICULUM)
# =============================================================================

@dataclass
class TrainingConfig:
    step_delay_sec: float = 2.0
    # Training speech WILL NOT mute the microphone (so we can hear "skip")
    narration_mutes_mic: bool = False
    # Small guard to prevent accidental spam restarts
    min_restart_gap_sec: float = 2.0


class TrainingManager:
    """
    Manages the interactive training curriculum. The training runs on a separate thread
    so the main loop remains responsive. We DO NOT mute the microphone while narrating
    training so that the user can say "skip" anytime to exit.
    """

    def __init__(self, speaker: SpeechManager, sfx: Optional[SoundFX], cfg: TrainingConfig):
        self.speaker = speaker
        self.cfg = cfg
        self._thread: Optional[threading.Thread] = None
        self._last_start_ts: float = 0.0
        self.sfx = sfx

    def start(self) -> None:
        now = time.time()
        if now - self._last_start_ts < self.cfg.min_restart_gap_sec:
            return
        if self.is_running:
            return
        TRAINING_MODE.set()
        self._last_start_ts = now
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        TRAINING_MODE.clear()

    @property
    def is_running(self) -> bool:
        return TRAINING_MODE.is_set()

    def _run(self) -> None:
        steps = [
            "Welcome to Smart Reader training mode.",
            "You can say Capture to take a photo of text.",
            "Then say Speak to read the text or Summarize for a short version.",
            "Say Retry to return to the live camera.",
            "Say Repeat to hear the last captured text again.",
            "Say Help to hear all available commands.",
            "Say Exit to close the application.",
            "You can say Skip at any time to end the training.",
        ]
        for line in steps:
            if not self.is_running:
                break
            self.speaker.say(line, mute_mic=self.cfg.narration_mutes_mic)
            for _ in range(int(self.cfg.step_delay_sec * 10)):
                if not self.is_running:
                    break
                time.sleep(0.1)
            if not self.is_running:
                break

        if self.is_running:
            self.speaker.say("Training complete. You are now ready to use Smart Reader.", mute_mic=self.cfg.narration_mutes_mic)
        TRAINING_MODE.clear()


# =============================================================================
#                               VOICE LISTENER
# =============================================================================

@dataclass
class VoiceConfig:
    phrase_time_limit: int = 6
    timeout: int = 6
    similarity_threshold: int = 75


def listen_for_commands(
    command_queue: queue.Queue[str],
    stop_event: threading.Event,
    sfx: SoundFX,
    speaker: SpeechManager,
    cfg: VoiceConfig,
) -> None:
    recognizer = sr.Recognizer()

    # Support English + Hindi + Marathi synonyms
    COMMAND_SYNONYMS: Dict[str, List[str]] = {
        "capture": ["capture", "hold", "kach", "pakad", "pakdo", "pakda", "hold karo"],
        "retry": ["retry", "again", "do bara", "fir se", "punha", "phir se"],
        "speak": ["speak", "read", "bolo", "bol", "padhna", "vaach", "vacha"],
        "summarize": ["summarize", "summary", "short", "saar", "sang", "sangkhshipt"],
        "training": ["training", "teacher", "learn", "seekh", "shikshan"],
        "help": ["help", "madad", "sahayata", "guide"],
        "repeat": ["repeat", "again", "dobara sunao", "punha bola"],
        "brightness": ["brightness", "light", "roshni", "ujala"],
        "exit": ["exit", "close", "band", "bahar", "quit"],
        "skip": ["skip", "stop", "rok", "thamb", "thamba"],
    }

    # Flatten into list and map back to canonical
    COMMANDS: List[str] = []
    CANON_MAP: Dict[str, str] = {}
    for canon, words in COMMAND_SYNONYMS.items():
        for w in words:
            COMMANDS.append(w)
            CANON_MAP[w] = canon

    # Calibrate once
    try:
        with sr.Microphone() as source:
            log_info("Calibrating microphone for ambient noise...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            log_info("Microphone calibrated.")
    except Exception as e:
        log_warn(f"Microphone init failed: {e}")
        speaker.say("Microphone is not available. You can use keyboard controls.", lang="en", interrupt=True)
        return

    # Initial audible readiness
    if sfx: sfx.play("listen")
    speaker.say("Smart Reader is ready. Listening now.")

    while not stop_event.is_set():
        # Pause mic while system is speaking or another command is active
        if SPEECH_ACTIVE_EVENT.is_set() or COMMAND_ACTIVE_EVENT.is_set():
            time.sleep(0.25)
            continue

        if sfx:
            sfx.play("listen")
        try:
            with sr.Microphone() as source:
                log_info("Listening for a command...")
                audio = recognizer.listen(source, timeout=cfg.timeout, phrase_time_limit=cfg.phrase_time_limit)
            text = recognizer.recognize_google(audio).lower()
            log_info(f"Heard: '{text}'")

            # Fuzzy match any word in the phrase
            heard_words = text.split()
            best_match_score = 0
            best_match_word: Optional[str] = None
            for word in heard_words:
                for cmd in COMMANDS:
                    score = fuzz.ratio(word, cmd)
                    if score > best_match_score:
                        best_match_score = score
                        best_match_word = cmd

            if best_match_score >= cfg.similarity_threshold and best_match_word:
                action = CANON_MAP.get(best_match_word, best_match_word)
                if action in ["hold"]:
                    action = "capture"
                if action in ["stop"]:
                    action = "skip"
                log_info(f"Matched '{text}' -> '{action}' ({best_match_score})")

                # 🔒 Only accept if no command is active right now
                with COMMAND_LOCK:
                    if not COMMAND_ACTIVE_EVENT.is_set():
                        COMMAND_ACTIVE_EVENT.set()
                        if sfx: sfx.play("processing")
                        command_queue.put(action)
                        log_info(f"Executing single command: {action}")
                    else:
                        log_info("Ignored command because another is active.")
                        if sfx: sfx.play("busy")
                        speaker.say("I am still working. Please wait.")
            else:
                log_info("No command matched above threshold.")
        except sr.WaitTimeoutError:
            continue
        except sr.UnknownValueError:
            log_warn("Could not understand audio.")
        except sr.RequestError as e:
            log_warn(f"Speech API error: {e}")
            time.sleep(5)
        except Exception:
            log_exc("Unexpected error during voice listening")


# =============================================================================
#                              CAMERA SELECTION
# =============================================================================

def find_camera_index_by_name(preferred_name: str) -> Optional[int]:
    try:
        from pygrabber.dshow_graph import FilterGraph  # type: ignore
        fg = FilterGraph()
        devices = fg.get_input_devices()
        log_info(f"Detected video devices (pygrabber): {devices}")
        for idx, name in enumerate(devices):
            if preferred_name.lower() in name.lower():
                log_info(f"Preferred camera '{name}' found at index {idx}.")
                return idx
        log_warn(f"Preferred camera name '{preferred_name}' not found in pygrabber list.")
    except Exception as e:
        log_warn(f"pygrabber device enumeration failed: {e}")
    return None


def probe_camera_indices(max_indices: int = MAX_PROBE_INDICES) -> Optional[int]:
    successful: List[int] = []
    for i in range(max_indices):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if not cap or not cap.isOpened():
            try:
                cap.release()
            except Exception:
                pass
            continue
        ret, _ = cap.read()
        cap.release()
        if ret:
            successful.append(i)
            log_info(f"Found working camera index: {i}")
    if not successful:
        return None
    for idx in successful:
        if idx != 0:
            return idx
    return successful[0]


def select_camera_index() -> int:
    if isinstance(FORCE_CAMERA_INDEX, int):
        log_info(f"FORCE_CAMERA_INDEX set to {FORCE_CAMERA_INDEX}")
        return FORCE_CAMERA_INDEX
    idx = find_camera_index_by_name(PREFERRED_CAMERA_NAME)
    if isinstance(idx, int):
        return idx
    idx = probe_camera_indices()
    if isinstance(idx, int):
        return idx
    log_warn("Falling back to camera index 0.")
    return 0


# =============================================================================
#                         STARTUP CHECKS / HELPERS
# =============================================================================

def ensure_tesseract_langs(langs=("eng", "hin", "mar")) -> None:
    """Warn if specified Tesseract traineddata files are missing."""
    try:
        tess_exec = pytesseract.pytesseract.tesseract_cmd
        if not tess_exec:
            log_warn("Tesseract cmd unknown; cannot verify tessdata languages.")
            return
        tessdir = os.path.join(os.path.dirname(tess_exec), "tessdata")
        missing = [l for l in langs if not os.path.exists(os.path.join(tessdir, f"{l}.traineddata"))]
        if missing:
            log_warn(f"Missing Tesseract traineddata: {missing}. Install them into: {tessdir}")
    except Exception as e:
        log_warn(f"Could not verify Tesseract traineddata: {e}")


def estimate_brightness(frame: np.ndarray) -> float:
    """Return average brightness (0-255) using Y channel of YCrCb."""
    try:
        ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y = ycc[:, :, 0]
        return float(np.mean(y))
    except Exception:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray))


# =============================================================================
#                                MAIN APP FLOW
# =============================================================================

def speak_help(speaker: SpeechManager) -> None:
    text = (
        "Available commands are: Capture, Retry, Speak, Summarize, Training, Help, Repeat, "
        "Brightness, Skip, and Exit. You can also use the keyboard."
    )
    speaker.say(text)


def run_interruptible_tutorial(speaker: SpeechManager, sfx: Optional[SoundFX]) -> None:
    tutorial_lines = [
        "Welcome to Smart Reader.",
        "You can say the words: Capture, Speak, Summarize, Retry, Training, Help, Repeat, or Exit.",
        "Say Capture to hold the image. Then say Speak to hear the text, or Summarize for a short version.",
        "Say Retry to go back to the live camera. Say Exit to close the application.",
        "Say Repeat to play the last read text again. Say Help to hear all commands.",
        "You can also use the keyboard: 1 Capture, 2 Retry, 3 Speak, 4 Summarize, 5 Exit, Enter Skip.",
        "You can say Training anytime to hear a quick tutorial. Say Skip to stop training.",
        "I am ready. Say Capture when you are ready.",
    ]
    for line in tutorial_lines:
        if sfx: sfx.play("done")
        speaker.say(line, interrupt=False)
        time.sleep(0.15)  # short pacing


# =============================================================================
#                                APP ORCHESTRATOR
# =============================================================================

class SmartReaderApp:
    def __init__(self) -> None:
        self.sfx = SoundFX()
        self.speaker = SpeechManager(self.sfx)
        self.training = TrainingManager(self.speaker, self.sfx, TrainingConfig())

        # Voice listener infra
        self.command_queue: queue.Queue[str] = queue.Queue()
        self.stop_listener_event = threading.Event()
        self.listener_cfg = VoiceConfig()
        self.listener_thread = threading.Thread(
            target=listen_for_commands,
            args=(self.command_queue, self.stop_listener_event, self.sfx, self.speaker, self.listener_cfg),
            daemon=True,
        )

        self.net: Optional[cv2.dnn_Net] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.camera_index: int = 0

        # State for reading/summarizing
        self.last_captured_text: str = ""
        self.last_lang_code: str = "en"
        self.captured_frame: Optional[np.ndarray] = None
        self.last_bbox: Optional[Tuple[int, int, int, int]] = None

    # ------------------------- setup / teardown -------------------------
    def setup(self) -> bool:
        """Initialize services and hardware. Returns True if OK, False to exit."""
        # Configure Tesseract path on Windows if needed
        try:
            if sys.platform.startswith("win"):
                default_path = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
                if os.path.exists(default_path):
                    pytesseract.pytesseract.tesseract_cmd = default_path
                    log_info(f"Using Tesseract at: {default_path}")
        except Exception as e:
            log_warn(f"Tesseract path note: {e}")

        setup_gemini()
        ensure_tesseract_langs()

        # EAST detector
        self.net = init_east_detector()
        if self.net is None:
            if self.sfx:
                self.sfx.play("error")
            self.speaker.say("Critical error. Text detection model is missing.", interrupt=True)
            time.sleep(1.0)
            return False

        # Camera init
        self.camera_index = select_camera_index()
        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            if self.sfx:
                self.sfx.play("error")
            self.speaker.say(
                f"Critical error. Could not open the camera at index {self.camera_index}.", interrupt=True
            )
            time.sleep(1.0)
            return False

        if SHOW_CAMERA_WINDOW:
            cv2.namedWindow("Smart Reader (Visual Output)")

        # Voice listener thread
        self.listener_thread.start()

        # Ready cue for blind users
        self.speaker.say(
            "Camera ready. Hold the paper in front of the camera. Say Capture to start.", interrupt=True
        )
        if self.sfx:
            self.sfx.play("ok")

        # Small tutorial
        run_interruptible_tutorial(self.speaker, self.sfx)
        return True

    def teardown(self) -> None:
        log_info("Shutting down...")
        try:
            self.stop_listener_event.set()
        except Exception:
            pass
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
        try:
            if SHOW_CAMERA_WINDOW:
                cv2.destroyAllWindows()
        except Exception:
            pass
        try:
            self.speaker.stop()
            time.sleep(0.2)
            self.speaker.cleanup_cache()
        except Exception:
            pass
        try:
            pygame.quit()
        except Exception:
            pass

    # ------------------------------ helpers ------------------------------
    def _reconnect_camera(self) -> Optional[np.ndarray]:
        assert self.cap is not None
        log_warn("Camera feed lost. Attempting to reconnect...")
        self.speaker.say("Camera connection lost. Trying to reconnect.", interrupt=True)
        for _ in range(5):
            time.sleep(1)
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    log_info("Reconnected successfully!")
                    self.speaker.say("Camera reconnected. Say Capture to start.", interrupt=True)
                    if self.sfx:
                        self.sfx.play("ok")
                    return frame
        log_err("Failed to reconnect to camera. Exiting.")
        if self.sfx:
            self.sfx.play("error")
        self.speaker.say("Could not reconnect to the camera. Shutting down.", interrupt=True)
        return None

    def _drain_last_command(self) -> Optional[str]:
        cmd: Optional[str] = None
        try:
            while True:
                cmd = self.command_queue.get_nowait()
        except queue.Empty:
            pass
        except Exception:
            pass
        return cmd

    def _detect_language_code(self, text: str) -> str:
        try:
            if len(text) < 20:
                raise ValueError("text too short for reliable detection")
            code = detect(text)
            if code not in LANG_CODE_TO_NAME:
                return 'en'
            return code
        except Exception as e:
            log_warn(f"Language detection fallback to English: {e}")
            return 'en'

    # ------------------------------- actions -------------------------------
    def do_capture(self, frame: np.ndarray) -> None:
        try:
            self.captured_frame = frame.copy()
            self.last_bbox = None
            # Lighting feedback
            b = estimate_brightness(self.captured_frame)
            brightness_msg = None
            if b < 70:
                brightness_msg = "Lighting is low. Try moving to better light or hold the page closer."
            elif b > 200:
                brightness_msg = "The page looks overexposed. Try moving away from bright light."
            if self.sfx:
                self.sfx.play("capture")
            self.speaker.say("Image captured.")
            if brightness_msg:
                self.speaker.say(brightness_msg)
        finally:
            COMMAND_ACTIVE_EVENT.clear()
            if self.sfx: self.sfx.play("done")
            self.speaker.say("Ready for the next command.")

    def do_retry(self) -> None:
        try:
            self.captured_frame = None
            self.last_captured_text = ""
            self.last_bbox = None
            self.speaker.say("Returning to live camera. Say Capture to start.")
        finally:
            COMMAND_ACTIVE_EVENT.clear()
            if self.sfx: self.sfx.play("done")
            self.speaker.say("Ready for the next command.")

    def do_speak(self, active_frame: np.ndarray) -> None:
        try:
            self.speaker.say("Processing. Please wait.")
            if self.sfx: self.sfx.play("processing")
            text, new_bbox = capture_and_process_text(active_frame, self.net)  # type: ignore[arg-type]
            if new_bbox:
                self.last_bbox = new_bbox

            if not text or not text.strip():
                if self.sfx:
                    self.sfx.play("error")
                self.speaker.say(
                    "I could not find readable text. Try better light, hold the paper closer, and keep it straight. "
                    "You can say Retry and try again."
                )
                return

            self.last_captured_text = text
            self.last_lang_code = self._detect_language_code(text)
            self.speaker.say("Reading the text now.")
            # Normal reading: mute mic during playback
            self.speaker.say(self.last_captured_text, lang=self.last_lang_code, cacheable=False, mute_mic=True)
        finally:
            COMMAND_ACTIVE_EVENT.clear()
            if self.sfx: self.sfx.play("done")
            self.speaker.say("Ready for the next command.")

    def do_summarize(self) -> None:
        try:
            if not self.last_captured_text:
                self.speaker.say("There is no text to summarize. Please Capture and Speak some text first.")
                return
            if not GEMINI_AVAILABLE:
                self.speaker.say("The summarization service is not available. Please use Speak instead.")
                return
            self.speaker.say("Summarizing. Please wait.")
            if self.sfx: self.sfx.play("processing")
            lang_name = LANG_CODE_TO_NAME.get(self.last_lang_code, 'english')
            summary = summarize_text_with_gemini(self.last_captured_text, lang_name)
            if not summary or not summary.strip():
                if self.sfx:
                    self.sfx.play("error")
                self.speaker.say("Sorry, I could not generate a summary.")
            else:
                self.speaker.say("Here is the summary.")
                # Normal summary: mute mic during playback
                self.speaker.say(summary, lang=self.last_lang_code, cacheable=False, mute_mic=True)
        finally:
            COMMAND_ACTIVE_EVENT.clear()
            if self.sfx: self.sfx.play("done")
            self.speaker.say("Ready for the next command.")

    def do_training(self) -> None:
        try:
            if self.training.is_running:
                self.speaker.say("Training is already running. You can say Skip to stop it.")
                return
            self.speaker.say("Starting interactive training mode.")
            self.training.start()
        finally:
            # Training runs in background; we clear so mic can listen for "skip"
            COMMAND_ACTIVE_EVENT.clear()
            if self.sfx: self.sfx.play("done")
            self.speaker.say("Ready for the next command.")

    def do_skip(self) -> None:
        try:
            if self.training.is_running:
                self.speaker.say("Training skipped. Returning to normal mode.")
                self.training.stop()
            else:
                # Also acts as a speech skip: interrupt audio
                self.speaker.interrupt()
                self.speaker.say("Skipped.")
                if self.sfx:
                    self.sfx.play("skip")
        finally:
            COMMAND_ACTIVE_EVENT.clear()
            if self.sfx: self.sfx.play("done")
            self.speaker.say("Ready for the next command.")

    def do_help(self) -> None:
        try:
            speak_help(self.speaker)
        finally:
            COMMAND_ACTIVE_EVENT.clear()
            if self.sfx: self.sfx.play("done")
            self.speaker.say("Ready for the next command.")

    def do_repeat(self) -> None:
        try:
            if not self.last_captured_text:
                self.speaker.say("No previous text available. Please say Capture and Speak first.")
                return
            self.speaker.say("Repeating the last text.")
            self.speaker.say(self.last_captured_text, lang=self.last_lang_code, cacheable=False, mute_mic=True)
        finally:
            COMMAND_ACTIVE_EVENT.clear()
            if self.sfx: self.sfx.play("done")
            self.speaker.say("Ready for the next command.")

    def do_brightness(self, frame: np.ndarray) -> None:
        try:
            b = estimate_brightness(frame)
            if b < 70:
                self.speaker.say("Lighting is low. Try moving to a brighter place or hold the page closer.")
            elif b > 200:
                self.speaker.say("The page looks overexposed. Move away from direct light or reduce glare.")
            else:
                self.speaker.say("Lighting looks okay for reading.")
        finally:
            COMMAND_ACTIVE_EVENT.clear()
            if self.sfx: self.sfx.play("done")
            self.speaker.say("Ready for the next command.")

    # ------------------------------- main loop ------------------------------
    def run(self) -> None:
        if not self.setup():
            self.teardown()
            return

        cap = self.cap  # local alias
        net = self.net  # local alias
        assert cap is not None and net is not None

        try:
            while True:
                # Frame management
                if self.captured_frame is None:
                    ret, frame = cap.read()
                    if not ret:
                        reframe = self._reconnect_camera()
                        if reframe is None:
                            break
                        frame = reframe
                else:
                    frame = self.captured_frame

                active_frame = frame

                if SHOW_CAMERA_WINDOW:
                    display_frame = active_frame.copy()
                    if self.last_bbox:
                        x1, y1, x2, y2 = self.last_bbox
                        # Clamp safely
                        x1 = max(0, min(x1, display_frame.shape[1] - 1))
                        x2 = max(0, min(x2, display_frame.shape[1] - 1))
                        y1 = max(0, min(y1, display_frame.shape[0] - 1))
                        y2 = max(0, min(y2, display_frame.shape[0] - 1))
                        if x2 > x1 and y2 > y1:
                            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    if self.captured_frame is not None:
                        cv2.putText(
                            display_frame,
                            "CAPTURED",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 0, 255),
                            2,
                            cv2.LINE_AA,
                        )
                    cv2.imshow("Smart Reader (Visual Output)", display_frame)
                    key = cv2.waitKey(1) & 0xFF
                else:
                    time.sleep(0.01)
                    key = 255

                # Drain command queue and keep last command
                action = self._drain_last_command()

                # Keyboard bindings
                if not action:
                    if key == ord('1'):
                        action = "capture"
                    elif key == ord('2'):
                        action = "retry"
                    elif key == ord('3'):
                        action = "speak"
                    elif key == ord('4'):
                        action = "summarize"
                    elif key == ord('5') or key == 27:
                        action = "exit"
                    elif key == 13:
                        action = "skip"   # Enter = skip/stop

                if not action:
                    continue

                # Interrupt any ongoing speech for urgent actions (except training skip handled inside)
                if action in ["speak", "summarize", "retry"]:
                    self.speaker.interrupt()

                # Execute single command (COMMAND_ACTIVE_EVENT already set by listener)
                if action == "skip":
                    self.do_skip()
                    continue
                if action == "training":
                    self.do_training()
                    continue
                if action == "help":
                    self.do_help()
                    continue
                if action == "repeat":
                    self.do_repeat()
                    continue
                if action == "brightness":
                    self.do_brightness(active_frame if self.captured_frame is None else self.captured_frame)
                    continue
                if action == "capture" and self.captured_frame is None:
                    self.do_capture(frame)
                elif action == "retry" and self.captured_frame is not None:
                    self.do_retry()
                elif action == "speak":
                    self.do_speak(active_frame)
                elif action == "summarize":
                    self.do_summarize()
                elif action == "exit":
                    try:
                        self.speaker.say("Exiting application. Goodbye.")
                        if self.sfx:
                            self.sfx.play("ok")
                    finally:
                        COMMAND_ACTIVE_EVENT.clear()
                    break

        finally:
            self.teardown()


# =============================================================================
#                                    ENTRY
# =============================================================================

def main() -> None:
    # Optional: allow JSON overrides via env SMART_READER_CFG
    cfg_json = os.environ.get("SMART_READER_CFG", "")
    if cfg_json:
        try:
            cfg = json.loads(cfg_json)
            global SHOW_CAMERA_WINDOW
            if isinstance(cfg.get("show_window"), bool):
                SHOW_CAMERA_WINDOW = cfg["show_window"]
        except Exception:
            pass
    app = SmartReaderApp()
    app.run()


if __name__ == "__main__":
    main()
