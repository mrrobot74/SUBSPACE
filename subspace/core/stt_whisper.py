"""
SUBSPACE — Local Whisper Speech-to-Text (STT) for Captain Voice Commands.

Supports selectable Whisper models (large-v3-turbo, large-v3, medium, small,
base, tiny) via faster-whisper with automatic NVIDIA CUDA / CPU selection,
portable model caching under ./models/whisper/, and background pre-downloading.

Author: mr.robot (mr.robotic@googlemail.com)
"""

from __future__ import annotations

from collections import deque
import logging
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

logger = logging.getLogger("subspace.stt")

WHISPER_MODELS: dict[str, str] = {
    "large-v3-turbo": "Whisper Large-v3-Turbo (~1.6 GB · Schnell & Hochpräzise)",
    "large-v3": "Whisper Large-v3 (~3.1 GB · Maximale Qualität)",
    "medium": "Whisper Medium (~1.5 GB · Ausgewogen)",
    "small": "Whisper Small (~465 MB · Kompakt)",
    "base": "Whisper Base (~145 MB · Leichtgewicht)",
    "tiny": "Whisper Tiny (~75 MB · Ultra-Schnell)",
}


class WhisperDownloadWorker(QThread):
    """Background worker to pre-download and initialize a Whisper model."""

    status_changed = Signal(str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, stt_engine: "WhisperSTT", model_name: str) -> None:
        super().__init__()
        self.stt_engine = stt_engine
        self.model_name = model_name

    def run(self) -> None:
        try:
            self.stt_engine._get_or_load_model(self.model_name, self.status_changed.emit)
            self.finished_ok.emit(self.model_name)
        except Exception as exc:
            logger.exception("Whisper model download/load failed")
            self.failed.emit(str(exc))


class _TranscribeWorker(QThread):
    """Background worker that loads the selected Whisper model and transcribes audio."""

    status_changed = Signal(str)
    transcription_ready = Signal(str)
    transcription_failed = Signal(str)

    def __init__(
        self,
        stt_engine: "WhisperSTT",
        audio: np.ndarray,
        model_name: str,
        language: str,
    ) -> None:
        super().__init__()
        self.stt_engine = stt_engine
        self.audio = audio
        self.model_name = model_name
        self.language = language

    def run(self) -> None:
        try:
            model = self.stt_engine._get_or_load_model(self.model_name, self.status_changed.emit)
            self.status_changed.emit(f"WHISPER ({self.model_name}): TRANSCRIBING...")
            lang_map = {"DE": "de", "EN": "en", "PL": "pl"}
            lang_code = lang_map.get(self.language.upper(), "en")
            segments, _info = model.transcribe(
                self.audio,
                language=lang_code,
                beam_size=5,
                vad_filter=True,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            self.transcription_ready.emit(text)
        except Exception as exc:
            logger.exception("Whisper transcription failed")
            self.transcription_failed.emit(str(exc))


class WhisperSTT(QObject):
    """Microphone recorder and faster-whisper speech recognizer (PTT & Hands-Free VAD)."""

    status_changed = Signal(str)
    transcription_ready = Signal(str)
    transcription_failed = Signal(str)
    barge_in_detected = Signal()
    _utterance_captured = Signal(object, str)

    def __init__(self, base_dir: Path | None = None) -> None:
        super().__init__()
        self.base_dir = base_dir or Path(__file__).resolve().parent.parent
        self.whisper_dir = self.base_dir / "models" / "whisper"
        self.whisper_dir.mkdir(parents=True, exist_ok=True)

        self._model_name = "large-v3-turbo"
        self._loaded_model_name: str | None = None
        self._model: Any = None
        self._model_lock = threading.Lock()

        self._stream: Any = None
        self._audio_chunks: list[np.ndarray] = []
        self._recording = False
        self._worker: _TranscribeWorker | None = None

        # Hands-Free VAD state
        self._hf_stream: Any = None
        self._hf_active = False
        self._hf_language = "DE"
        self._hf_barge_in = False
        self._tts_active = False
        self._hf_lock = threading.Lock()
        self._utterance_captured.connect(self._on_hf_utterance_captured)

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def is_handsfree(self) -> bool:
        return self._hf_active

    @property
    def is_transcribing(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def set_tts_active(self, active: bool) -> None:
        self._tts_active = bool(active)

    def set_barge_in(self, enabled: bool) -> None:
        self._hf_barge_in = bool(enabled)

    @property
    def selected_model(self) -> str:
        return self._model_name

    def set_model(self, model_name: str) -> None:
        if model_name in WHISPER_MODELS:
            self._model_name = model_name

    def is_model_cached(self, model_name: str) -> bool:
        """Check whether the given Whisper model is already cached under ./models/whisper/."""
        if not self.whisper_dir.exists():
            return False
        token = f"faster-whisper-{model_name}".lower()
        for entry in self.whisper_dir.iterdir():
            if entry.is_dir() and token in entry.name.lower():
                for p in entry.rglob("model.bin"):
                    try:
                        if p.is_file() and p.stat().st_size > 10_000_000:
                            return True
                    except OSError:
                        pass
        return False

    @staticmethod
    def _detect_device() -> tuple[str, str]:
        try:
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                return "cuda", "float16"
        except Exception:
            pass
        return "cpu", "int8"

    def device_summary(self) -> str:
        dev, ctype = self._detect_device()
        return f"{dev.upper()} ({ctype})"

    def _get_or_load_model(self, model_name: str, status_cb) -> Any:
        with self._model_lock:
            if self._model is not None and self._loaded_model_name == model_name:
                return self._model

            from faster_whisper import WhisperModel

            device, compute_type = self._detect_device()
            status_cb(
                f"WHISPER: LOADING / DOWNLOADING '{model_name}' ({device.upper()})..."
            )
            logger.info("Loading faster-whisper model '%s' on %s (%s)", model_name, device, compute_type)
            self._model = WhisperModel(
                model_name,
                device=device,
                compute_type=compute_type,
                download_root=str(self.whisper_dir),
            )
            self._loaded_model_name = model_name
            return self._model

    def start_recording(self) -> bool:
        """Start non-blocking 16kHz mono microphone capture."""
        if self._recording or self.is_transcribing:
            return False
        try:
            import sounddevice as sd

            self._audio_chunks = []

            def _callback(indata, frames, time_info, status) -> None:  # noqa: ANN001
                if self._recording:
                    self._audio_chunks.append(indata[:, 0].copy())

            self._stream = sd.InputStream(
                samplerate=16000,
                channels=1,
                dtype="float32",
                callback=_callback,
            )
            self._recording = True
            self._stream.start()
            self.status_changed.emit(f"MIC RECORDING ({self._model_name})... CLICK TO SEND")
            return True
        except Exception as exc:
            self._recording = False
            self._stream = None
            self.transcription_failed.emit(f"Microphone error: {exc}")
            return False

    def stop_and_transcribe(self, language: str = "DE") -> None:
        """Stop microphone capture and transcribe captured audio in a background QThread."""
        if not self._recording:
            return
        self._recording = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        if not self._audio_chunks:
            self.transcription_failed.emit("No audio recorded.")
            return

        audio = np.concatenate(self._audio_chunks).astype(np.float32)
        self._audio_chunks = []

        if audio.size < 3200:  # < 0.2s
            self.transcription_failed.emit("Recording too short.")
            return

        if self.is_transcribing:
            self.transcription_failed.emit("Whisper is already transcribing.")
            return

        self._worker = _TranscribeWorker(self, audio, self._model_name, language)
        self._worker.status_changed.connect(self.status_changed.emit)
        self._worker.transcription_ready.connect(self.transcription_ready.emit)
        self._worker.transcription_failed.connect(self.transcription_failed.emit)
        self._worker.start()

    def start_handsfree(self, language: str = "DE", barge_in: bool = False) -> bool:
        """Start continuous Voice-Activity-Detection capture with optional Barge-In."""
        if self._hf_active:
            self._hf_language = language
            self._hf_barge_in = barge_in
            return True
        if self._recording:
            return False
        try:
            import sounddevice as sd

            self._hf_language = language
            self._hf_barge_in = barge_in
            pre_roll: deque[np.ndarray] = deque(maxlen=8)
            speech_buf: list[np.ndarray] = []
            in_speech = False
            voiced_streak = 0
            last_voice_ts = 0.0
            speech_start_ts = 0.0

            def _hf_callback(indata, frames, time_info, status) -> None:  # noqa: ANN001
                nonlocal in_speech, voiced_streak, last_voice_ts, speech_start_ts
                if not self._hf_active or self.is_transcribing:
                    speech_buf.clear()
                    in_speech = False
                    voiced_streak = 0
                    return

                chunk = indata[:, 0].copy()
                pre_roll.append(chunk)
                rms = float(np.sqrt(np.mean(chunk * chunk)))
                now = time.monotonic()

                if self._tts_active and not in_speech:
                    if not self._hf_barge_in:
                        voiced_streak = 0
                        return
                    # Require stronger energy + sustained frames to barge-in over bridge speakers
                    if rms >= 0.055:
                        voiced_streak += 1
                        if voiced_streak >= 4:
                            in_speech = True
                            speech_start_ts = now
                            last_voice_ts = now
                            speech_buf.clear()
                            speech_buf.extend(pre_roll)
                            self.barge_in_detected.emit()
                    else:
                        voiced_streak = 0
                    return

                thresh = 0.018
                if not in_speech:
                    if rms >= thresh:
                        voiced_streak += 1
                        if voiced_streak >= 2:
                            in_speech = True
                            speech_start_ts = now
                            last_voice_ts = now
                            speech_buf.clear()
                            speech_buf.extend(pre_roll)
                            self.status_changed.emit(f"HANDS-FREE ({self._model_name}): LISTENING SPEECH...")
                    else:
                        voiced_streak = 0
                else:
                    speech_buf.append(chunk)
                    if rms >= thresh:
                        last_voice_ts = now
                    if (now - last_voice_ts) >= 1.1 or (now - speech_start_ts) >= 12.0:
                        in_speech = False
                        voiced_streak = 0
                        if speech_buf:
                            audio = np.concatenate(speech_buf).astype(np.float32)
                            speech_buf.clear()
                            if audio.size >= 4800:  # >= 0.3s
                                self._utterance_captured.emit(audio, self._hf_language)
                            else:
                                self.status_changed.emit("HANDS-FREE: LISTENING...")

            self._hf_stream = sd.InputStream(
                samplerate=16000,
                channels=1,
                dtype="float32",
                blocksize=800,  # 50ms frames
                callback=_hf_callback,
            )
            self._hf_active = True
            self._hf_stream.start()
            self.status_changed.emit(f"HANDS-FREE ACTIVE ({self._model_name}) // SAY COMMAND")
            return True
        except Exception as exc:
            self._hf_active = False
            self._hf_stream = None
            self.transcription_failed.emit(f"Hands-free mic error: {exc}")
            return False

    def stop_handsfree(self) -> None:
        """Stop continuous VAD microphone capture cleanly."""
        self._hf_active = False
        if self._hf_stream is not None:
            try:
                self._hf_stream.stop()
                self._hf_stream.close()
            except Exception:
                pass
            self._hf_stream = None

    def _on_hf_utterance_captured(self, audio_obj: object, language: str) -> None:
        if not self._hf_active or self.is_transcribing:
            return
        audio = np.asarray(audio_obj, dtype=np.float32)
        self._worker = _TranscribeWorker(self, audio, self._model_name, language)
        self._worker.status_changed.connect(self.status_changed.emit)
        self._worker.transcription_ready.connect(self.transcription_ready.emit)
        self._worker.transcription_failed.connect(self.transcription_failed.emit)
        self._worker.start()

    def shutdown(self) -> None:
        self.stop_handsfree()
        self._recording = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(1500)
