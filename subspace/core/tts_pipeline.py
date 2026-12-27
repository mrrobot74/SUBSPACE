"""
SUBSPACE — Producer-Consumer TTS Synthesis & Playback Pipeline.

Supports:
  1. piper-tts (neural ONNX voices in ./voices/, e.g. de_DE-kerstin-low,
     de_DE-thorsten-medium, de_DE-karlsson-low)
  2. kokoro-onnx (if installed + model in ./voices/)
  3. pyttsx3 / Windows SAPI5 fallback (renders to WAV -> NumPy -> SoundEngine DSP)

Provides per-role voice assignment (AI, ENGINEERING, NAV) selectable from the UI.

Author: mr.robot (mr.robotic@googlemail.com)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import io
import logging
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import wave

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from audio.sound_engine import SoundEngine, VOICE_DSP_PROFILES
from core.kokoro_engine import KokoroNativeEngine

logger = logging.getLogger("subspace.tts")

CREW_ROLES = ("AI", "ENGINEERING", "NAV", "COMMS")


@dataclass
class DialogItem:
    speaker: str
    text: str
    language: str = "DE"


@dataclass
class SynthesizedLine:
    speaker: str
    text: str
    samples: np.ndarray
    sample_rate: int


@dataclass(frozen=True)
class VoiceOption:
    voice_id: str
    label: str
    backend: str


class _SynthesizerBackend:
    """Encapsulates Piper-TTS, Kokoro-ONNX, and SAPI5/pyttsx3 synthesis."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.voices_dir = base_dir / "voices"
        self.backend_name = "SAPI5 (pyttsx3)"
        self._kokoro = None
        self._kokoro_native: KokoroNativeEngine | None = None
        self._piper_voices: dict[str, object] = {}
        self._onecore_voices: list[str] = []
        self._sapi_voices: list[tuple[str, str]] = []
        self._edge_available = False
        self._available_options: list[VoiceOption] = []
        self._role_assignments: dict[str, str] = {}
        self._crew_stress = 10
        self._active_ps_proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()

        self._detect_backends()
        self._assign_default_voices()

    def reload_backends(self) -> None:
        """Re-scan ./voices/ (e.g. after downloading Kokoro-82M DE/EN packs) while preserving valid assignments."""
        with self._lock:
            prev_assignments = dict(self._role_assignments)
            self._available_options.clear()
            self._piper_voices.clear()
            self._onecore_voices.clear()
            self._sapi_voices.clear()
            self._kokoro = None
            self._kokoro_native = None
        self._detect_backends()
        self._assign_default_voices()
        valid_ids = {o.voice_id for o in self._available_options}
        with self._lock:
            for role, vid in prev_assignments.items():
                if vid in valid_ids and not (
                    self._kokoro_native is not None
                    and self._kokoro_native.available
                    and not vid.startswith("kokoro:")
                ):
                    self._role_assignments[role] = vid

    def _detect_backends(self) -> None:
        # 0. Discover Native Kokoro-82M HQ ONNX voices (DE Victoria/Martin + EN v1.0 Multi-Voice, 0 VRAM)
        if self.voices_dir.exists():
            try:
                eng = KokoroNativeEngine(self.voices_dir)
                if eng.available:
                    self._kokoro_native = eng
                    for desc in eng.list_descriptors():
                        self._available_options.append(
                            VoiceOption(
                                voice_id=desc.voice_id,
                                label=desc.label,
                                backend="KOKORO-ONNX",
                            )
                        )
                    de_cnt = sum(1 for d in eng.list_descriptors() if d.lang == "DE")
                    en_cnt = sum(1 for d in eng.list_descriptors() if d.lang == "EN")
                    self.backend_name = f"KOKORO-82M ONNX ({de_cnt} DE / {en_cnt} EN)"
                    logger.info("Loaded Native Kokoro-82M ONNX (%d DE, %d EN voices).", de_cnt, en_cnt)
            except Exception as exc:
                logger.warning("Kokoro-82M Native init failed: %s", exc)

        # 1. Discover Piper-TTS ONNX voices in ./voices/
        if self.voices_dir.exists():
            piper_models = sorted(
                p for p in self.voices_dir.glob("*.onnx") if not p.name.startswith("kokoro")
            )
            if piper_models:
                try:
                    from piper.voice import PiperVoice  # type: ignore

                    for model_path in piper_models:
                        try:
                            base_vid = f"piper:{model_path.stem}"
                            voice_obj = PiperVoice.load(str(model_path))
                            self._piper_voices[base_vid] = voice_obj
                            pretty = model_path.stem.replace("_", " ").replace("-", " · ")
                            tier = (
                                "HQ"
                                if "-high" in model_path.stem
                                else ("MED" if "-medium" in model_path.stem else "STD")
                            )
                            num_spk = int(getattr(getattr(voice_obj, "config", None), "num_speakers", 1) or 1)
                            if num_spk > 1 and "mls" in model_path.stem:
                                # Expose 6 distinct human German speakers from MLS multi-speaker model
                                for spk_idx, spk_label in (
                                    (0, "Sprecher Alpha (Ruhig)"),
                                    (3, "Sprecher Beta (Klar)"),
                                    (7, "Sprecher Gamma (Warm)"),
                                    (12, "Sprecher Delta (Markant)"),
                                    (18, "Sprecher Epsilon (Tief)"),
                                    (25, "Sprecher Zeta (Prägnant)"),
                                ):
                                    if spk_idx < num_spk:
                                        self._available_options.append(
                                            VoiceOption(
                                                voice_id=f"{base_vid}#spk={spk_idx}",
                                                label=f"[{tier} PIPER] {pretty} · {spk_label}",
                                                backend="PIPER-TTS",
                                            )
                                        )
                            elif num_spk > 1 and "emotional" in model_path.stem:
                                spk_map = getattr(getattr(voice_obj, "config", None), "speaker_id_map", {}) or {}
                                for emo_name in ("neutral", "amused", "angry", "whisper"):
                                    if emo_name in spk_map:
                                        self._available_options.append(
                                            VoiceOption(
                                                voice_id=f"{base_vid}#spk={spk_map[emo_name]}",
                                                label=f"[{tier} PIPER] {pretty} · {emo_name.capitalize()}",
                                                backend="PIPER-TTS",
                                            )
                                        )
                            else:
                                self._available_options.append(
                                    VoiceOption(
                                        voice_id=base_vid,
                                        label=f"[{tier} PIPER] {pretty}",
                                        backend="PIPER-TTS",
                                    )
                                )
                                if model_path.stem in ("en_GB-cori-high", "en_US-ryan-high"):
                                    self._available_options.append(
                                        VoiceOption(
                                            voice_id=f"{base_vid}#lang=de",
                                            label=f"[{tier} DE-MODE] {pretty} (Deutsch)",
                                            backend="PIPER-TTS",
                                        )
                                    )
                        except Exception as model_exc:
                            logger.warning("Skipping Piper model %s: %s", model_path.name, model_exc)
                    if self._piper_voices:
                        if self._kokoro_native is None:
                            self.backend_name = f"PIPER-TTS ({len(self._piper_voices)} ONNX)"
                        else:
                            self.backend_name = f"{self.backend_name} + PIPER ({len(self._piper_voices)})"
                        logger.info("Loaded %d Piper-TTS ONNX voices.", len(self._piper_voices))
                except Exception as exc:
                    logger.warning("Piper-TTS init failed: %s", exc)

            # 2. Legacy kokoro-onnx package fallback (only if native engine didn't load voices)
            kokoro_onnx = list(self.voices_dir.glob("kokoro*.onnx"))
            kokoro_bin = list(self.voices_dir.glob("voices*.bin"))
            if self._kokoro_native is None and kokoro_onnx and kokoro_bin:
                try:
                    from kokoro_onnx import Kokoro  # type: ignore

                    self._kokoro = Kokoro(str(kokoro_onnx[0]), str(kokoro_bin[0]))
                    for kv, klabel in (
                        ("kokoro:af_sky", "[KOKORO] Sky (Female)"),
                        ("kokoro:am_adam", "[KOKORO] Adam (Male)"),
                        ("kokoro:af_bella", "[KOKORO] Bella (Female)"),
                    ):
                        self._available_options.append(
                            VoiceOption(voice_id=kv, label=klabel, backend="KOKORO-ONNX")
                        )
                    if not self._piper_voices:
                        self.backend_name = "KOKORO-ONNX"
                    logger.info("Kokoro-ONNX backend available.")
                except Exception as exc:
                    logger.warning("Kokoro-ONNX init failed: %s", exc)

        # 3. Discover Windows OneCore offline voices (Katja, Stefan, Hedda, etc.)
        if sys.platform == "win32":
            try:
                ps_cmd = (
                    "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
                    "[Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime] | Out-Null; "
                    "[Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | ForEach-Object { $_.DisplayName + '|' + $_.Language }"
                )
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                proc = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps_cmd],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    creationflags=flags,
                )
                if proc.returncode == 0:
                    for line in proc.stdout.splitlines():
                        if "|" in line:
                            dname, lang = [p.strip() for p in line.split("|", 1)]
                            if dname:
                                self._onecore_voices.append(dname)
                                self._available_options.append(
                                    VoiceOption(
                                        voice_id=f"onecore:{dname}",
                                        label=f"[WINDOWS ONECORE] {dname} ({lang})",
                                        backend="ONECORE",
                                    )
                                )
                    if self._onecore_voices and not self._piper_voices and self._kokoro is None and self._kokoro_native is None:
                        self.backend_name = f"WINDOWS ONECORE ({len(self._onecore_voices)})"
            except Exception as exc:
                logger.warning("OneCore enumeration failed: %s", exc)

        # 4. Discover Windows SAPI5 voices
        try:
            import pyttsx3

            engine = pyttsx3.init()
            for v in engine.getProperty("voices") or []:
                vid_raw = str(getattr(v, "id", ""))
                vname = str(getattr(v, "name", vid_raw))
                vid = f"sapi5:{vid_raw}"
                self._sapi_voices.append((vid_raw, vname))
                self._available_options.append(
                    VoiceOption(
                        voice_id=vid,
                        label=f"[WINDOWS SAPI5] {vname}",
                        backend="SAPI5",
                    )
                )
            engine.stop()
        except Exception as exc:
            logger.warning("SAPI5 enumeration failed: %s", exc)

        # 5. Optional Edge-TTS online neural voices (DE + EN HQ)
        try:
            import edge_tts  # type: ignore  # noqa: F401

            self._edge_available = True
            for eid, elabel in (
                ("edge:de-DE-SeraphinaMultilingualNeural", "[ONLINE EDGE-TTS] Seraphina HQ (DE · Weiblich)"),
                ("edge:de-DE-FlorianMultilingualNeural", "[ONLINE EDGE-TTS] Florian HQ (DE · Männlich)"),
                ("edge:de-DE-KatjaNeural", "[ONLINE EDGE-TTS] Katja Neural (DE · Weiblich)"),
                ("edge:de-DE-AmalaNeural", "[ONLINE EDGE-TTS] Amala Neural (DE · Weiblich)"),
                ("edge:de-DE-ConradNeural", "[ONLINE EDGE-TTS] Conrad Neural (DE · Männlich)"),
                ("edge:de-DE-KillianNeural", "[ONLINE EDGE-TTS] Killian Neural (DE · Männlich)"),
                ("edge:en-US-JennyNeural", "[ONLINE EDGE-TTS] Jenny Neural (EN-US · Female)"),
                ("edge:en-GB-SoniaNeural", "[ONLINE EDGE-TTS] Sonia Neural (EN-GB · Female)"),
                ("edge:en-US-AndrewMultilingualNeural", "[ONLINE EDGE-TTS] Andrew HQ (EN-US · Male)"),
                ("edge:en-US-GuyNeural", "[ONLINE EDGE-TTS] Guy Neural (EN-US · Male)"),
                ("edge:pl-PL-ZofiaNeural", "[ONLINE EDGE-TTS] Zofia Neural (PL · Kobieta)"),
                ("edge:pl-PL-MarekNeural", "[ONLINE EDGE-TTS] Marek Neural (PL · Mężczyzna)"),
            ):
                self._available_options.append(
                    VoiceOption(voice_id=eid, label=elabel, backend="EDGE-TTS")
                )
        except Exception:
            self._edge_available = False

    def _assign_default_voices(self) -> None:
        if self._kokoro_native is not None and self._kokoro_native.available:
            de_v = [d for d in self._kokoro_native.list_descriptors() if d.lang == "DE"]
            en_v = [d for d in self._kokoro_native.list_descriptors() if d.lang == "EN"]
            pool = de_v or en_v
            fem = next((d.voice_id for d in pool if d.gender == "FEMALE"), pool[0].voice_id)
            mal = next((d.voice_id for d in pool if d.gender == "MALE"), pool[-1].voice_id)
            self._role_assignments = {
                "AI": fem,
                "ENGINEERING": mal,
                "NAV": fem,
                "COMMS": mal,
            }
            return

        piper_ids = list(self._piper_voices.keys())
        if piper_ids:
            def _pick(preferred_substr: str, fallback_idx: int) -> str:
                for pid in piper_ids:
                    if preferred_substr in pid.lower():
                        return pid
                return piper_ids[fallback_idx % len(piper_ids)]

            self._role_assignments = {
                "AI": "piper:en_GB-cori-high#lang=de"
                if "piper:en_GB-cori-high" in self._piper_voices
                else _pick("kerstin", 0),
                "ENGINEERING": _pick("thorsten-high", 1),
                "NAV": "piper:en_US-ryan-high#lang=de"
                if "piper:en_US-ryan-high" in self._piper_voices
                else (
                    "piper:de_DE-mls-medium#spk=3"
                    if "piper:de_DE-mls-medium" in self._piper_voices
                    else _pick("karlsson", 2)
                ),
                "COMMS": (
                    "piper:de_DE-mls-medium#spk=12"
                    if "piper:de_DE-mls-medium" in self._piper_voices
                    else _pick("eva", 3)
                ),
            }
            return

        if self._kokoro is not None:
            self._role_assignments = {
                "AI": "kokoro:af_sky",
                "ENGINEERING": "kokoro:am_adam",
                "NAV": "kokoro:af_bella",
                "COMMS": "kokoro:bf_emma",
            }
            return

        # Prefer Windows OneCore (Katja, Stefan, Hedda) when available offline
        if self._onecore_voices:
            def _pick_oc(substr: str, idx: int) -> str:
                for name in self._onecore_voices:
                    if substr in name.lower():
                        return f"onecore:{name}"
                return f"onecore:{self._onecore_voices[idx % len(self._onecore_voices)]}"

            self._role_assignments = {
                "AI": _pick_oc("katja", 0),
                "ENGINEERING": _pick_oc("stefan", 1),
                "NAV": _pick_oc("hedda", 2),
                "COMMS": _pick_oc("stefan", 1) if len(self._onecore_voices) < 4 else f"onecore:{self._onecore_voices[3]}",
            }
            return

        # Fallback to SAPI5
        if self._sapi_voices:
            german = [f"sapi5:{vid}" for vid, name in self._sapi_voices if "german" in name.lower() or "de-" in vid.lower()]
            pool = german or [f"sapi5:{vid}" for vid, _ in self._sapi_voices]
            self._role_assignments = {
                "AI": pool[0 % len(pool)],
                "ENGINEERING": pool[1 % len(pool)],
                "NAV": pool[2 % len(pool)],
                "COMMS": pool[3 % len(pool)],
            }

    def list_available_voices(self) -> list[VoiceOption]:
        return list(self._available_options)

    def get_role_voices(self) -> dict[str, str]:
        with self._lock:
            return dict(self._role_assignments)

    def set_role_voice(self, role: str, voice_id: str) -> None:
        role_key = role.upper().strip()
        if role_key in CREW_ROLES and voice_id:
            with self._lock:
                self._role_assignments[role_key] = voice_id

    def _voice_lang_and_gender(self, voice_id: str) -> tuple[str, str]:
        """Return (lang: 'DE'|'EN'|'PL'|'ANY', gender: 'FEMALE'|'MALE'|'NEUTRAL') for a voice_id."""
        if self._kokoro_native is not None:
            desc = self._kokoro_native.get_descriptor(voice_id)
            if desc is not None:
                return desc.lang, desc.gender
        opt = next((o for o in self._available_options if o.voice_id == voice_id), None)
        blob = f"{voice_id} {opt.label if opt else ''}".lower()
        is_pl = any(
            k in blob
            for k in (
                "pl_pl", "pl-pl", "gosia", "darkman", "mc_speech", "zofia", "marek",
                "paulina", "adam (pl", "polski", "(pl",
            )
        )
        is_de = any(
            k in blob
            for k in (
                "de_victoria", "de_martin", "de-de", "de_de", "de-at", "de-ch",
                "katja", "hedda", "stefan", "conrad", "killian", "thorsten",
                "kerstin", "karlsson", "seraphina", "florian", "amala", "deutsch", "(de", "#lang=de",
            )
        )
        is_en = any(
            k in blob
            for k in (
                "en-us", "en-gb", "en_us", "en_gb", "af_", "am_", "bf_", "bm_",
                "sonia", "guy", "jenny", "andrew", "ryan", "cori", "zira", "david", "hazel", "kokoro en",
            )
        )
        lang = "PL" if is_pl else ("DE" if (is_de and not is_en) else ("EN" if is_en else "ANY"))
        fem = any(
            k in blob
            for k in (
                "victoria", "katja", "hedda", "amala", "kerstin", "eva", "ramona",
                "cori", "sonia", "aria", "jenny", "zira", "hazel", "susan",
                "seraphina", "gosia", "zofia", "paulina", "af_", "bf_",
                "weiblich", "female", "kobieta",
            )
        )
        mal = any(
            k in blob
            for k in (
                "martin", "stefan", "conrad", "killian", "thorsten", "karlsson",
                "markus", "david", "george", "mark", "guy", "ryan", "florian",
                "andrew", "michael", "adam", "darkman", "mc_speech", "marek",
                "am_", "bm_", "männlich", "male", "mężczyzna",
            )
        )
        gender = "FEMALE" if fem else ("MALE" if mal else "NEUTRAL")
        return lang, gender

    def _resolve_voice_for_language(self, voice_id: str, target_lang: str, speaker: str) -> str:
        """Automatically switch voice to matching DE/EN/PL HQ neural model & gender."""
        up = str(target_lang or "DE").upper()
        tlang = "PL" if up.startswith("PL") else ("EN" if up.startswith("EN") else "DE")
        vlang, vgender = self._voice_lang_and_gender(voice_id)

        # Check if a local HQ neural voice (Kokoro / Piper) is available for target_lang
        has_local_hq = any(
            o.backend in ("KOKORO-ONNX", "PIPER-TTS") and self._voice_lang_and_gender(o.voice_id)[0] == tlang
            for o in self._available_options
        )
        is_legacy_win = voice_id.startswith(("onecore:", "sapi5:"))

        # Keep explicit selection if language matches AND it isn't a legacy Windows voice when HQ Kokoro/Piper exists
        if voice_id and vlang == tlang and not (is_legacy_win and has_local_hq):
            return voice_id

        role_idx = {"AI": 0, "ENGINEERING": 1, "NAV": 2, "COMMS": 3}.get(speaker.upper(), 0)
        desired_gender = vgender if vgender in ("FEMALE", "MALE") else ("FEMALE" if speaker.upper() == "AI" else "MALE")

        backend_rank = {"KOKORO-ONNX": 0, "PIPER-TTS": 1, "EDGE-TTS": 2, "ONECORE": 3, "SAPI5": 4}
        candidates: list[tuple[int, int, str]] = []
        for opt in self._available_options:
            olang, ogender = self._voice_lang_and_gender(opt.voice_id)
            if olang != tlang:
                continue
            g_pen = 0 if ogender == desired_gender else 1
            b_pen = backend_rank.get(opt.backend, 5)
            candidates.append((b_pen, g_pen, opt.voice_id))

        if not candidates:
            return voice_id

        candidates.sort(key=lambda x: (x[0], x[1], x[2]))
        best_tier = (candidates[0][0], candidates[0][1])
        tier_ids = [vid for b, g, vid in candidates if (b, g) == best_tier]
        return tier_ids[role_idx % len(tier_ids)]

    def synthesize(self, item: DialogItem) -> SynthesizedLine:
        text = item.text.strip()
        if not text:
            return SynthesizedLine(item.speaker, text, np.zeros(100, dtype=np.float32), 22050)

        with self._lock:
            assigned_id = self._role_assignments.get(item.speaker.upper(), "")

        assigned_id = self._resolve_voice_for_language(assigned_id, item.language, item.speaker)

        # 0. Native Kokoro-82M HQ ONNX voice (German Victoria/Martin & English v1.0 Multi-Voice)
        if assigned_id.startswith("kokoro:") and self._kokoro_native is not None and self._kokoro_native.has_voice(assigned_id):
            try:
                role_speed = {"AI": 1.03, "ENGINEERING": 0.98, "NAV": 1.01, "COMMS": 0.96}.get(
                    item.speaker.upper(), 1.0
                )
                if self._crew_stress >= 65 and item.speaker.upper() in ("ENGINEERING", "NAV"):
                    role_speed += 0.06
                samples, sr = self._kokoro_native.synthesize(text, voice_id=assigned_id, speed=role_speed)
                return SynthesizedLine(item.speaker, text, np.asarray(samples, dtype=np.float32), int(sr))
            except Exception as exc:
                logger.warning("Native Kokoro-82M synthesis failed (%s), falling back: %s", assigned_id, exc)

        # 1. Explicit Piper ONNX voice
        if assigned_id.startswith("piper:"):
            base_id = assigned_id.split("#", 1)[0]
            if base_id in self._piper_voices:
                try:
                    from piper.config import SynthesisConfig  # type: ignore

                    voice_obj = self._piper_voices[base_id]
                    num_spk = getattr(getattr(voice_obj, "config", None), "num_speakers", 1)
                    spk_id: int | None = None
                    if "#spk=" in assigned_id:
                        spk_id = int(assigned_id.split("#spk=", 1)[1])
                    elif num_spk and num_spk > 1:
                        spk_id = 0

                    role_pacing = {"AI": 0.95, "ENGINEERING": 1.02, "NAV": 0.98, "COMMS": 1.04}.get(
                        item.speaker.upper(), 1.0
                    )
                    if self._crew_stress >= 65 and item.speaker.upper() in ("ENGINEERING", "NAV"):
                        role_pacing *= 0.90
                    syn_cfg = SynthesisConfig(
                        speaker_id=spk_id,
                        length_scale=role_pacing,
                    )
                    # Allow EN HQ models (cori-high, ryan-high) to phonemize German cleanly
                    use_de_phonemes = "#lang=de" in assigned_id or (
                        item.language.upper() == "DE" and base_id.startswith("piper:en_")
                    )
                    chunks = []
                    sr = 22050
                    with self._lock:
                        orig_espeak = getattr(voice_obj.config, "espeak_voice", None)  # type: ignore[attr-defined]
                        if orig_espeak is not None:
                            voice_obj.config.espeak_voice = (  # type: ignore[attr-defined]
                                "de" if use_de_phonemes else ("en" if base_id.startswith("piper:en_") else orig_espeak)
                            )
                        try:
                            for chunk in voice_obj.synthesize(text, syn_config=syn_cfg):  # type: ignore[attr-defined]
                                chunks.append(np.asarray(chunk.audio_float_array, dtype=np.float32))
                                sr = int(chunk.sample_rate)
                        finally:
                            if orig_espeak is not None:
                                voice_obj.config.espeak_voice = orig_espeak  # type: ignore[attr-defined]
                    merged = np.concatenate(chunks) if chunks else np.zeros(100, dtype=np.float32)
                    return SynthesizedLine(item.speaker, text, merged, sr)
                except Exception as exc:
                    logger.warning("Piper synthesis failed (%s), falling back to SAPI5: %s", assigned_id, exc)

        # 2. Explicit Kokoro-ONNX voice
        if assigned_id.startswith("kokoro:") and self._kokoro is not None:
            try:
                k_voice = assigned_id.split(":", 1)[1]
                lang_code = "de" if item.language == "DE" else "en-us"
                samples, sr = self._kokoro.create(text, voice=k_voice, speed=1.0, lang=lang_code)
                return SynthesizedLine(item.speaker, text, np.asarray(samples, dtype=np.float32), int(sr))
            except Exception as exc:
                logger.warning("Kokoro synthesis failed, falling back to SAPI5: %s", exc)

        # 3. Optional Edge-TTS online neural voice
        if assigned_id.startswith("edge:") and self._edge_available:
            voice_name = assigned_id.split(":", 1)[1]
            res = self._synthesize_edge_tts(item, voice_name)
            if res is not None:
                return res

        # 4. Windows OneCore offline voice (Katja, Stefan, Hedda)
        if assigned_id.startswith("onecore:") and self._onecore_voices:
            voice_name = assigned_id.split(":", 1)[1]
            res = self._synthesize_onecore(item, voice_name)
            if res is not None:
                return res

        # 5. SAPI5 fallback (or explicit sapi5:<id>)
        explicit_sapi = assigned_id.split(":", 1)[1] if assigned_id.startswith("sapi5:") else None
        return self._synthesize_sapi5(item, explicit_sapi_id=explicit_sapi)

    def _synthesize_edge_tts(self, item: DialogItem, voice_name: str) -> SynthesizedLine | None:
        """Synthesize via edge-tts into memory MP3 and decode via PyAV to float32."""
        try:
            import av
            import edge_tts  # type: ignore

            async def _fetch() -> bytes:
                comm = edge_tts.Communicate(item.text, voice_name)
                buf = bytearray()
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        buf.extend(chunk["data"])
                return bytes(buf)

            mp3_bytes = asyncio.run(_fetch())
            if not mp3_bytes:
                return None

            container = av.open(io.BytesIO(mp3_bytes), format="mp3")
            pcm_parts = []
            sr = 24000
            for frame in container.decode(audio=0):
                sr = int(frame.sample_rate)
                arr = frame.to_ndarray()
                if arr.ndim > 1:
                    arr = arr.mean(axis=0)
                if arr.dtype == np.int16:
                    arr = arr.astype(np.float32) / 32768.0
                elif arr.dtype == np.int32:
                    arr = arr.astype(np.float32) / 2147483648.0
                else:
                    arr = arr.astype(np.float32)
                pcm_parts.append(arr)
            if not pcm_parts:
                return None
            return SynthesizedLine(item.speaker, item.text, np.concatenate(pcm_parts), sr)
        except Exception as exc:
            logger.warning("Edge-TTS failed (%s), falling back to local voice: %s", voice_name, exc)
            return None

    def _synthesize_onecore(self, item: DialogItem, voice_display_name: str) -> SynthesizedLine | None:
        """Synthesize offline via Windows.Media.SpeechSynthesis (OneCore Katja/Stefan/Hedda)."""
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = Path(tf.name)

            safe_text = item.text.replace("'", "''")
            safe_voice = voice_display_name.replace("'", "''")
            safe_out = str(tmp_path).replace("'", "''")

            ps_script = (
                "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
                "$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]; "
                "Function Await($WinRtTask, $ResultType) { $netTask = $asTaskGeneric.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask)); $netTask.Wait(-1) | Out-Null; $netTask.Result }; "
                "[Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime] | Out-Null; "
                "$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer; "
                f"$v = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object {{ $_.DisplayName -eq '{safe_voice}' }} | Select-Object -First 1; "
                "if ($v) { $synth.Voice = $v }; "
                f"$stream = Await ($synth.SynthesizeTextToStreamAsync('{safe_text}')) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream]); "
                "$reader = New-Object Windows.Storage.Streams.DataReader($stream.GetInputStreamAt(0)); "
                "$size = [uint32]$stream.Size; "
                "$bytes = New-Object byte[] $size; "
                "Await ($reader.LoadAsync($size)) ([uint32]) | Out-Null; "
                "$reader.ReadBytes($bytes); "
                f"[System.IO.File]::WriteAllBytes('{safe_out}', $bytes)"
            )
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps_script],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
            )
            self._active_ps_proc = proc
            rc = None
            try:
                rc = proc.wait(timeout=12.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            finally:
                if self._active_ps_proc is proc:
                    self._active_ps_proc = None
            if rc == 0 and tmp_path.exists() and tmp_path.stat().st_size > 44:
                with wave.open(str(tmp_path), "rb") as wf:
                    sr = wf.getframerate()
                    ch = wf.getnchannels()
                    sw = wf.getsampwidth()
                    raw = wf.readframes(wf.getnframes())
                if sw == 2:
                    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                elif sw == 1:
                    arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
                else:
                    arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1)
                return SynthesizedLine(item.speaker, item.text, arr, sr)
        except Exception as exc:
            logger.warning("OneCore synthesis failed (%s): %s", voice_display_name, exc)
        finally:
            if tmp_path and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass
        return None

    def abort_active_subprocess(self) -> None:
        """Immediately terminate any in-flight OneCore PowerShell synthesis process."""
        proc = getattr(self, "_active_ps_proc", None)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def _synthesize_sapi5(
        self,
        item: DialogItem,
        explicit_sapi_id: str | None = None,
    ) -> SynthesizedLine:
        """Render speech via pyttsx3/SAPI5 to a temporary WAV file and load as float32."""
        tmp_path = None
        try:
            import pyttsx3

            engine = pyttsx3.init()
            if explicit_sapi_id:
                engine.setProperty("voice", explicit_sapi_id)
            else:
                voices = engine.getProperty("voices") or []
                target_token = "german" if item.language == "DE" else "english"
                lang_voices = [
                    v
                    for v in voices
                    if target_token in (getattr(v, "name", "") or "").lower()
                    or (item.language == "DE" and "de" in str(getattr(v, "id", "")).lower())
                ]
                pool = lang_voices or voices
                if pool:
                    role_idx = {"AI": 0, "ENGINEERING": 1, "NAV": 2, "COMMS": 3}.get(item.speaker, 0) % len(pool)
                    engine.setProperty("voice", pool[role_idx].id)

            rate_map = {"AI": 182, "ENGINEERING": 172, "NAV": 188, "COMMS": 175}
            engine.setProperty("rate", rate_map.get(item.speaker, 180))

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = Path(tf.name)

            engine.save_to_file(item.text, str(tmp_path))
            engine.runAndWait()
            engine.stop()

            if tmp_path.exists() and tmp_path.stat().st_size > 44:
                with wave.open(str(tmp_path), "rb") as wf:
                    sr = wf.getframerate()
                    ch = wf.getnchannels()
                    sw = wf.getsampwidth()
                    raw = wf.readframes(wf.getnframes())

                if sw == 2:
                    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                elif sw == 1:
                    arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
                else:
                    arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0

                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1)
                return SynthesizedLine(item.speaker, item.text, arr, sr)
        except Exception as exc:
            logger.warning("SAPI5 synthesis failed (using silence placeholder): %s", exc)
        finally:
            if tmp_path and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass

        return SynthesizedLine(item.speaker, item.text, np.zeros(int(0.4 * 22050), dtype=np.float32), 22050)


def _resolve_comms_dsp_profile(text: str, configured_profile: str) -> str:
    """Automatically select an atmospheric guest-voice DSP effect for COMMS transmissions."""
    if configured_profile not in ("RADIO", "AUTO"):
        return configured_profile
    low = text.lower()
    if any(
        k in low
        for k in (
            "monolith",
            "kristall",
            "crystal",
            "echo",
            "wesen",
            "entity",
            "spalt",
            "riss",
            "chronos",
            "alien",
            "resonanz",
            "harmonik",
        )
    ):
        return "ALIEN_ECHO"
    if any(
        k in low
        for k in (
            "drohne",
            "drone",
            "station",
            "omega",
            "wächter",
            "sentinel",
            "automatik",
            "automated",
            "sonde",
            "probe",
            "relais",
            "relay",
            "protokoll",
        )
    ):
        return "ROBOT"
    if any(
        k in low
        for k in (
            "kapsel",
            "pod",
            "anzug",
            "suit",
            "helm",
            "außenteam",
            "away team",
            "eva",
            "sauerstoff",
            "oxygen",
            "überleb",
            "survivor",
            "wrack",
            "wreck",
        )
    ):
        return "DEEP_HELM"
    return "RADIO"


class _ProducerThread(QThread):
    """Background producer QThread that synthesizes upcoming dialog lines ahead of playback."""

    def __init__(
        self,
        backend: _SynthesizerBackend,
        items: list[DialogItem] | queue.Queue[DialogItem | None],
        out_queue: queue.Queue[SynthesizedLine | None],
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.items = items
        self.out_queue = out_queue
        self.cancel_event = cancel_event

    def run(self) -> None:
        co_init = False
        try:
            import pythoncom  # type: ignore

            pythoncom.CoInitialize()
            co_init = True
        except Exception:
            pass

        try:
            if isinstance(self.items, queue.Queue):
                while not self.cancel_event.is_set():
                    try:
                        item = self.items.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if item is None or self.cancel_event.is_set():
                        break
                    synth = self.backend.synthesize(item)
                    if self.cancel_event.is_set():
                        break
                    self.out_queue.put(synth)
            else:
                for item in self.items:
                    if self.cancel_event.is_set():
                        break
                    synth = self.backend.synthesize(item)
                    if self.cancel_event.is_set():
                        break
                    self.out_queue.put(synth)
        finally:
            self.out_queue.put(None)
            if co_init:
                try:
                    import pythoncom  # type: ignore

                    pythoncom.CoUninitialize()
                except Exception:
                    pass


class _ConsumerThread(QThread):
    """Background consumer QThread that plays pre-rendered voice lines sequentially."""

    line_started = Signal(str, str)
    sequence_finished = Signal()

    def __init__(
        self,
        sound_engine: SoundEngine,
        in_queue: queue.Queue[SynthesizedLine | None],
        cancel_event: threading.Event,
        skip_event: threading.Event,
        dsp_profiles: dict[str, str],
    ) -> None:
        super().__init__()
        self.sound_engine = sound_engine
        self.in_queue = in_queue
        self.cancel_event = cancel_event
        self.skip_event = skip_event
        self.dsp_profiles = dsp_profiles

    def run(self) -> None:
        try:
            while not self.cancel_event.is_set():
                try:
                    item = self.in_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                if item is None or self.cancel_event.is_set():
                    break

                self.skip_event.clear()
                self.line_started.emit(item.speaker, item.text)
                spk_up = item.speaker.upper()
                profile = self.dsp_profiles.get(spk_up, "AUTO")
                if spk_up == "COMMS":
                    profile = _resolve_comms_dsp_profile(item.text, profile)
                self.sound_engine.play_voice_pcm(
                    item.samples, item.sample_rate, item.speaker, dsp_profile=profile
                )

                while self.sound_engine.is_voice_playing():
                    if self.cancel_event.is_set() or self.skip_event.is_set():
                        self.sound_engine.stop_voice()
                        break
                    time.sleep(0.03)

                if not self.cancel_event.is_set() and not self.skip_event.is_set():
                    time.sleep(0.18)
        finally:
            self.sequence_finished.emit()


class TTSPipeline(QObject):
    """Coordinates Producer-Consumer voice synthesis, playback, and voice selection."""

    line_started = Signal(str, str)
    sequence_finished = Signal()

    def __init__(self, sound_engine: SoundEngine, base_dir: Path | None = None) -> None:
        super().__init__()
        resolved_dir = base_dir or Path(__file__).resolve().parent.parent
        self.sound_engine = sound_engine
        self.backend = _SynthesizerBackend(resolved_dir)

        self._producer: _ProducerThread | None = None
        self._consumer: _ConsumerThread | None = None
        self._stream_in_queue: queue.Queue[DialogItem | None] | None = None
        self._retired_threads: list[QThread] = []
        self._cancel_event = threading.Event()
        self._skip_event = threading.Event()
        self._role_dsp_profiles: dict[str, str] = {
            "AI": "LCARS_COMPUTER",
            "ENGINEERING": "COMM_BADGE",
            "NAV": "BRIDGE_DIRECT",
            "COMMS": "RADIO",
        }

    @property
    def backend_label(self) -> str:
        return self.backend.backend_name

    def list_available_voices(self) -> list[VoiceOption]:
        return self.backend.list_available_voices()

    def list_dsp_profiles(self) -> dict[str, str]:
        return dict(VOICE_DSP_PROFILES)

    def get_role_voices(self) -> dict[str, str]:
        return self.backend.get_role_voices()

    def set_role_voice(self, role: str, voice_id: str) -> None:
        self.backend.set_role_voice(role, voice_id)

    def get_role_dsp_profiles(self) -> dict[str, str]:
        return dict(self._role_dsp_profiles)

    def set_role_dsp_profile(self, role: str, profile_id: str) -> None:
        role_key = role.upper().strip()
        if role_key in CREW_ROLES and profile_id in VOICE_DSP_PROFILES:
            self._role_dsp_profiles[role_key] = profile_id

    def reload_voices(self) -> None:
        """Re-scan ./voices/ after installing new Kokoro/Piper models."""
        self.backend.reload_backends()

    def set_crew_stress(self, stress: int) -> None:
        self.backend._crew_stress = max(0, min(100, int(stress)))

    @staticmethod
    def classify_voice_gender(opt: VoiceOption) -> str:
        """Infer voice gender ('FEMALE' | 'MALE' | 'NEUTRAL') from voice_id & label."""
        blob = f"{opt.voice_id} {opt.label}".lower()
        female_keys = (
            "victoria", "katja", "hedda", "amala", "kerstin", "eva", "ramona", "cori", "sonia",
            "aria", "jenny", "zira", "hazel", "susan", "seraphina", "gosia", "zofia", "paulina",
            "af_heart", "af_sky", "af_bella", "af_nova", "bf_emma",
            "weiblich", "female", "kobieta",
        )
        male_keys = (
            "martin", "stefan", "conrad", "killian", "thorsten", "karlsson", "markus",
            "david", "george", "mark", "guy", "ryan", "florian", "andrew", "michael",
            "darkman", "mc_speech", "marek",
            "am_adam", "am_michael", "bm_george",
            "männlich", "male", "mężczyzna",
        )
        if any(k in blob for k in female_keys):
            return "FEMALE"
        if any(k in blob for k in male_keys):
            return "MALE"
        return "NEUTRAL"

    @staticmethod
    def _voice_matches_language(opt: VoiceOption, language: str) -> bool:
        blob = f"{opt.voice_id} {opt.label}".lower()
        up = language.upper()
        if up == "PL":
            return any(
                k in blob
                for k in ("pl_pl", "pl-pl", "gosia", "darkman", "mc_speech", "zofia", "marek", "paulina", "polski", "(pl")
            )
        if up == "DE":
            return any(
                k in blob
                for k in (
                    "de_victoria", "de_martin", "kokoro de", "de-de", "de_de", "de-at", "de-ch",
                    "katja", "hedda", "stefan", "conrad", "killian", "thorsten", "kerstin",
                    "karlsson", "seraphina", "florian", "amala", "deutsch", "(de", "#lang=de",
                )
            )
        return any(
            k in blob
            for k in (
                "kokoro en", "en-us", "en-gb", "en_us", "en_gb", "af_", "am_", "bf_", "bm_",
                "sonia", "guy", "jenny", "andrew", "ryan", "cori", "zira", "david", "hazel",
                "sky", "adam", "bella", "heart", "nova", "emma", "george", "michael",
            )
        )

    def auto_assign_voices_for_crew(
        self,
        crew_profiles: dict[str, dict[str, object]],
        language: str = "DE",
    ) -> dict[str, tuple[str, str]]:
        """Automatically match TTS voice (language & gender — ALWAYS staying in top HQ Kokoro/Piper tier!)."""
        opts = self.list_available_voices()
        if not opts:
            return {}

        # Prefer HQ local Kokoro-82M ONNX first (0 VRAM), then Piper > Edge-TTS > OneCore > SAPI5
        backend_rank = {"KOKORO-ONNX": 0, "PIPER-TTS": 1, "EDGE-TTS": 2, "ONECORE": 3, "SAPI5": 4}
        ranked = sorted(
            opts,
            key=lambda o: (
                0 if self._voice_matches_language(o, language) else 1,
                backend_rank.get(o.backend, 5),
                o.label,
            ),
        )

        # Restrict to the highest available HQ backend tier for the target language so DE never downgrades
        # from Kokoro-82M to robotic Windows OneCore just to avoid reusing Martin/Victoria!
        lang_all = [o for o in ranked if self._voice_matches_language(o, language)] or ranked
        top_backend_rank = min(backend_rank.get(o.backend, 5) for o in lang_all)
        lang_pool = [o for o in lang_all if backend_rank.get(o.backend, 5) == top_backend_rank] or lang_all

        used_ids: set[str] = set()
        assigned: dict[str, tuple[str, str]] = {}

        for role in ("AI", "ENGINEERING", "NAV", "COMMS"):
            prof = crew_profiles.get(role) or {}
            default_gender = "FEMALE" if role == "AI" else ("MALE" if role == "ENGINEERING" else "FEMALE")
            gender = str(prof.get("gender", default_gender)).upper().strip()

            chosen: VoiceOption | None = None
            if gender in ("FEMALE", "MALE"):
                # 1. Unused voice in top HQ tier matching gender
                for o in lang_pool:
                    if o.voice_id not in used_ids and self.classify_voice_gender(o) == gender:
                        chosen = o
                        break
                # 2. Reuse matching gender in top HQ tier (NEVER downgrade to OneCore!)
                if chosen is None:
                    for o in lang_pool:
                        if self.classify_voice_gender(o) == gender:
                            chosen = o
                            break
            else:
                # DROID: pick a distinct voice in top HQ tier and apply ROBOT DSP
                for o in lang_pool:
                    if o.voice_id not in used_ids:
                        chosen = o
                        break

            if chosen is None:
                chosen = next((o for o in lang_pool if o.voice_id not in used_ids), lang_pool[0])

            used_ids.add(chosen.voice_id)
            self.set_role_voice(role, chosen.voice_id)

            if gender == "DROID":
                dsp = "ROBOT"
            elif role == "AI":
                dsp = "LCARS_COMPUTER"
            elif role == "ENGINEERING":
                dsp = "COMM_BADGE"
            elif role == "COMMS":
                dsp = "RADIO"
            else:
                dsp = "BRIDGE_DIRECT"
            self.set_role_dsp_profile(role, dsp)
            assigned[role] = (chosen.voice_id, dsp)

        return assigned

    def play_dialog(self, dialog: list[dict[str, str]], language: str) -> None:
        """Cancel any active playback and start Producer-Consumer playback for new dialog."""
        self.stop_all()

        items = [
            DialogItem(
                speaker=str(d.get("speaker", "AI")).upper(),
                text=str(d.get("text", "")),
                language=language,
            )
            for d in dialog
            if str(d.get("text", "")).strip()
        ]
        if not items:
            self.sequence_finished.emit()
            return

        self._cancel_event = threading.Event()
        self._skip_event = threading.Event()
        ready_queue: queue.Queue[SynthesizedLine | None] = queue.Queue(maxsize=4)

        self._producer = _ProducerThread(
            self.backend, items, ready_queue, self._cancel_event
        )
        self._consumer = _ConsumerThread(
            self.sound_engine,
            ready_queue,
            self._cancel_event,
            self._skip_event,
            dict(self._role_dsp_profiles),
        )
        self._consumer.line_started.connect(self.line_started.emit)
        self._consumer.sequence_finished.connect(self.sequence_finished.emit)

        self._producer.start()
        self._consumer.start()

    def start_streaming_session(self, _language: str = "DE") -> None:
        """Start an open Producer-Consumer TTS stream so lines can speak as they arrive from the LLM."""
        self.stop_all()
        self._cancel_event = threading.Event()
        self._skip_event = threading.Event()
        self._stream_in_queue = queue.Queue()
        ready_queue: queue.Queue[SynthesizedLine | None] = queue.Queue(maxsize=6)

        self._producer = _ProducerThread(
            self.backend, self._stream_in_queue, ready_queue, self._cancel_event
        )
        self._consumer = _ConsumerThread(
            self.sound_engine,
            ready_queue,
            self._cancel_event,
            self._skip_event,
            dict(self._role_dsp_profiles),
        )
        self._consumer.line_started.connect(self.line_started.emit)
        self._consumer.sequence_finished.connect(self.sequence_finished.emit)

        self._producer.start()
        self._consumer.start()

    def enqueue_stream_line(self, speaker: str, text: str, language: str) -> None:
        """Push a single newly-streamed dialog line into the live TTS producer queue."""
        clean_text = str(text or "").strip()
        if not clean_text:
            return
        if (
            self._stream_in_queue is None
            or self._producer is None
            or not self._producer.isRunning()
        ):
            self.start_streaming_session()
        if self._stream_in_queue is not None:
            self._stream_in_queue.put(
                DialogItem(speaker=str(speaker or "AI").upper(), text=clean_text, language=language)
            )

    def finish_streaming_session(self) -> None:
        """Signal the end of a streaming LLM turn so the producer thread closes cleanly."""
        if self._stream_in_queue is not None:
            self._stream_in_queue.put(None)
            self._stream_in_queue = None

    def preview_role_voice(self, role: str, language: str = "DE") -> None:
        """Play a short test phrase for the selected crew role."""
        samples = {
            "DE": {
                "AI": "Schiffs-KI bereit. Alle Brückensysteme nominal.",
                "ENGINEERING": "Maschinenraum meldet stabile Reaktorleistung, Captain.",
                "NAV": "Navigation online. Langstreckensensoren sind kalibriert.",
                "COMMS": "Hier spricht Frachter Kestrel auf Subraum-Notfrequenz, bitte kommen!",
            },
            "EN": {
                "AI": "Ship AI online. All bridge systems nominal.",
                "ENGINEERING": "Engineering reporting steady reactor output, Captain.",
                "NAV": "Navigation ready. Long-range sensors are calibrated.",
                "COMMS": "This is freighter Kestrel on emergency subspace band, please respond!",
            },
            "PL": {
                "AI": "Komputer pokładowy gotowy. Wszystkie systemy mostka w normie, Kapitanie.",
                "ENGINEERING": "Maszynownia melduje stabilną moc reaktora, Kapitanie.",
                "NAV": "Nawigacja online. Czujniki dalekiego zasięgu skalibrowane.",
                "COMMS": "Tu frachtowiec Kestrel na awaryjnym kanale podprzestrzennym, odbiór!",
            },
        }
        phrase = samples.get(language, samples["DE"]).get(role.upper(), "Test.")
        self.play_dialog([{"speaker": role.upper(), "text": phrase}], language)

    def skip_current(self) -> None:
        """Skip the currently speaking crew member and advance to the next."""
        self._skip_event.set()
        self.sound_engine.stop_voice()

    def stop_all(self, wait_for_finish: bool = False) -> None:
        """Stop playback and wait cleanly for worker threads."""
        self._cancel_event.set()
        self._skip_event.set()
        if self._stream_in_queue is not None:
            try:
                self._stream_in_queue.put_nowait(None)
            except Exception:
                pass
            self._stream_in_queue = None
        self.sound_engine.stop_voice()
        if wait_for_finish:
            self.backend.abort_active_subprocess()

        wait_ms = 5000 if wait_for_finish else 1500
        if self._consumer is not None and self._consumer.isRunning():
            if not self._consumer.wait(wait_ms):
                if wait_for_finish:
                    self._consumer.terminate()
                    self._consumer.wait(500)
                else:
                    c_ref = self._consumer
                    self._retired_threads.append(c_ref)
                    c_ref.finished.connect(
                        lambda t=c_ref: self._retired_threads.remove(t) if t in self._retired_threads else None
                    )
        if self._producer is not None and self._producer.isRunning():
            if not self._producer.wait(wait_ms):
                if wait_for_finish:
                    self._producer.terminate()
                    self._producer.wait(500)
                else:
                    p_ref = self._producer
                    self._retired_threads.append(p_ref)
                    p_ref.finished.connect(
                        lambda t=p_ref: self._retired_threads.remove(t) if t in self._retired_threads else None
                    )
        if wait_for_finish:
            for t in list(self._retired_threads):
                if t.isRunning():
                    if not t.wait(2000):
                        t.terminate()
                        t.wait(500)
            self._retired_threads.clear()
        self._consumer = None
        self._producer = None
