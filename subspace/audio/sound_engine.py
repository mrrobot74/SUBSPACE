"""
SUBSPACE — Procedural Multi-Channel Sound Engine & Voice DSP.

Channels:
  - Channel 1 (index 0): Seamless procedural Reactor Hum ambient loop (with optional WAV override).
  - Channel 2 (index 1): Procedural Bridge SFX (sonar ping, radio click, subspace decode, confirm beep, alert).
  - Channel 3 (index 2): Voice playback with real-time speaker DSP (AI, ENGINEERING, NAV) + Auto-Ducking.

Author: mr.robot (mr.robotic@googlemail.com)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import secrets
import threading
import time
import wave

import numpy as np
import pygame
from scipy import signal

logger = logging.getLogger("subspace.audio")

SAMPLE_RATE = 44100

VOICE_DSP_PROFILES: dict[str, str] = {
    "AUTO": "Standard (Starfleet-Brücke)",
    "LCARS_COMPUTER": "Schiffscomputer (Klar + LCARS-Chime, ohne Roboter-Verzerrung)",
    "COMM_BADGE": "Kommunikator / Maschinenraum (Warm + Comm-Badge-Ton)",
    "BRIDGE_DIRECT": "Brücke Direkt (Natürliche Raumakustik)",
    "RADIO": "Funkgerät (Rau + Bandpass + Sättigung)",
    "ROBOT": "Android / Roboter (Metall-Ringmod + Kammfilter)",
    "DEEP_HELM": "Raumanzug / Tiefer Helm (Bass-Shift + Intercom)",
    "ALIEN_ECHO": "Subraum-Echo (Stereo-Delay + Modulation)",
    "CLEAN": "Studio Pur (Ohne Effekt)",
}

MUSIC_STYLES: dict[str, str] = {
    "AUTO": "Auto-Mix (All 8 Styles · Alert-Adaptive)",
    "DEEP_SPACE": "Deep Space (Spherical + Crystal Chimes)",
    "SYNTH_PULSE": "Cassette-Synth (Retro Sequencer + Bassline)",
    "TENSION_DRONE": "Tension Drone (Dark + Heartbeat Sub)",
    "ORBITAL_DRIFT": "Orbital Drift (Melodic + FM Bells)",
    "CYBER_NOIR": "Cyber-Noir (Vangelis Brass Lead + Rain Pad)",
    "VOID_HORROR": "Void Horror (Grimdark Bowed Metal + Sonar)",
    "WARP_DRIVE": "Warp Drive (Action Arp + Electronic Kick/Hat)",
    "SOLAR_CHORAL": "Solar Choral (Interstellar Organ + Harp Arp)",
}


def _to_stereo_int16(mono_or_stereo: np.ndarray) -> np.ndarray:
    """Normalize float32 audio in [-1, 1] and convert to C-contiguous int16 stereo."""
    arr = np.asarray(mono_or_stereo, dtype=np.float32)
    if arr.ndim == 1:
        stereo = np.column_stack((arr, arr))
    elif arr.ndim == 2 and arr.shape[1] == 2:
        stereo = arr
    else:
        stereo = np.column_stack((arr.reshape(-1), arr.reshape(-1)))

    peak = float(np.max(np.abs(stereo))) if stereo.size > 0 else 0.0
    if peak > 0.98:
        stereo = stereo * (0.95 / peak)

    clipped = np.clip(stereo, -1.0, 1.0)
    return np.ascontiguousarray((clipped * 32767.0).astype(np.int16))


class SoundEngine:
    """Multi-channel procedural audio mixer and real-time voice DSP processor."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or Path(__file__).resolve().parent.parent
        self._initialized = False
        self._reactor_volume = 0.33
        self._music_volume = 0.45
        self._sfx_volume = 0.50
        self._voice_volume = 0.95
        self._current_duck_factor = 1.0
        self._target_duck_factor = 1.0
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._duck_thread: threading.Thread | None = None
        self._music_thread: threading.Thread | None = None

        self._ch_ambient: pygame.mixer.Channel | None = None
        self._ch_sfx: pygame.mixer.Channel | None = None
        self._ch_voice: pygame.mixer.Channel | None = None
        self._ch_music: pygame.mixer.Channel | None = None
        self._ch_music_b: pygame.mixer.Channel | None = None
        self._music_channels: list[pygame.mixer.Channel] = []
        self._active_music_idx: int = 0
        self._music_xfade: float = 1.0  # 0.0 -> 1.0 smooth crossfade onto active deck

        self._sfx_cache: dict[str, pygame.mixer.Sound] = {}
        self._ambient_sound: pygame.mixer.Sound | None = None
        self._music_sound: pygame.mixer.Sound | None = None
        self._music_queued_sound: pygame.mixer.Sound | None = None
        self._music_prev_sound: pygame.mixer.Sound | None = None
        self._music_seed = secrets.randbelow(1_000_000_000)
        self._music_scale_idx = secrets.randbelow(5)
        self._music_style = "AUTO"
        self._alert_level = "GREEN"
        self._active_auto_mood = "DEEP_SPACE"
        self._music_generation_count: int = 0
        self._music_epoch: int = 0
        self._voice_envelope: list[float] = []
        self._voice_start_time: float = 0.0
        self._warp_damaged = False
        self._life_support_damaged = False
        self._settings_path = self.base_dir / "audio_settings.json"
        self.load_settings()

        self._init_mixer()

    def load_settings(self) -> None:
        """Load persisted audio mixer levels if available."""
        if not self._settings_path.exists():
            return
        try:
            data = json.loads(self._settings_path.read_text(encoding="utf-8"))
            self._reactor_volume = max(0.0, min(1.0, float(data.get("reactor_volume", self._reactor_volume))))
            self._music_volume = max(0.0, min(1.0, float(data.get("music_volume", self._music_volume))))
            self._sfx_volume = max(0.0, min(1.0, float(data.get("sfx_volume", self._sfx_volume))))
            self._voice_volume = max(0.0, min(1.0, float(data.get("voice_volume", self._voice_volume))))
            style = str(data.get("music_style", self._music_style)).upper().strip()
            if style in MUSIC_STYLES:
                self._music_style = style
        except Exception as exc:
            logger.warning("Failed to load audio_settings.json: %s", exc)

    def save_settings(self) -> None:
        """Persist current audio mixer levels to audio_settings.json."""
        try:
            payload = {
                "reactor_volume": round(self._reactor_volume, 3),
                "music_volume": round(self._music_volume, 3),
                "sfx_volume": round(self._sfx_volume, 3),
                "voice_volume": round(self._voice_volume, 3),
                "music_style": self._music_style,
            }
            self._settings_path.write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
        except Exception as exc:
            logger.warning("Failed to save audio_settings.json: %s", exc)

    def _init_mixer(self) -> None:
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=1024)
            pygame.mixer.set_num_channels(8)
            self._ch_ambient = pygame.mixer.Channel(0)
            self._ch_sfx = pygame.mixer.Channel(1)
            self._ch_voice = pygame.mixer.Channel(2)
            self._ch_music = pygame.mixer.Channel(3)
            self._ch_music_b = pygame.mixer.Channel(4)
            self._music_channels = [self._ch_music, self._ch_music_b]
            self._active_music_idx = 0
            self._music_xfade = 1.0
            self._initialized = True

            self._build_sfx_cache()
            self._start_ambient_loop()
            self._start_music_loop()

            self._duck_thread = threading.Thread(
                target=self._ducking_worker,
                name="SubspaceAudioDucking",
                daemon=True,
            )
            self._duck_thread.start()

            self._music_thread = threading.Thread(
                target=self._music_stream_worker,
                name="SubspaceMusicStream",
                daemon=True,
            )
            self._music_thread.start()
            logger.info("SoundEngine initialized at %d Hz (continuous generative music active).", SAMPLE_RATE)
        except Exception as exc:
            logger.warning("Audio mixer initialization failed (running silent): %s", exc)
            self._initialized = False

    def _build_sfx_cache(self) -> None:
        self._sfx_cache["sonar_ping"] = self._make_sound(self._synth_sonar_ping())
        self._sfx_cache["radio_click"] = self._make_sound(self._synth_radio_click())
        self._sfx_cache["subspace_decode"] = self._make_sound(self._synth_subspace_decode())
        self._sfx_cache["confirm_beep"] = self._make_sound(self._synth_confirm_beep())
        self._sfx_cache["alert_klaxon"] = self._make_sound(self._synth_alert_klaxon())
        self._sfx_cache["explosion"] = self._make_sound(self._synth_explosion())
        self._sfx_cache["laser"] = self._make_sound(self._synth_laser())
        self._sfx_cache["hull_breach"] = self._make_sound(self._synth_hull_breach())
        self._sfx_cache["shield_hit"] = self._make_sound(self._synth_shield_hit())
        self._sfx_cache["thruster_burn"] = self._make_sound(self._synth_thruster_burn())
        self._sfx_cache["warp_jump"] = self._make_sound(self._synth_warp_jump())
        self._sfx_cache["enemy_fire"] = self._make_sound(self._synth_enemy_fire())
        self._sfx_cache["hull_creak"] = self._make_sound(self._synth_hull_creak())
        self._sfx_cache["heartbeat_pulse"] = self._make_sound(self._synth_heartbeat_pulse())
        self._sfx_cache["faction_chime"] = self._make_sound(self._synth_faction_chime())

    def _make_sound(self, audio: np.ndarray) -> pygame.mixer.Sound:
        pcm = _to_stereo_int16(audio)
        return pygame.sndarray.make_sound(pcm)

    # ------------------------------------------------------------------
    # Procedural Synthesizers (No external WAV files required)
    # ------------------------------------------------------------------

    def _synth_reactor_hum(self, duration: float = 8.0) -> np.ndarray:
        """Synthesize a seamless 60Hz/120Hz sub-bass + filtered air-duct noise loop."""
        n = int(SAMPLE_RATE * duration)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE

        # Exact integer cycles over 8.0s guarantee zero click at loop boundary.
        sub_60 = 0.34 * np.sin(2.0 * np.pi * 60.0 * t)
        sub_120 = 0.16 * np.sin(2.0 * np.pi * 120.0 * t + 0.4)
        sub_90 = 0.08 * np.sin(2.0 * np.pi * 90.0 * t)
        lfo = 0.85 + 0.15 * np.sin(2.0 * np.pi * 0.25 * t)

        rng = np.random.default_rng(42)
        white = rng.standard_normal(n).astype(np.float32)
        sos = signal.butter(4, [45.0, 260.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        rumble_noise = signal.sosfilt(sos, white).astype(np.float32) * 0.45

        # Crossfade loop ends slightly for noise continuity
        fade_len = int(0.15 * SAMPLE_RATE)
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        rumble_noise[:fade_len] = (
            rumble_noise[:fade_len] * ramp + rumble_noise[-fade_len:] * (1.0 - ramp)
        )

        mono = (sub_60 + sub_120 + sub_90) * lfo + rumble_noise

        # Acoustic subsystem damage cues: warp stutter & life-support air hiss
        if self._warp_damaged:
            stutter = 0.72 + 0.28 * np.sin(2.0 * np.pi * 2.25 * t) * np.sin(2.0 * np.pi * 0.5 * t)
            mono = mono * stutter
        if self._life_support_damaged:
            sos_hiss = signal.butter(3, [2400.0, 6800.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
            hiss_raw = signal.sosfilt(sos_hiss, rng.standard_normal(n).astype(np.float32)).astype(np.float32)
            # Periodic valve hiss every 2.0s
            valve_env = np.maximum(0.0, np.sin(np.pi * (t % 2.0) / 0.6)) * ((t % 2.0) < 0.6)
            mono = mono + hiss_raw * valve_env * 0.14

        # Subtle stereo width; attenuated by 40% for balanced background presence
        left = mono * 0.27
        right = np.roll(mono, 37) * 0.27
        return np.column_stack((left, right)).astype(np.float32)

    def set_damage_cues(self, warp_damaged: bool, life_support_damaged: bool) -> None:
        """Update acoustic damage cues in the reactor ambient loop when subsystem states change."""
        if warp_damaged == self._warp_damaged and life_support_damaged == self._life_support_damaged:
            return
        self._warp_damaged = warp_damaged
        self._life_support_damaged = life_support_damaged
        if self._initialized and self._ch_ambient is not None:
            self._ambient_sound = self._make_sound(self._synth_reactor_hum())
            self._ch_ambient.stop()
            self._ch_ambient.set_volume(self._reactor_volume * self._current_duck_factor)
            self._ch_ambient.play(self._ambient_sound, loops=-1)

    def _synth_sonar_ping(self) -> np.ndarray:
        dur = 1.15
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        freq = 1180.0 - 45.0 * t
        env = np.exp(-3.6 * t) * (1.0 - np.exp(-180.0 * t))
        tone = 0.48 * np.sin(2.0 * np.pi * freq * t) + 0.14 * np.sin(2.0 * np.pi * freq * 2.0 * t)
        return (tone * env).astype(np.float32)

    def _synth_radio_click(self) -> np.ndarray:
        dur = 0.065
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        rng = np.random.default_rng(7)
        noise = rng.standard_normal(n).astype(np.float32)
        sos = signal.butter(3, [900.0, 3400.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        burst = signal.sosfilt(sos, noise).astype(np.float32)
        click_tone = 0.35 * np.sin(2.0 * np.pi * 1750.0 * t) * np.exp(-95.0 * t)
        env = np.exp(-48.0 * t)
        return ((burst * 0.65 * env) + click_tone) * 0.7

    def _synth_subspace_decode(self) -> np.ndarray:
        dur = 0.65
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        mod = np.sin(2.0 * np.pi * 14.0 * t)
        carrier = np.sin(2.0 * np.pi * (520.0 + 95.0 * mod) * t)
        shimmer = 0.4 * np.sin(2.0 * np.pi * 1040.0 * t)
        env = np.sin(np.pi * (t / dur)) ** 0.7
        return ((carrier + shimmer) * env * 0.25).astype(np.float32)

    def _synth_confirm_beep(self) -> np.ndarray:
        dur = 0.18
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        half = n // 2
        sig = np.zeros(n, dtype=np.float32)
        sig[:half] = np.sin(2.0 * np.pi * 880.0 * t[:half])
        sig[half:] = np.sin(2.0 * np.pi * 1320.0 * t[half:])
        env = np.ones(n, dtype=np.float32)
        fade = int(0.015 * SAMPLE_RATE)
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
        return (sig * env * 0.30).astype(np.float32)

    def _synth_alert_klaxon(self) -> np.ndarray:
        dur = 0.55
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        freq = 440.0 + 180.0 * np.sin(2.0 * np.pi * 4.5 * t)
        wave_sig = np.tanh(1.8 * np.sin(2.0 * np.pi * freq * t))
        env = np.sin(np.pi * t / dur) ** 0.5
        return (wave_sig * env * 0.28).astype(np.float32)

    def _synth_ai_chime(self) -> np.ndarray:
        """Clean three-note LCARS-style computer acknowledgment chime."""
        dur = 0.21
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        s1 = n // 3
        s2 = (2 * n) // 3
        sig = np.zeros(n, dtype=np.float32)
        sig[:s1] = np.sin(2.0 * np.pi * 1046.5 * t[:s1])
        sig[s1:s2] = np.sin(2.0 * np.pi * 1318.5 * t[s1:s2])
        sig[s2:] = np.sin(2.0 * np.pi * 1567.98 * t[s2:])
        env = np.exp(-10.0 * t) * (1.0 - np.exp(-260.0 * t))
        return (sig * env * 0.22).astype(np.float32)

    def _synth_bridge_bleep(self) -> np.ndarray:
        """Clean dual-tone comm-badge chirp for bridge/engineering comms."""
        dur = 0.14
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        half = n // 2
        sig = np.zeros(n, dtype=np.float32)
        sig[:half] = np.sin(2.0 * np.pi * 1174.66 * t[:half])
        sig[half:] = np.sin(2.0 * np.pi * 1760.0 * t[half:])
        env = np.exp(-14.0 * t) * (1.0 - np.exp(-240.0 * t))
        return (sig * env * 0.20).astype(np.float32)

    def _synth_explosion(self) -> np.ndarray:
        """Deep sub-bass impact + filtered blast wave + stereo debris crackle."""
        dur = 2.1
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        rng = np.random.default_rng(91)

        # Sub-bass punch dropping from 135 Hz -> 26 Hz
        freq_sweep = 26.0 + 109.0 * np.exp(-5.2 * t)
        phase = 2.0 * np.pi * np.cumsum(freq_sweep) / SAMPLE_RATE
        sub_boom = np.sin(phase) * np.exp(-2.3 * t) * 0.75

        # Filtered blast noise
        noise = rng.standard_normal(n).astype(np.float32)
        sos_lp = signal.butter(4, 950.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        blast = signal.sosfilt(sos_lp, noise).astype(np.float32) * np.exp(-2.6 * t) * 0.9

        # Stereo debris crackle tail (soft-limited to prevent peak spikes)
        crackle_l = np.tanh((rng.standard_normal(n).astype(np.float32) ** 3) * 0.4) * np.exp(-3.4 * t) * 0.25
        crackle_r = np.tanh((rng.standard_normal(n).astype(np.float32) ** 3) * 0.4) * np.exp(-3.4 * t) * 0.25
        sos_hp = signal.butter(2, [400.0, 5200.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        crackle_l = signal.sosfilt(sos_hp, crackle_l).astype(np.float32)
        crackle_r = signal.sosfilt(sos_hp, crackle_r).astype(np.float32)

        core = np.tanh((sub_boom + blast) * 1.45).astype(np.float32) * 0.85
        left = np.tanh(core + crackle_l).astype(np.float32)
        right = np.tanh(np.roll(core, 29) + crackle_r).astype(np.float32)
        return np.column_stack((left, right)).astype(np.float32)

    def _synth_laser(self) -> np.ndarray:
        """Sci-Fi phaser / plasma beam discharge with rapid downward FM sweep."""
        dur = 0.55
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE

        freq = 190.0 + 2100.0 * np.exp(-11.5 * t)
        fm = 75.0 * np.sin(2.0 * np.pi * 65.0 * t) * np.exp(-6.0 * t)
        phase = 2.0 * np.pi * np.cumsum(freq + fm) / SAMPLE_RATE
        beam = 0.65 * np.sin(phase) + 0.25 * np.sin(2.0 * phase)
        env = np.exp(-5.5 * t) * (1.0 - np.exp(-400.0 * t))
        sig = np.tanh(beam * env * 1.6).astype(np.float32) * 0.65
        return np.column_stack((sig, np.roll(sig, 14))).astype(np.float32)

    def _synth_enemy_fire(self) -> np.ndarray:
        """Menacing hostile disruptor twin-pulse bolt."""
        dur = 0.68
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        sig = np.zeros(n, dtype=np.float32)
        for offset in (0.0, 0.24):
            dt = np.maximum(0.0, t - offset)
            mask = (t >= offset).astype(np.float32)
            freq = 120.0 + 980.0 * np.exp(-15.0 * dt)
            ph = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
            bolt = (0.6 * signal.sawtooth(ph, width=0.25) + 0.4 * np.sin(ph)) * np.exp(-11.0 * dt) * mask
            sig += bolt
        sig = np.tanh(sig * 1.5).astype(np.float32) * 0.62
        return np.column_stack((np.roll(sig, 19), sig)).astype(np.float32)

    def _synth_hull_creak(self) -> np.ndarray:
        """Subtle metallic structural hull stress groan when hull integrity is low."""
        dur = 1.4
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        f = 78.0 + 18.0 * np.sin(2.0 * np.pi * 1.3 * t)
        mod = 1.8 * np.sin(2.0 * np.pi * 195.0 * t)
        env = np.maximum(0.0, np.sin(np.pi * t / dur)) ** 1.2
        groan = np.sin(2.0 * np.pi * f * t + mod) * env * 0.22
        return np.column_stack((groan, np.roll(groan, 45))).astype(np.float32)

    def _synth_heartbeat_pulse(self) -> np.ndarray:
        """Subtle tense double-thump heartbeat pulse for high crew stress (>=75%)."""
        dur = 0.9
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        b1 = np.sin(2.0 * np.pi * 54.0 * t) * np.exp(-14.0 * t) * 0.34
        dt2 = np.maximum(0.0, t - 0.20)
        b2 = np.sin(2.0 * np.pi * 48.0 * dt2) * np.exp(-16.0 * dt2) * (t >= 0.20) * 0.24
        sig = (b1 + b2).astype(np.float32)
        return np.column_stack((sig, sig)).astype(np.float32)

    def _synth_faction_chime(self) -> np.ndarray:
        """Crisp 3-note subspace diplomatic transmission chime."""
        dur = 0.62
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        sig = np.zeros(n, dtype=np.float32)
        for off, freq in ((0.0, 523.25), (0.14, 659.25), (0.28, 783.99)):
            dt = np.maximum(0.0, t - off)
            m = (t >= off).astype(np.float32)
            sig += np.sin(2.0 * np.pi * freq * dt) * np.exp(-7.5 * dt) * m * 0.22
        return np.column_stack((sig, np.roll(sig, 22))).astype(np.float32)

    def _synth_hull_breach(self) -> np.ndarray:
        """Metallic structural tear + snap + high-pressure oxygen decompression hiss."""
        dur = 2.2
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        rng = np.random.default_rng(313)

        # Groaning/tearing metal resonance
        groan_f = 115.0 + 35.0 * np.sin(2.0 * np.pi * 2.5 * t)
        mod = np.sin(2.0 * np.pi * 265.0 * t)
        metal = np.sin(2.0 * np.pi * groan_f * t + 2.4 * mod) * np.exp(-2.1 * t) * 0.55

        # Sharp hull snap impact at t=0.05s
        snap_env = np.exp(-38.0 * np.abs(t - 0.05))
        snap = rng.standard_normal(n).astype(np.float32) * snap_env * 0.8

        # High-pressure air hiss
        air_noise = rng.standard_normal(n).astype(np.float32)
        sos_air = signal.butter(3, [1800.0, 7500.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        hiss = signal.sosfilt(sos_air, air_noise).astype(np.float32)
        hiss_env = np.clip((t - 0.06) * 8.0, 0.0, 1.0) * np.exp(-1.1 * np.maximum(0.0, t - 0.06))
        hiss = hiss * hiss_env * 0.45

        left = np.tanh((metal + snap + hiss) * 1.2).astype(np.float32)
        right = np.tanh((np.roll(metal, 41) + snap * 0.9 + np.roll(hiss, 73)) * 1.2).astype(np.float32)
        return np.column_stack((left, right)).astype(np.float32)

    def _synth_shield_hit(self) -> np.ndarray:
        """Electromagnetic deflector impact pulse + static discharge."""
        dur = 0.85
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        rng = np.random.default_rng(77)

        freq = 140.0 + 480.0 * np.exp(-7.0 * t)
        wobble = 60.0 * np.sin(2.0 * np.pi * 32.0 * t)
        phase = 2.0 * np.pi * np.cumsum(freq + wobble) / SAMPLE_RATE
        pulse = np.sin(phase) * np.exp(-4.2 * t) * 0.65

        spark = rng.standard_normal(n).astype(np.float32)
        sos = signal.butter(3, [1200.0, 5800.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        spark = signal.sosfilt(sos, spark).astype(np.float32) * np.exp(-6.5 * t) * 0.35

        sig = np.tanh((pulse + spark) * 1.3).astype(np.float32)
        return np.column_stack((sig, np.roll(sig, 22))).astype(np.float32)

    def _synth_thruster_burn(self) -> np.ndarray:
        """Ion/rocket thruster burn swell."""
        dur = 1.4
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        rng = np.random.default_rng(55)
        noise = rng.standard_normal(n).astype(np.float32)
        sos = signal.butter(4, [45.0, 360.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        rumble = signal.sosfilt(sos, noise).astype(np.float32)
        env = np.maximum(0.0, np.sin(np.pi * t / dur)) ** 0.6
        sig = np.tanh(rumble * env * 2.2).astype(np.float32) * 0.55
        return np.column_stack((sig, np.roll(sig, 33))).astype(np.float32)

    def _synth_warp_jump(self) -> np.ndarray:
        """Rising subspace harmonic sweep + sub-bass arrival thump."""
        dur = 1.5
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        freq = 95.0 * (2.0 ** (3.2 * (t / dur)))
        phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
        sweep = np.sin(phase) * (np.maximum(0.0, np.sin(np.pi * t / dur)) ** 0.7) * 0.45
        thump = np.sin(2.0 * np.pi * 55.0 * t) * np.exp(-6.0 * np.maximum(0.0, dur - 0.25 - t)) * 0.35
        sig = (sweep + thump).astype(np.float32)
        return np.column_stack((sig, np.roll(sig, 25))).astype(np.float32)

    @staticmethod
    def _apply_stereo_space_echo(
        left: np.ndarray,
        right: np.ndarray,
        delay_s: float = 0.375,
        feedback: float = 0.36,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast vectorized stereo ping-pong tape echo for lush sci-fi spaciousness."""
        n = len(left)
        d1 = max(1, min(n - 1, int(delay_s * SAMPLE_RATE)))
        d2 = max(1, min(n - 1, int(delay_s * 1.5 * SAMPLE_RATE)))
        d3 = max(1, min(n - 1, int(delay_s * 2.25 * SAMPLE_RATE)))
        out_l = left.copy()
        out_r = right.copy()
        if n > d1:
            out_r[d1:] += left[:-d1] * feedback
            out_l[d1:] += right[:-d1] * (feedback * 0.72)
        if n > d2:
            out_l[d2:] += left[:-d2] * (feedback * 0.52)
            out_r[d2:] += right[:-d2] * (feedback * 0.48)
        if n > d3:
            out_r[d3:] += left[:-d3] * (feedback * 0.28)
            out_l[d3:] += right[:-d3] * (feedback * 0.28)
        return out_l, out_r

    def _synth_ambient_music(
        self,
        seed: int = 101,
        duration: float = 16.0,
        style: str = "AUTO",
        scale_idx: int | None = None,
    ) -> np.ndarray:
        """Procedurally generate a rich 16s Sci-Fi soundtrack phrase across 8 styles & 10 modal scales."""
        n = int(SAMPLE_RATE * duration)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        rng = np.random.default_rng(seed)

        style_keys = (
            "DEEP_SPACE",
            "SYNTH_PULSE",
            "TENSION_DRONE",
            "ORBITAL_DRIFT",
            "CYBER_NOIR",
            "VOID_HORROR",
            "WARP_DRIVE",
            "SOLAR_CHORAL",
        )
        resolved_style = style.upper().strip()
        if resolved_style == "AUTO" or resolved_style not in style_keys:
            resolved_style = style_keys[seed % len(style_keys)]

        # 10 distinct Sci-Fi modal scales (root -> 6 tones in Hz)
        scales = [
            [65.41, 77.78, 98.00, 116.54, 130.81, 146.83],   # 0: C minor 9
            [58.27, 69.30, 87.31, 103.83, 116.54, 130.81],   # 1: Bb minor
            [73.42, 87.31, 110.00, 123.47, 146.83, 164.81],  # 2: D Dorian (heroic)
            [55.00, 61.74, 82.41, 98.00, 110.00, 123.47],    # 3: A Phrygian (dark)
            [61.74, 73.42, 92.50, 110.00, 123.47, 138.59],   # 4: B minor 9
            [69.30, 77.78, 92.50, 103.83, 116.54, 138.59],   # 5: F# Lydian (Interstellar)
            [82.41, 92.50, 98.00, 123.47, 130.81, 164.81],   # 6: E Hirajoshi (exotic sci-fi)
            [49.00, 58.27, 73.42, 77.78, 92.50, 98.00],      # 7: G Harmonic Minor (dramatic)
            [73.42, 82.41, 92.50, 103.83, 116.54, 130.81],   # 8: D Whole-Tone (alien mystery)
            [62.23, 73.42, 92.50, 110.00, 123.47, 146.83],   # 9: Eb Minor 9 (Blade Runner Noir)
        ]
        chosen_scale_idx = (
            int(scale_idx) % len(scales)
            if scale_idx is not None
            else int(rng.integers(0, len(scales)))
        )
        scale = scales[chosen_scale_idx]

        # 1. Breathing stereo pad with randomized chord progressions & synth timbre per phrase
        voicing_pool = [
            (0, 2, 4, 5),
            (3, 0, 2, 4),
            (1, 3, 4, 5),
            (2, 4, 0, 3),
            (0, 1, 3, 5),
            (4, 2, 1, 0),
            (0, 2, 3, 5),
            (1, 2, 4, 5),
        ]
        n_chords = int(rng.choice([2, 4, 4, 4]))  # occasional slow 2-chord cinematic drift
        chosen_idx = rng.choice(len(voicing_pool), size=n_chords, replace=False)
        chord_indices = [voicing_pool[int(k)] for k in chosen_idx]
        pad_timbre = int(rng.integers(0, 4))  # 0=warm saw, 1=hollow pulse, 2=glassy FM, 3=organ/choral
        pad_l = np.zeros(n, dtype=np.float32)
        pad_r = np.zeros(n, dtype=np.float32)
        seg_len = n // n_chords
        lfo_rate = float(rng.uniform(0.08, 0.24))
        pad_lfo = 0.80 + 0.20 * np.sin(2.0 * np.pi * lfo_rate * t)

        for i, (a, b, c, d) in enumerate(chord_indices):
            s0 = i * seg_len
            s1 = (i + 1) * seg_len if i < n_chords - 1 else n
            seg_t = np.arange(s1 - s0, dtype=np.float32) / SAMPLE_RATE
            seg_env = (
                np.maximum(0.0, np.sin(np.pi * np.linspace(0.0, 1.0, s1 - s0, dtype=np.float32)))
                ** 0.42
            )
            freqs = [scale[a], scale[b] * 2.0, scale[c] * 2.0, scale[d] * 2.0]
            cl = np.zeros(s1 - s0, dtype=np.float32)
            cr = np.zeros(s1 - s0, dtype=np.float32)
            for idx_f, f in enumerate(freqs):
                detune = 0.009 if resolved_style in ("TENSION_DRONE", "VOID_HORROR") else float(rng.uniform(0.003, 0.006))
                fl, fr = f * (1.0 - detune), f * (1.0 + detune)
                if resolved_style == "SOLAR_CHORAL" or pad_timbre == 3:
                    # Lush pipe-organ / choral harmonic stack (1x + 2x + 3x + 4x)
                    w_l = (
                        0.55 * np.sin(2.0 * np.pi * fl * seg_t)
                        + 0.25 * np.sin(2.0 * np.pi * (fl * 2.0) * seg_t)
                        + 0.12 * np.sin(2.0 * np.pi * (fl * 3.0) * seg_t)
                        + 0.08 * np.sin(2.0 * np.pi * (fl * 4.0) * seg_t)
                    )
                    w_r = (
                        0.55 * np.sin(2.0 * np.pi * fr * seg_t)
                        + 0.25 * np.sin(2.0 * np.pi * (fr * 2.0) * seg_t)
                        + 0.12 * np.sin(2.0 * np.pi * (fr * 3.0) * seg_t)
                        + 0.08 * np.sin(2.0 * np.pi * (fr * 4.0) * seg_t)
                    )
                elif pad_timbre == 2:
                    # Glassy FM atmospheric pad
                    mod_l = 0.75 * np.sin(2.0 * np.pi * (fl * 2.0) * seg_t)
                    mod_r = 0.75 * np.sin(2.0 * np.pi * (fr * 2.0) * seg_t)
                    w_l = np.sin(2.0 * np.pi * fl * seg_t + mod_l)
                    w_r = np.sin(2.0 * np.pi * fr * seg_t + mod_r)
                elif pad_timbre == 1:
                    # Hollow analog triangle + soft pulse blend
                    w_l = 0.65 * signal.sawtooth(2.0 * np.pi * fl * seg_t, width=0.5) + 0.35 * np.sin(2.0 * np.pi * fl * seg_t)
                    w_r = 0.65 * signal.sawtooth(2.0 * np.pi * fr * seg_t, width=0.5) + 0.35 * np.sin(2.0 * np.pi * fr * seg_t)
                else:
                    # Classic warm analog saw/sine pad
                    w_l = 0.70 * np.sin(2.0 * np.pi * fl * seg_t) + 0.30 * signal.sawtooth(2.0 * np.pi * fl * seg_t, width=0.5)
                    w_r = 0.70 * np.sin(2.0 * np.pi * fr * seg_t) + 0.30 * signal.sawtooth(2.0 * np.pi * fr * seg_t, width=0.5)
                gain = 0.13 if idx_f < 3 else 0.06
                cl += gain * w_l
                cr += gain * w_r
            pad_l[s0:s1] = cl * seg_env * pad_lfo[s0:s1]
            pad_r[s0:s1] = cr * seg_env * pad_lfo[s0:s1]

        # 2. Style-specific rhythmic / melodic / atmospheric layer
        layer_l = np.zeros(n, dtype=np.float32)
        layer_r = np.zeros(n, dtype=np.float32)

        if resolved_style == "SYNTH_PULSE":
            # Varied 32/64-step retro cassette-futurism bass & arp sequencer
            steps = int(rng.choice([32, 64]))
            step_len = n // steps
            motif_len = int(rng.choice([4, 8, 8, 12]))
            pattern = [scale[int(rng.integers(0, len(scale)))] * (1.0 if i % 4 == 0 else 2.0) for i in range(motif_len)]
            rest_mask = [rng.random() > 0.24 for _ in range(motif_len)]
            rest_mask[0] = True
            for step in range(steps):
                if not rest_mask[step % motif_len]:
                    continue
                p0 = step * step_len
                p1 = min(n, p0 + step_len)
                st_t = np.arange(p1 - p0, dtype=np.float32) / SAMPLE_RATE
                f = pattern[step % motif_len]
                saw = signal.sawtooth(2.0 * np.pi * f * st_t, width=0.35)
                pulse = (0.55 * np.sin(2.0 * np.pi * f * st_t) + 0.45 * saw) * np.exp(-9.0 * st_t)
                accent = 0.22 if step % 4 == 0 else 0.13
                pan = 0.78 if step % 2 == 0 else 0.42
                layer_l[p0:p1] += pulse * accent * pan
                layer_r[p0:p1] += pulse * accent * (1.15 - pan)

        elif resolved_style == "TENSION_DRONE":
            # Brooding heartbeat sub-thump + eerie FM metallic swell
            beats = int(rng.choice([12, 16]))
            beat_len = n // beats
            for b in range(beats):
                p0 = b * beat_len
                p1 = min(n, p0 + beat_len)
                bt = np.arange(p1 - p0, dtype=np.float32) / SAMPLE_RATE
                sub = np.sin(2.0 * np.pi * (scale[0] * 0.85) * bt) * np.exp(-7.0 * bt) * 0.28
                double_hit = (
                    np.sin(2.0 * np.pi * (scale[0] * 0.75) * np.maximum(0.0, bt - 0.18))
                    * np.exp(-9.0 * np.maximum(0.0, bt - 0.18))
                    * (bt >= 0.18)
                    * 0.16
                )
                layer_l[p0:p1] += sub + double_hit
                layer_r[p0:p1] += sub + double_hit
            fm_mod = 3.5 * np.sin(2.0 * np.pi * (scale[1] * 3.0) * t)
            swell = np.sin(2.0 * np.pi * (scale[2] * 4.0) * t + fm_mod) * (
                0.5 - 0.5 * np.cos(2.0 * np.pi * 0.25 * t)
            ) * 0.055
            layer_l += swell
            layer_r += np.roll(swell, 180)

        elif resolved_style == "ORBITAL_DRIFT":
            # Melodic FM bell / glassy electric-pad arpeggio with stereo ping-pong echo
            notes = int(rng.choice([16, 24]))
            note_len = n // notes
            melody_idx = [int(rng.integers(0, len(scale))) for _ in range(8)]
            for idx_n in range(notes):
                if rng.random() < 0.25:
                    continue
                p0 = idx_n * note_len
                p1 = min(n, p0 + note_len)
                nt = np.arange(p1 - p0, dtype=np.float32) / SAMPLE_RATE
                oct_mult = 4.0 if (idx_n % 3 != 0) else 2.0
                f = scale[melody_idx[idx_n % 8]] * oct_mult
                bell = np.sin(2.0 * np.pi * f * nt + 1.5 * np.sin(2.0 * np.pi * (f * 2.0) * nt) * np.exp(-4.0 * nt))
                bell *= np.exp(-2.6 * nt) * (1.0 - np.exp(-150.0 * nt)) * 0.12
                if idx_n % 2 == 0:
                    layer_l[p0:p1] += bell
                    layer_r[p0:p1] += bell * 0.50
                else:
                    layer_l[p0:p1] += bell * 0.50
                    layer_r[p0:p1] += bell
            layer_l, layer_r = self._apply_stereo_space_echo(layer_l, layer_r, delay_s=0.375, feedback=0.40)

        elif resolved_style == "CYBER_NOIR":
            # Vangelis / Blade Runner style expressive vibrato CS-80 brass lead + subtle cosmic rain hiss
            phrases = 4
            ph_len = n // phrases
            lead_notes = [scale[int(rng.integers(0, len(scale)))] * 4.0 for _ in range(phrases)]
            for p_i, f_lead in enumerate(lead_notes):
                if rng.random() < 0.15:
                    continue
                p0 = p_i * ph_len
                p1 = min(n, p0 + ph_len)
                pt = np.arange(p1 - p0, dtype=np.float32) / SAMPLE_RATE
                # Slow expressive attack + vibrato swell
                env = np.maximum(0.0, np.sin(np.pi * np.linspace(0.0, 1.0, p1 - p0, dtype=np.float32))) ** 0.75
                vib = 1.0 + 0.008 * np.sin(2.0 * np.pi * 5.2 * pt) * np.minimum(1.0, pt / 0.8)
                phase = 2.0 * np.pi * np.cumsum(f_lead * vib) / SAMPLE_RATE
                brass = (
                    0.55 * signal.sawtooth(phase, width=0.45)
                    + 0.45 * np.sin(phase)
                    + 0.18 * np.sin(phase * 2.0)
                ) * env * 0.12
                layer_l[p0:p1] += brass * 0.85
                layer_r[p0:p1] += brass * 0.75
            # Subtle filtered analog rain/tape texture
            rain = rng.standard_normal(n).astype(np.float32)
            sos_rain = signal.butter(2, [900.0, 3200.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
            rain_f = signal.sosfilt(sos_rain, rain).astype(np.float32) * 0.012
            layer_l += rain_f
            layer_r += np.roll(rain_f, 95)
            layer_l, layer_r = self._apply_stereo_space_echo(layer_l, layer_r, delay_s=0.50, feedback=0.45)

        elif resolved_style == "VOID_HORROR":
            # Event Horizon / 18+ Grimdark: deep bowed metal overtones + reverse swells + lonely sonar
            # Dissonant slow bowed-hull drone (tritone + minor 2nd beating)
            f_base = scale[0] * 1.5
            bow_l = (
                np.sin(2.0 * np.pi * f_base * t + 2.2 * np.sin(2.0 * np.pi * (f_base * 1.414) * t))
                * (0.5 - 0.5 * np.cos(2.0 * np.pi * 0.125 * t))
                * 0.08
            )
            bow_r = (
                np.sin(2.0 * np.pi * (f_base * 1.012) * t + 2.4 * np.sin(2.0 * np.pi * (f_base * 1.42) * t))
                * (0.5 - 0.5 * np.cos(2.0 * np.pi * 0.125 * t + 0.6))
                * 0.08
            )
            layer_l += bow_l
            layer_r += bow_r
            # 2-3 eerie distant hull pings with long echo
            for k in range(3):
                p0 = int(rng.uniform(0.10, 0.82) * n)
                plen = min(n - p0, int(1.8 * SAMPLE_RATE))
                pt = np.arange(plen, dtype=np.float32) / SAMPLE_RATE
                pf = scale[int(rng.integers(0, len(scale)))] * float(rng.choice([6.0, 8.0]))
                ping = np.sin(2.0 * np.pi * pf * pt) * np.exp(-2.4 * pt) * 0.09
                pan_l = float(rng.uniform(0.25, 0.95))
                layer_l[p0 : p0 + plen] += ping * pan_l
                layer_r[p0 : p0 + plen] += ping * (1.15 - pan_l)
            layer_l, layer_r = self._apply_stereo_space_echo(layer_l, layer_r, delay_s=0.62, feedback=0.48)

        elif resolved_style == "WARP_DRIVE":
            # Mass Effect / Action Synth: 64-step driving arpeggiator + electronic punch kick + crisp hi-hat groove
            steps = 64
            step_len = n // steps
            arp_seq = [scale[i % len(scale)] * (2.0 if i % 3 != 0 else 4.0) for i in rng.integers(0, len(scale), size=8)]
            kick_pattern = (0, 4, 8, 12) if rng.random() > 0.35 else (0, 3, 6, 10, 12)
            for step in range(steps):
                p0 = step * step_len
                p1 = min(n, p0 + step_len)
                st_t = np.arange(p1 - p0, dtype=np.float32) / SAMPLE_RATE
                # Driving 16th arp
                f = arp_seq[step % len(arp_seq)]
                arp = (0.5 * signal.sawtooth(2.0 * np.pi * f * st_t, width=0.3) + 0.5 * np.sin(2.0 * np.pi * f * st_t))
                arp *= np.exp(-11.0 * st_t) * (0.17 if step % 4 == 0 else 0.11)
                pan = 0.80 if step % 2 == 0 else 0.35
                layer_l[p0:p1] += arp * pan
                layer_r[p0:p1] += arp * (1.15 - pan)
                # Electronic kick drum on beat
                if (step % 16) in kick_pattern:
                    k_f = 135.0 * np.exp(-22.0 * st_t) + 46.0
                    k_ph = 2.0 * np.pi * np.cumsum(k_f) / SAMPLE_RATE
                    kick = np.sin(k_ph) * np.exp(-14.0 * st_t) * 0.28
                    layer_l[p0:p1] += kick
                    layer_r[p0:p1] += kick
                # Crisp off-beat hi-hat tick
                if step % 2 == 1:
                    hat = rng.standard_normal(p1 - p0).astype(np.float32) * np.exp(-45.0 * st_t) * 0.045
                    layer_l[p0:p1] += hat * 0.7
                    layer_r[p0:p1] += hat * 0.9
            layer_l, layer_r = self._apply_stereo_space_echo(layer_l, layer_r, delay_s=0.25, feedback=0.26)

        elif resolved_style == "SOLAR_CHORAL":
            # Interstellar style: sparkling ascending/descending harp/piano arpeggio over organ-choral chords
            steps = 32
            step_len = n // steps
            asc = rng.random() > 0.45
            ordered = list(range(len(scale))) if asc else list(reversed(range(len(scale))))
            for step in range(steps):
                if rng.random() < 0.12:
                    continue
                p0 = step * step_len
                p1 = min(n, p0 + step_len)
                st_t = np.arange(p1 - p0, dtype=np.float32) / SAMPLE_RATE
                idx_tone = ordered[step % len(ordered)]
                f = scale[idx_tone] * (4.0 if (step // len(ordered)) % 2 == 0 else 8.0)
                harp = (
                    0.75 * np.sin(2.0 * np.pi * f * st_t)
                    + 0.25 * np.sin(2.0 * np.pi * (f * 2.0) * st_t) * np.exp(-6.0 * st_t)
                ) * np.exp(-4.5 * st_t) * (1.0 - np.exp(-180.0 * st_t)) * 0.11
                pan_pos = 0.25 + 0.55 * (idx_tone / max(1, len(scale) - 1))
                layer_l[p0:p1] += harp * (1.0 - pan_pos * 0.6)
                layer_r[p0:p1] += harp * (0.4 + pan_pos * 0.6)
            layer_l, layer_r = self._apply_stereo_space_echo(layer_l, layer_r, delay_s=0.375, feedback=0.42)

        else:
            # DEEP_SPACE: Sparse crystal chimes + harmonic shimmer + space echo
            chimes = int(rng.choice([8, 12]))
            chime_len = n // chimes
            for c_idx in range(chimes):
                if rng.random() < 0.20:
                    continue
                p0 = c_idx * chime_len
                p1 = min(n, p0 + chime_len)
                ct = np.arange(p1 - p0, dtype=np.float32) / SAMPLE_RATE
                f = scale[int(rng.integers(0, len(scale)))] * float(rng.choice([4.0, 6.0]))
                crystal = (
                    0.8 * np.sin(2.0 * np.pi * f * ct)
                    + 0.2 * np.sin(2.0 * np.pi * (f * 2.0) * ct)
                ) * np.exp(-2.1 * ct) * (1.0 - np.exp(-120.0 * ct)) * 0.095
                layer_l[p0:p1] += crystal * (0.9 if c_idx % 2 == 0 else 0.4)
                layer_r[p0:p1] += crystal * (0.4 if c_idx % 2 == 0 else 0.9)
            layer_l, layer_r = self._apply_stereo_space_echo(layer_l, layer_r, delay_s=0.50, feedback=0.44)

        # Warm style-tailored low-pass filter with randomized cutoff per phrase
        bright_styles = ("SYNTH_PULSE", "ORBITAL_DRIFT", "WARP_DRIVE", "SOLAR_CHORAL", "CYBER_NOIR")
        base_cutoff = 2350.0 if resolved_style in bright_styles else 1350.0
        cutoff = float(np.clip(base_cutoff + rng.uniform(-320.0, 520.0), 850.0, 3400.0))
        sos_lp = signal.butter(3, cutoff, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        left = np.tanh(signal.sosfilt(sos_lp, pad_l + layer_l).astype(np.float32) * 1.15) * 0.80
        right = np.tanh(signal.sosfilt(sos_lp, pad_r + layer_r).astype(np.float32) * 1.15) * 0.80

        # Gentle cosine phrase-edge fades so consecutive queued generative segments glide seamlessly
        fade = int(0.22 * SAMPLE_RATE)
        ramp_in = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32))
        ramp_out = ramp_in[::-1]
        left[:fade] *= ramp_in
        right[:fade] *= ramp_in
        left[-fade:] *= ramp_out
        right[-fade:] *= ramp_out

        return np.column_stack((left, right)).astype(np.float32)

    # ------------------------------------------------------------------
    # Channel 1: Ambient Loop
    # ------------------------------------------------------------------

    def _start_ambient_loop(self) -> None:
        if not self._initialized or self._ch_ambient is None:
            return
        wav_path = self.base_dir / "assets" / "reactor_hum.wav"
        if wav_path.exists():
            try:
                self._ambient_sound = pygame.mixer.Sound(str(wav_path))
            except Exception:
                self._ambient_sound = self._make_sound(self._synth_reactor_hum())
        else:
            self._ambient_sound = self._make_sound(self._synth_reactor_hum())

        self._ch_ambient.set_volume(self._reactor_volume)
        self._ch_ambient.play(self._ambient_sound, loops=-1)

    def set_reactor_volume(self, volume: float) -> None:
        """Set master reactor loop volume in [0.0, 1.0]."""
        with self._lock:
            self._reactor_volume = max(0.0, min(1.0, float(volume)))
            if self._initialized and self._ch_ambient is not None:
                self._ch_ambient.set_volume(self._reactor_volume * self._current_duck_factor)

    # ------------------------------------------------------------------
    # Channel 4 & 5: Continuous Generative Sci-Fi Background Music
    # ------------------------------------------------------------------

    def _pick_next_music_style(self, force_different: bool = False) -> str:
        """Choose the next musical style respecting user selection and live alert mood."""
        if self._music_style != "AUTO":
            return self._music_style
        alert = self._alert_level.upper()
        if alert == "RED":
            weighted = (
                "WARP_DRIVE", "WARP_DRIVE", "TENSION_DRONE", "TENSION_DRONE",
                "VOID_HORROR", "VOID_HORROR", "SYNTH_PULSE",
            )
        elif alert == "YELLOW":
            weighted = (
                "SYNTH_PULSE", "SYNTH_PULSE", "CYBER_NOIR", "CYBER_NOIR",
                "ORBITAL_DRIFT", "WARP_DRIVE", "VOID_HORROR", "DEEP_SPACE",
            )
        else:
            weighted = (
                "DEEP_SPACE", "ORBITAL_DRIFT", "SOLAR_CHORAL", "SOLAR_CHORAL",
                "CYBER_NOIR", "CYBER_NOIR", "SYNTH_PULSE",
            )

        if force_different:
            alts = [s for s in weighted if s != self._active_auto_mood]
            if alts:
                return alts[secrets.randbelow(len(alts))]
        return weighted[secrets.randbelow(len(weighted))]

    def _next_music_segment(
        self,
        *,
        seed: int | None = None,
        force_different_style: bool = False,
        force_modulate: bool = False,
    ) -> tuple[pygame.mixer.Sound, str, int]:
        """Synthesize a fresh 16s generative variation with harmonic continuity across 10 scales."""
        seg_seed = secrets.randbelow(1_000_000_000) if seed is None else int(seed)
        seg_style = self._pick_next_music_style(force_different=force_different_style)
        # Keep the same harmonic scale ~55% of the time for smooth flow, or modulate across all 10 scales
        if force_modulate or secrets.randbelow(100) < 45:
            next_scale = (self._music_scale_idx + 1 + secrets.randbelow(9)) % 10
        else:
            next_scale = self._music_scale_idx
        self._music_scale_idx = next_scale
        self._music_seed = seg_seed
        self._active_auto_mood = seg_style
        self._music_generation_count += 1
        pcm = self._synth_ambient_music(
            seed=seg_seed,
            duration=16.0,
            style=seg_style,
            scale_idx=next_scale,
        )
        return self._make_sound(pcm), seg_style, seg_seed

    def _start_music_loop(self) -> None:
        if not self._initialized or not self._music_channels:
            return
        first_snd, _, _ = self._next_music_segment(seed=self._music_seed, force_modulate=False)
        next_snd, _, _ = self._next_music_segment(force_modulate=False)
        with self._lock:
            self._active_music_idx = 0
            self._music_xfade = 1.0
            self._music_sound = first_snd
            self._music_queued_sound = next_snd
            ch = self._music_channels[0]
            ch.set_volume(self._music_volume * self._current_duck_factor)
            ch.play(first_snd, loops=0)
            ch.queue(next_snd)

    def _music_stream_worker(self) -> None:
        """Continuously generate & queue fresh 16s variations so music evolves endlessly."""
        while not self._stop_event.is_set():
            if self._initialized and self._music_channels:
                try:
                    with self._lock:
                        epoch = self._music_epoch
                        active_ch = self._music_channels[self._active_music_idx]
                        needs_queue = active_ch.get_queue() is None
                        not_playing = not active_ch.get_busy()

                    if needs_queue or not_playing:
                        new_snd, seg_style, seg_seed = self._next_music_segment()
                        with self._lock:
                            # Skip queueing if regenerate_music() started a newer crossfade while we synthesized
                            if self._music_epoch != epoch or not self._initialized:
                                continue
                            active_ch = self._music_channels[self._active_music_idx]
                            if not active_ch.get_busy():
                                self._music_sound = new_snd
                                active_ch.set_volume(self._music_volume * self._current_duck_factor)
                                active_ch.play(new_snd, loops=0)
                            elif active_ch.get_queue() is None:
                                self._music_sound = self._music_queued_sound or self._music_sound
                                self._music_queued_sound = new_snd
                                active_ch.queue(new_snd)
                            logger.debug(
                                "Queued generative music phrase #%d (%s, seed=%d)",
                                self._music_generation_count,
                                seg_style,
                                seg_seed,
                            )
                except pygame.error:
                    break
                except Exception as exc:
                    logger.debug("Music stream worker skipped cycle: %s", exc)
            self._stop_event.wait(0.45)

    def regenerate_music(self, seed: int | None = None, style: str | None = None) -> None:
        """Generate a fresh generative phrase and smoothly crossfade (~1.2s) onto the alternate deck."""
        if style is not None:
            self._music_style = style.upper().strip()
        if not self._initialized or not self._music_channels:
            return
        new_snd, _, _ = self._next_music_segment(
            seed=seed,
            force_different_style=(self._music_style == "AUTO" and seed is None),
            force_modulate=True,
        )
        follow_snd, _, _ = self._next_music_segment(force_modulate=False)
        with self._lock:
            self._music_epoch += 1
            old_idx = self._active_music_idx
            new_idx = 1 - old_idx
            self._active_music_idx = new_idx
            self._music_xfade = 0.0
            self._music_prev_sound = self._music_sound
            self._music_sound = new_snd
            self._music_queued_sound = follow_snd

            new_ch = self._music_channels[new_idx]
            new_ch.stop()
            new_ch.set_volume(0.0)
            new_ch.play(new_snd, loops=0)
            new_ch.queue(follow_snd)

    def adapt_music_to_alert(self, alert_level: str) -> None:
        """When music style is AUTO, adapt soundtrack mood dynamically with smooth crossfade on alert change."""
        lvl = alert_level.upper().strip()
        if lvl not in ("GREEN", "YELLOW", "RED"):
            return
        prev = self._alert_level
        self._alert_level = lvl
        if self._music_style != "AUTO":
            return
        if lvl != prev:
            self.regenerate_music()

    def set_music_volume(self, volume: float) -> None:
        """Set master generative music volume in [0.0, 1.0]."""
        with self._lock:
            self._music_volume = max(0.0, min(1.0, float(volume)))
            self._apply_music_deck_volumes_locked()

    def _apply_music_deck_volumes_locked(self) -> None:
        """Apply master volume, voice ducking, and equal-power crossfade across both music decks."""
        if not self._initialized or len(self._music_channels) < 2:
            return
        base_vol = self._music_volume * self._current_duck_factor
        active_ch = self._music_channels[self._active_music_idx]
        other_ch = self._music_channels[1 - self._active_music_idx]
        xf = max(0.0, min(1.0, self._music_xfade))
        if xf >= 1.0:
            active_ch.set_volume(base_vol)
            if other_ch.get_busy():
                other_ch.stop()
            self._music_prev_sound = None
        else:
            gain_in = float(np.sin(xf * (np.pi * 0.5)))
            gain_out = float(np.cos(xf * (np.pi * 0.5)))
            active_ch.set_volume(base_vol * gain_in)
            other_ch.set_volume(base_vol * gain_out)

    def set_sfx_volume(self, volume: float) -> None:
        """Set master SFX / AudioFX volume multiplier in [0.0, 1.0]."""
        with self._lock:
            self._sfx_volume = max(0.0, min(1.0, float(volume)))

    def set_voice_volume(self, volume: float) -> None:
        """Set master voice playback volume in [0.0, 1.0]."""
        with self._lock:
            self._voice_volume = max(0.0, min(1.0, float(volume)))
            if self._initialized and self._ch_voice is not None and self._ch_voice.get_busy():
                self._ch_voice.set_volume(self._voice_volume)

    # ------------------------------------------------------------------
    # Channel 2: SFX
    # ------------------------------------------------------------------

    def play_sfx(self, name: str, volume: float = 0.65) -> None:
        if not self._initialized or self._ch_sfx is None:
            return
        snd = self._sfx_cache.get(name)
        if snd is None:
            return
        effective = max(0.0, min(1.0, float(volume) * self._sfx_volume))
        snd.set_volume(effective)
        self._ch_sfx.play(snd)

    # ------------------------------------------------------------------
    # Channel 3: Voice + Speaker DSP + Auto-Ducking
    # ------------------------------------------------------------------

    def apply_speaker_dsp(
        self,
        samples: np.ndarray,
        sample_rate: int,
        speaker: str,
        dsp_profile: str = "AUTO",
    ) -> np.ndarray:
        """Resample to mixer rate and apply speaker-dependent real-time DSP."""
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)

        if arr.size == 0:
            return np.zeros((int(0.1 * SAMPLE_RATE), 2), dtype=np.float32)

        if sample_rate != SAMPLE_RATE and sample_rate > 0:
            new_len = max(1, int(round(len(arr) * (SAMPLE_RATE / float(sample_rate)))))
            x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
            x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
            arr = np.interp(x_new, x_old, arr).astype(np.float32)

        # Apply subtle natural vocal character nuance per bridge role so shared voices
        # (e.g. 2 German Kokoro models across 4 roles) sound like 4 distinct individuals!
        role = speaker.upper().strip()
        prof_up = dsp_profile.upper().strip()
        if prof_up not in ("DEEP_HELM", "CLEAN"):
            pitch_map = {
                "AI": 1.00,
                "ENGINEERING": 0.955,  # slightly deeper / warmer chest resonance
                "NAV": 1.045,          # slightly brighter / brisk bridge tone
                "COMMS": 0.975,        # distinct external radio timbre
            }
            pf = pitch_map.get(role, 1.0)
            if abs(pf - 1.0) > 1e-3 and arr.size > 64:
                pitched_len = max(1, int(round(len(arr) / pf)))
                xp_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
                xp_new = np.linspace(0.0, 1.0, pitched_len, endpoint=False)
                arr = np.interp(xp_new, xp_old, arr).astype(np.float32)

        peak = float(np.max(np.abs(arr)))
        if peak > 1e-5:
            arr = arr / peak * 0.82

        # Apply subtle spatial stereo panning per bridge station
        stereo = self._apply_spatial_pan(
            self._apply_profile_dsp(arr, role, dsp_profile), role
        )
        return stereo

    def _apply_spatial_pan(self, stereo: np.ndarray, speaker: str) -> np.ndarray:
        """Apply subtle bridge-station stereo panning (NAV left, AI center, ENG right)."""
        role = speaker.upper().strip()
        if role == "NAV":
            gain_l, gain_r = 1.00, 0.72
        elif role == "ENGINEERING":
            gain_l, gain_r = 0.72, 1.00
        else:
            gain_l, gain_r = 1.00, 1.00
        out = stereo.copy()
        out[:, 0] *= gain_l
        out[:, 1] *= gain_r
        return out

    def _apply_profile_dsp(self, arr: np.ndarray, role: str, dsp_profile: str) -> np.ndarray:
        profile = dsp_profile.upper().strip()
        if profile == "AUTO" or profile not in VOICE_DSP_PROFILES:
            profile = {
                "AI": "LCARS_COMPUTER",
                "ENGINEERING": "COMM_BADGE",
                "NAV": "BRIDGE_DIRECT",
            }.get(role, "CLEAN")

        if profile == "LCARS_COMPUTER":
            # Clean, warm Starfleet-style ship computer: LCARS chime + subtle airy bridge presence
            n = len(arr)
            d1 = int(0.014 * SAMPLE_RATE)
            d2 = int(0.024 * SAMPLE_RATE)
            left = arr.copy()
            right = arr.copy()
            if n > d1:
                left[d1:] += 0.10 * arr[:-d1]
            if n > d2:
                right[d2:] += 0.10 * arr[:-d2]
            chime = self._synth_ai_chime()
            gap = np.zeros(int(0.045 * SAMPLE_RATE), dtype=np.float32)
            intro_mono = np.concatenate((chime, gap))
            intro = np.column_stack((intro_mono, intro_mono))
            body = np.column_stack((left * 0.92, right * 0.92))
            return np.vstack((intro, body)).astype(np.float32)

        if profile == "COMM_BADGE":
            # Clean, warm engineering/intercom channel + comm-badge chirp (no harsh distortion)
            sos = signal.butter(3, [220.0, 4800.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
            clean_comm = signal.sosfilt(sos, arr).astype(np.float32)
            pk = float(np.max(np.abs(clean_comm)))
            if pk > 1e-5:
                clean_comm = clean_comm / pk * 0.82
            chirp = self._synth_bridge_bleep()
            gap = np.zeros(int(0.04 * SAMPLE_RATE), dtype=np.float32)
            combined = np.concatenate((chirp, gap, clean_comm))
            return np.column_stack((combined, combined)).astype(np.float32)

        if profile == "BRIDGE_DIRECT":
            # Natural human bridge-deck acoustics (subtle early reflection)
            n = len(arr)
            d1 = int(0.017 * SAMPLE_RATE)
            d2 = int(0.029 * SAMPLE_RATE)
            left = arr.copy()
            right = arr.copy()
            if n > d1:
                left[d1:] += 0.08 * arr[:-d1]
            if n > d2:
                right[d2:] += 0.07 * arr[:-d2]
            return np.column_stack((left * 0.94, right * 0.94)).astype(np.float32)

        if profile == "ROBOT":
            # Metallic ring modulation + short comb filter + subtle bit-quantization
            n = len(arr)
            t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
            carrier = 0.65 * np.sin(2.0 * np.pi * 54.0 * t) + 0.35 * np.sin(2.0 * np.pi * 108.0 * t)
            ring = arr * (0.45 + 0.55 * carrier)

            comb = ring.copy()
            delay = int(0.011 * SAMPLE_RATE)  # 11ms metallic resonance
            if n > delay:
                comb[delay:] += 0.42 * ring[:-delay]
            if n > delay * 2:
                comb[delay * 2 :] += 0.22 * ring[: -delay * 2]

            levels = 48.0
            crushed = np.round(comb * levels) / levels
            sos = signal.butter(3, [240.0, 4800.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
            out = signal.sosfilt(sos, crushed).astype(np.float32)
            out = np.tanh(out * 1.4).astype(np.float32) * 0.90
            return np.column_stack((out, np.roll(out, 18))).astype(np.float32)

        if profile == "RADIO":
            sos = signal.butter(4, [300.0, 3200.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
            filtered = signal.sosfilt(sos, arr).astype(np.float32)
            saturated = np.tanh(filtered * 1.85).astype(np.float32) * 0.85

            rng = np.random.default_rng(len(arr) % 997)
            static = rng.standard_normal(len(saturated)).astype(np.float32)
            static = signal.sosfilt(sos, static).astype(np.float32) * 0.018
            body = saturated + static

            click = self._synth_radio_click() * 0.75
            gap = np.zeros(int(0.045 * SAMPLE_RATE), dtype=np.float32)
            combined = np.concatenate((click, gap, body, gap, click))
            return np.column_stack((combined, combined)).astype(np.float32)

        if profile == "DEEP_HELM":
            # Slight pitch/formant drop (0.86x) + warm intercom bandpass + radio click
            stretched_len = max(1, int(round(len(arr) / 0.86)))
            x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
            x_new = np.linspace(0.0, 1.0, stretched_len, endpoint=False)
            deep = np.interp(x_new, x_old, arr).astype(np.float32)
            sos = signal.butter(3, [140.0, 3000.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
            deep = np.tanh(signal.sosfilt(sos, deep) * 1.5).astype(np.float32) * 0.88
            click = self._synth_radio_click() * 0.55
            gap = np.zeros(int(0.03 * SAMPLE_RATE), dtype=np.float32)
            combined = np.concatenate((click, gap, deep))
            return np.column_stack((combined, combined)).astype(np.float32)

        if profile == "ALIEN_ECHO":
            n = len(arr)
            t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
            mod = 0.78 + 0.22 * np.sin(2.0 * np.pi * 6.5 * t)
            base = arr * mod
            d1 = int(0.068 * SAMPLE_RATE)
            d2 = int(0.132 * SAMPLE_RATE)
            left = base.copy()
            right = base.copy()
            if n > d1:
                left[d1:] += 0.35 * base[:-d1]
            if n > d2:
                right[d2:] += 0.30 * base[:-d2]
            return np.column_stack((left * 0.82, right * 0.82)).astype(np.float32)

        # CLEAN (dry, direct bridge sound)
        return np.column_stack((arr, arr)).astype(np.float32)

    def play_voice_pcm(
        self,
        samples: np.ndarray,
        sample_rate: int,
        speaker: str,
        dsp_profile: str = "AUTO",
    ) -> None:
        """Process voice audio through speaker DSP, compute RMS envelope, and play on Channel 3."""
        if not self._initialized or self._ch_voice is None:
            return
        processed = self.apply_speaker_dsp(samples, sample_rate, speaker, dsp_profile=dsp_profile)
        # Build 30 Hz RMS envelope for live oscilloscope sync
        mono = np.mean(processed, axis=1)
        hop = max(1, int(SAMPLE_RATE / 30))
        env = [
            min(1.0, float(np.sqrt(np.mean(mono[i : i + hop] ** 2))) * 3.2)
            for i in range(0, len(mono), hop)
        ]
        snd = self._make_sound(processed)
        with self._lock:
            self._voice_envelope = env
            self._voice_start_time = time.monotonic()
            self._target_duck_factor = 0.35
        snd.set_volume(self._voice_volume)
        self._ch_voice.play(snd)

    def get_voice_amplitude(self) -> float:
        """Return live normalized voice amplitude [0.0..1.0] for oscilloscope animation."""
        if not self.is_voice_playing():
            return 0.0
        with self._lock:
            if not self._voice_envelope:
                return 0.35
            elapsed = max(0.0, time.monotonic() - self._voice_start_time)
            idx = int(elapsed * 30.0)
            if 0 <= idx < len(self._voice_envelope):
                return self._voice_envelope[idx]
        return 0.0

    def play_voice_wav_file(self, wav_path: Path, speaker: str) -> bool:
        """Load a WAV file from disk, apply DSP, and play on Channel 3."""
        if not wav_path.exists():
            return False
        try:
            with wave.open(str(wav_path), "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                rate = wf.getframerate()
                frames = wf.readframes(wf.getnframes())

            if sampwidth == 2:
                data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 1:
                data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0

            if n_channels > 1:
                data = data.reshape(-1, n_channels).mean(axis=1)

            self.play_voice_pcm(data, rate, speaker)
            return True
        except Exception as exc:
            logger.warning("Failed to load WAV %s: %s", wav_path, exc)
            return False

    def is_voice_playing(self) -> bool:
        if not self._initialized or self._ch_voice is None:
            return False
        return bool(self._ch_voice.get_busy())

    def stop_voice(self) -> None:
        if self._initialized and self._ch_voice is not None:
            self._ch_voice.stop()
        with self._lock:
            self._target_duck_factor = 1.0

    def _ducking_worker(self) -> None:
        """Smoothly duck ambient/music during voice playback and drive equal-power music crossfades."""
        while not self._stop_event.is_set():
            if self._initialized and self._ch_ambient is not None and self._ch_voice is not None:
                try:
                    voice_busy = self._ch_voice.get_busy()
                    with self._lock:
                        self._target_duck_factor = 0.35 if voice_busy else 1.0
                        alpha = 0.25 if voice_busy else 0.12
                        self._current_duck_factor += (
                            self._target_duck_factor - self._current_duck_factor
                        ) * alpha
                        if self._music_xfade < 1.0:
                            # ~1.2s smooth equal-power crossfade (0.03s * 40 steps)
                            self._music_xfade = min(1.0, self._music_xfade + 0.025)
                        self._ch_ambient.set_volume(self._reactor_volume * self._current_duck_factor)
                        self._apply_music_deck_volumes_locked()
                except pygame.error:
                    break
            time.sleep(0.03)

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._duck_thread and self._duck_thread.is_alive():
            self._duck_thread.join(timeout=0.5)
        if self._music_thread and self._music_thread.is_alive():
            self._music_thread.join(timeout=0.8)
        if self._initialized:
            try:
                pygame.mixer.stop()
                pygame.mixer.quit()
            except Exception:
                pass
            self._initialized = False
