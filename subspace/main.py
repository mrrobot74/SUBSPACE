"""
SUBSPACE — Tactical Bridge Simulator & Procedural Crew Audio Drama.

Entry point that loads the QSS theme, initializes the SoundEngine, LLMClient,
TTSPipeline, presents the Pre-Flight configuration dialog, and launches the
main Tactical Bridge Terminal.

Author: mr.robot (mr.robotic@googlemail.com)
"""

from __future__ import annotations

import logging
from pathlib import Path
import sys
import threading

from PySide6.QtWidgets import QApplication, QDialog

from audio.sound_engine import SoundEngine
from core.config import ConfigManager
from core.llm_client import LLMClient
from core.stt_whisper import WhisperSTT
from core.tts_pipeline import TTSPipeline
from ui.bridge_window import BridgeWindow, PreFlightDialog


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _resolve_base_dir() -> Path:
    """Resolve portable application root (works both from source and frozen EXE)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def main() -> int:
    _configure_logging()
    base_dir = _resolve_base_dir()

    app = QApplication(sys.argv)
    app.setApplicationName("SUBSPACE")
    app.setOrganizationName("mr.robot")

    qss_path = base_dir / "ui" / "styles.qss"
    if qss_path.exists():
        app.setStyleSheet(qss_path.read_text(encoding="utf-8"))

    config = ConfigManager(base_dir=base_dir)
    audio_cfg = config.section("audio")
    llm_cfg = config.section("llm")
    voice_cfg = config.section("voices")
    stt_cfg = config.section("stt")

    sound_engine = SoundEngine(base_dir=base_dir)
    sound_engine.set_reactor_volume(float(audio_cfg.get("reactor_volume", 0.33)))
    sound_engine.set_music_volume(float(audio_cfg.get("music_volume", 0.45)))
    sound_engine.set_sfx_volume(float(audio_cfg.get("sfx_volume", 0.50)))
    sound_engine.set_voice_volume(float(audio_cfg.get("voice_volume", 0.95)))
    if str(audio_cfg.get("music_style", "AUTO")) != sound_engine._music_style:
        sound_engine.regenerate_music(style=str(audio_cfg.get("music_style", "AUTO")))

    llm_client = LLMClient(
        base_dir=base_dir,
        base_url=str(llm_cfg.get("server_url", "")),
        context_size=int(llm_cfg.get("context_size", 16384)),
        thinking_mode=str(llm_cfg.get("thinking_mode", "HYBRID")),
        thinking_budget=int(llm_cfg.get("thinking_budget", 512)),
        history_turns=int(llm_cfg.get("history_turns", 7)),
        temperature=float(llm_cfg.get("temperature", 0.75)),
        top_p=float(llm_cfg.get("top_p", 0.92)),
        repeat_penalty=float(llm_cfg.get("repeat_penalty", 1.08)),
        repeat_last_n=int(llm_cfg.get("repeat_last_n", 256)),
        presence_penalty=float(llm_cfg.get("presence_penalty", 0.15)),
        frequency_penalty=float(llm_cfg.get("frequency_penalty", 0.05)),
    )
    preferred_model = llm_client.resolve_model_path(llm_cfg.get("model_path"))
    # Initialize llama.cpp in background so PreFlightDialog appears immediately
    threading.Thread(
        target=llm_client.initialize_backend,
        kwargs={"preferred_model": preferred_model},
        name="SubspaceLLMInit",
        daemon=True,
    ).start()

    tts_pipeline = TTSPipeline(sound_engine=sound_engine, base_dir=base_dir)
    has_hq_local = any(
        o.backend in ("KOKORO-ONNX", "PIPER-TTS") for o in tts_pipeline.list_available_voices()
    )
    for role, vid in (voice_cfg.get("assignments") or {}).items():
        if vid:
            vid_s = str(vid)
            # Upgrade legacy Windows OneCore/SAPI5 config entries automatically when HQ Kokoro/Piper is installed
            if has_hq_local and vid_s.startswith(("onecore:", "sapi5:")):
                continue
            tts_pipeline.set_role_voice(role, vid_s)
    for role, pid in (voice_cfg.get("dsp_profiles") or {}).items():
        if pid:
            tts_pipeline.set_role_dsp_profile(role, str(pid))

    stt_engine = WhisperSTT(base_dir=base_dir)
    stt_engine.set_model(str(stt_cfg.get("whisper_model", "large-v3-turbo")))

    preflight = PreFlightDialog(
        llm_client=llm_client,
        tts_pipeline=tts_pipeline,
        stt_engine=stt_engine,
        config=config,
    )
    if preflight.exec() != QDialog.DialogCode.Accepted:
        config.save()
        stt_engine.shutdown()
        sound_engine.shutdown()
        llm_client.shutdown()
        return 0

    ship_state = preflight.build_ship_state()
    window = BridgeWindow(
        ship_state=ship_state,
        llm_client=llm_client,
        sound_engine=sound_engine,
        tts_pipeline=tts_pipeline,
        stt_engine=stt_engine,
        config=config,
        resume_payload=preflight.loaded_autosave,
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
