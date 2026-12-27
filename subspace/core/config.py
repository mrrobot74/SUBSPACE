"""
SUBSPACE — Portable Persistent Configuration Manager (subspace_config.json).

Stores and restores all user settings across sessions:
  - Audio mixer levels & music style
  - Crew voice assignments & Sci-Fi DSP profiles
  - Whisper STT model selection
  - llama.cpp server URL
  - Gameplay & Pre-Flight preferences (auto_story, language, ship class, sector)

Author: mr.robot (mr.robotic@googlemail.com)
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("subspace.config")

DEFAULT_CONFIG: dict[str, Any] = {
    "audio": {
        "reactor_volume": 0.33,
        "music_volume": 0.45,
        "sfx_volume": 0.50,
        "voice_volume": 0.95,
        "music_style": "AUTO",
    },
    "voices": {
        "assignments": {},
        "dsp_profiles": {
            "AI": "LCARS_COMPUTER",
            "ENGINEERING": "COMM_BADGE",
            "NAV": "BRIDGE_DIRECT",
        },
    },
    "stt": {
        "whisper_model": "large-v3-turbo",
    },
    "llm": {
        "server_url": "http://127.0.0.1:8080",
        "model_path": "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.i1-Q4_K_M.gguf",
        "context_size": 16384,
        "thinking_mode": "HYBRID",
        "thinking_budget": 512,
        "history_turns": 7,
        "temperature": 0.75,
        "top_p": 0.92,
        "repeat_penalty": 1.08,
        "repeat_last_n": 256,
        "presence_penalty": 0.15,
        "frequency_penalty": 0.05,
    },
    "gameplay": {
        "auto_story": True,
        "auto_story_seconds": 6,
        "mature_mode": True,
        "auto_crew_voices": True,
        "last_language": "DE",
        "last_ship_class": "horizon",
        "last_sector": "kepler_nebula",
        "last_ship_name": "",
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


class ConfigManager:
    """Loads and persists all SUBSPACE settings in ./subspace_config.json."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or Path(__file__).resolve().parent.parent
        self.config_path = self.base_dir / "subspace_config.json"
        self.data: dict[str, Any] = copy.deepcopy(DEFAULT_CONFIG)
        self.load()

    def load(self) -> dict[str, Any]:
        if not self.config_path.exists():
            self.data = copy.deepcopy(DEFAULT_CONFIG)
            return self.data
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self.data = _deep_merge(DEFAULT_CONFIG, raw)
        except Exception as exc:
            logger.warning("Failed to load %s (%s); using defaults.", self.config_path, exc)
            self.data = copy.deepcopy(DEFAULT_CONFIG)
        return self.data

    def save(self) -> bool:
        try:
            tmp_path = self.config_path.with_suffix(".json.tmp")
            tmp_path.write_text(
                json.dumps(self.data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(self.config_path)
            return True
        except Exception as exc:
            logger.warning("Failed to save %s: %s", self.config_path, exc)
            return False

    def section(self, name: str) -> dict[str, Any]:
        sec = self.data.setdefault(name, {})
        if not isinstance(sec, dict):
            sec = {}
            self.data[name] = sec
        return sec
