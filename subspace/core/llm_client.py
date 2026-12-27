"""
SUBSPACE — Local llama.cpp Server Manager & Dynamic Narrative Client.

Connects to a running llama.cpp `llama-server` instance (default
`http://127.0.0.1:8080`, or custom URL) or automatically launches
`./bin/llama-server.exe` with GPU offloading (`-ngl 99`) when a `.gguf`
model is present in `./models/`. Falls back cleanly to a ship-class-aware
procedural narrative engine only when no live server is reachable.

Author: mr.robot (mr.robotic@googlemail.com)
"""

from __future__ import annotations

import atexit
import copy
import difflib
import json
import logging
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import sys
import threading
import time
from typing import Any

import httpx

from core.ship_state import ShipState

logger = logging.getLogger("subspace.llm")

RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "subspace_turn",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "log_summary",
                "state_delta",
                "dialog",
                "choices",
                "memory_fact",
                "act_title",
                "act_objective",
            ],
            "properties": {
                "log_summary": {"type": "string"},
                "memory_fact": {"type": "string"},
                "act_title": {"type": "string"},
                "act_objective": {"type": "string"},
                "state_delta": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["hull", "energy", "fuel", "alert_level"],
                    "properties": {
                        "hull": {"type": "integer"},
                        "energy": {"type": "integer"},
                        "fuel": {"type": "integer"},
                        "alert_level": {
                            "type": "string",
                            "enum": ["GREEN", "YELLOW", "RED"],
                        },
                    },
                },
                "dialog": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 4,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["speaker", "text"],
                        "properties": {
                            "speaker": {
                                "type": "string",
                                "enum": ["AI", "ENGINEERING", "NAV", "COMMS"],
                            },
                            "text": {"type": "string"},
                        },
                    },
                },
                "choices": {
                    "type": "array",
                    "minItems": 3,
                    "maxItems": 3,
                    "items": {"type": "string"},
                },
            },
        },
    },
}


AI_COMPUTER_JSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "subspace_ai_computer",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["answer", "log_summary", "state_delta"],
            "properties": {
                "answer": {"type": "string"},
                "log_summary": {"type": "string"},
                "state_delta": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["hull", "energy", "fuel", "alert_level"],
                    "properties": {
                        "hull": {"type": "integer"},
                        "energy": {"type": "integer"},
                        "fuel": {"type": "integer"},
                        "alert_level": {
                            "type": "string",
                            "enum": ["GREEN", "YELLOW", "RED"],
                        },
                    },
                },
            },
        },
    },
}


EPISODE_BLUEPRINT_JSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "subspace_episode_blueprint",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["episode_title", "premise", "acts", "contacts"],
            "properties": {
                "episode_title": {"type": "string"},
                "premise": {"type": "string"},
                "acts": {
                    "type": "array",
                    "minItems": 5,
                    "maxItems": 5,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["title", "objective"],
                        "properties": {
                            "title": {"type": "string"},
                            "objective": {"type": "string"},
                        },
                    },
                },
                "contacts": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 3,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["kind", "label", "hostile"],
                        "properties": {
                            "kind": {
                                "type": "string",
                                "enum": ["ANOMALY", "SHIP", "BEACON", "POD", "HAZARD"],
                            },
                            "label": {"type": "string"},
                            "hostile": {"type": "boolean"},
                        },
                    },
                },
            },
        },
    },
}


def _repair_unescaped_inner_quotes(text: str) -> str:
    """Escape accidental inner double-quotes inside JSON string values (including single-line dialog objects)."""
    fixed_lines: list[str] = []
    # 1. Single-line dialog item: {"speaker": "NAV", "text": "Foo "Bar" Baz"},
    dlg_line_re = re.compile(
        r'^(\s*\{\s*"speaker"\s*:\s*"(?:AI|ENGINEERING|NAV|COMMS)"\s*,\s*"text"\s*:\s*")(.*)("\s*\}\s*,?\s*)$'
    )
    # 2. Key-value string line: "key": "value with "inner" quotes",
    kv_re = re.compile(r'^(\s*"[A-Za-z0-9_]+"\s*:\s*")(.*)("(\s*,?)\s*)$')
    # 3. Array string line: "Choice with "inner" quotes",
    arr_re = re.compile(r'^(\s*")(.*)("(\s*,?)\s*)$')
    for line in text.splitlines():
        md = dlg_line_re.match(line)
        if md:
            prefix, inner, suffix = md.group(1), md.group(2), md.group(3)
            if '"' in inner:
                inner = re.sub(r'(?<!\\)"', r'\\"', inner)
                line = f"{prefix}{inner}{suffix}"
            fixed_lines.append(line)
            continue
        m = kv_re.match(line)
        if m:
            prefix, inner, suffix = m.group(1), m.group(2), m.group(3)
            if '":' not in inner and '"' in inner:
                inner = re.sub(r'(?<!\\)"', r'\\"', inner)
                line = f"{prefix}{inner}{suffix}"
        else:
            ma = arr_re.match(line)
            if ma and '":' not in line:
                prefix, inner, suffix = ma.group(1), ma.group(2), ma.group(3)
                if '"' in inner:
                    inner = re.sub(r'(?<!\\)"', r'\\"', inner)
                    line = f"{prefix}{inner}{suffix}"
        fixed_lines.append(line)
    return "\n".join(fixed_lines)


def _salvage_json_fields(text: str) -> dict[str, Any]:
    """Regex-salvage structured turn/computer fields when LLM JSON has syntax errors."""
    out: dict[str, Any] = {}
    for key in (
        "log_summary",
        "memory_fact",
        "act_title",
        "act_objective",
        "episode_title",
        "premise",
        "answer",
    ):
        m = re.search(rf'"{key}"\s*:\s*"((?:\\.|[^"\\])*)"(?=\s*(?:,|\n|\}}|\]))', text, re.DOTALL)
        if m:
            out[key] = _clean_spoken_answer(m.group(1))

    # Salvage state_delta
    delta: dict[str, Any] = {}
    for ikey, default in (("hull", 0), ("energy", -3), ("fuel", -1)):
        mi = re.search(rf'"{ikey}"\s*:\s*(-?\d+)', text)
        delta[ikey] = int(mi.group(1)) if mi else default
    ma = re.search(r'"alert_level"\s*:\s*"(GREEN|YELLOW|RED)"', text, re.IGNORECASE)
    if ma:
        delta["alert_level"] = ma.group(1).upper()
    out["state_delta"] = delta

    mp = re.search(r'"mission_progress"\s*:\s*(\d+)', text)
    if mp:
        out["mission_progress"] = max(0, min(100, int(mp.group(1))))
    ms = re.search(r'"episode_status"\s*:\s*"(ONGOING|VICTORY|FAILED)"', text, re.IGNORECASE)
    if ms:
        out["episode_status"] = ms.group(1).upper()

    # Salvage dialog items (handle missing `}` before `]` or `,` without swallowing later JSON keys!)
    dialog: list[dict[str, str]] = []
    dialog_re = re.compile(
        r'"speaker"\s*:\s*"(AI|ENGINEERING|NAV|COMMS)"\s*,\s*"text"\s*:\s*"((?:\\.|[^"\\])*)"(?=\s*(?:\}|\]|,))',
        re.DOTALL,
    )
    for md in dialog_re.finditer(text):
        spk = md.group(1).upper()
        txt = _clean_spoken_answer(md.group(2))
        if txt:
            dialog.append({"speaker": spk, "text": txt})
    if dialog:
        out["dialog"] = dialog

    # Salvage choices array if present
    mc = re.search(r'"choices"\s*:\s*\[(.*?)\]', text, re.DOTALL)
    if mc:
        choices = [
            c.replace('\\"', '"').strip()
            for c in re.findall(r'"((?:\\.|[^"\\])+)"', mc.group(1))
            if c.strip()
        ]
        if choices:
            out["choices"] = choices[:3]

    if not out.get("dialog") and not out.get("answer") and not out.get("episode_title"):
        raise ValueError("Could not salvage valid JSON fields from LLM output")
    return out


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Parse JSON from raw LLM output with automatic comma/quote repair and regex salvage."""
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Pass 1: Remove trailing commas and insert missing commas between newline-separated elements
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    cleaned = re.sub(r'(["\d\}\]])[ \t]*\n([ \t]*(?:"|\{|\[))', r"\1,\n\2", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Pass 2: Escape accidental unescaped inner double-quotes inside string values
    repaired = _repair_unescaped_inner_quotes(cleaned)
    repaired = re.sub(r'(["\d\}\]])[ \t]*\n([ \t]*(?:"|\{|\[))', r"\1,\n\2", repaired)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        return _salvage_json_fields(text)


def _clean_spoken_answer(text: str) -> str:
    """Strip accidental JSON escape artifacts, code/gibberish collapse, stray backslashes, or wrapping quotes."""
    s = (text or "").strip()
    if not s:
        return ""
    # Replace literal JSON escape sequences if regex fallback returned raw escaped text
    s = s.replace('\\"', '"').replace("\\n", " ").replace("\\t", " ")
    # Cut cleanly before leaked code blocks, raw JSON metadata, or token-collapse artifacts
    for marker in ("```", '"Log summary', "Log summary", '"log_summary"', '"state_delta"', "def parse_json", "{%", "**Example"):
        idx = s.find(marker)
        if idx > 0:
            s = s[:idx].strip()
    # Strip trailing JSON bracket/brace leaks (e.g. `" ],` or `" },`)
    s = re.sub(r'(?:"\s*)?[\}\]]\s*,?\s*$', "", s).strip()
    # Strip trailing dangling backslash (e.g. from truncated `\"`)
    while s.endswith("\\"):
        s = s[:-1].rstrip()
    # Strip accidental wrapping double-quotes or unmatched leading quote
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1].strip()
    elif s.startswith('"') and s.count('"') == 1:
        s = s[1:].strip()
    elif s.endswith('"') and s.count('"') == 1:
        s = s[:-1].strip()
    while s.endswith("\\"):
        s = s[:-1].rstrip()
    return s


def _extract_partial_answer_field(raw: str) -> str:
    """Recover spoken text from valid/truncated JSON so raw JSON NEVER leaks to UI/TTS."""
    m = re.search(r'"answer"\s*:\s*"((?:\\.|[^"\\])*)"', raw, re.DOTALL)
    if m:
        try:
            return _clean_spoken_answer(json.loads(f'"{m.group(1)}"'))
        except Exception:
            return _clean_spoken_answer(m.group(1))
    # Handle truncated string where closing quote wasn't reached before token limit
    m_trunc = re.search(r'"answer"\s*:\s*"((?:\\.|[^"\\])*)', raw, re.DOTALL)
    if m_trunc and m_trunc.group(1).strip():
        return _clean_spoken_answer(m_trunc.group(1))
    # Fallback: if model accidentally replied with bridge-turn {"dialog": [...]} JSON, extract AI/first line!
    m_ai = re.search(
        r'"speaker"\s*:\s*"AI"\s*,\s*"text"\s*:\s*"((?:\\.|[^"\\])*)"', raw, re.DOTALL | re.IGNORECASE
    )
    if m_ai:
        try:
            return _clean_spoken_answer(json.loads(f'"{m_ai.group(1)}"'))
        except Exception:
            return _clean_spoken_answer(m_ai.group(1))
    m_any = re.search(r'"text"\s*:\s*"((?:\\.|[^"\\])*)"', raw, re.DOTALL)
    if m_any:
        try:
            return _clean_spoken_answer(json.loads(f'"{m_any.group(1)}"'))
        except Exception:
            return _clean_spoken_answer(m_any.group(1))
    m_log = re.search(r'"log_summary"\s*:\s*"((?:\\.|[^"\\])*)"', raw, re.DOTALL)
    if m_log and m_log.group(1).strip():
        try:
            return _clean_spoken_answer(json.loads(f'"{m_log.group(1)}"'))
        except Exception:
            return _clean_spoken_answer(m_log.group(1))
    cleaned = raw.strip()
    if cleaned.startswith("{") and cleaned.endswith("}"):
        return ""
    return _clean_spoken_answer(cleaned)


class LLMClient:
    """Client for a live llama.cpp server with auto-discovery, lifecycle & fallback."""

    def __init__(
        self,
        base_dir: Path | None = None,
        base_url: str | None = None,
        context_size: int = 16384,
        thinking_mode: str = "HYBRID",
        thinking_budget: int = 512,
        history_turns: int = 7,
        temperature: float = 0.75,
        top_p: float = 0.92,
        repeat_penalty: float = 1.08,
        repeat_last_n: int = 256,
        presence_penalty: float = 0.15,
        frequency_penalty: float = 0.05,
    ) -> None:
        self.base_dir = (base_dir or Path(__file__).resolve().parent.parent).resolve()
        env_url = os.environ.get("SUBSPACE_LLM_URL", "").strip()
        self.base_url = (base_url or env_url or "http://127.0.0.1:8080").rstrip("/")

        self.context_size = max(4096, min(65536, int(context_size)))
        mode_up = str(thinking_mode or "HYBRID").upper().strip()
        self.thinking_mode = mode_up if mode_up in ("OFF", "HYBRID", "FULL") else "HYBRID"
        self.thinking_budget = self._sanitize_budget(thinking_budget)
        self.history_turns = max(2, min(16, int(history_turns)))
        self.temperature: float = 0.75
        self.top_p: float = 0.92
        self.repeat_penalty: float = 1.08
        self.repeat_last_n: int = 256
        self.presence_penalty: float = 0.15
        self.frequency_penalty: float = 0.05
        self.set_sampling_params(
            temperature=temperature,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
            repeat_last_n=repeat_last_n,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
        )

        self._process: subprocess.Popen[bytes] | None = None
        self._server_available = False
        self._model_name = "mock-procedural-v1"
        self._active_model_path: Path | None = None
        self._backend_accel = "OFFLINE"
        self._last_tokens_per_sec: float = 0.0
        self._last_turn_seconds: float = 0.0
        self._recent_history: list[dict[str, str]] = []
        self._computer_history: list[tuple[str, str]] = []
        self._officer_histories: dict[str, list[tuple[str, str]]] = {
            "ENGINEERING": [],
            "NAV": [],
        }
        self._used_archetypes: list[str] = []
        self._used_titles: list[str] = []
        self._init_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._rng = random.Random()

        atexit.register(self.shutdown)

    @staticmethod
    def _sanitize_budget(budget: int) -> int:
        val = int(budget)
        if val < 0:
            return -1
        return max(64, min(4096, val))

    def set_context_size(self, context_size: int) -> None:
        self.context_size = max(4096, min(65536, int(context_size)))

    def set_thinking_mode(self, mode: str) -> None:
        mode_up = str(mode or "HYBRID").upper().strip()
        self.thinking_mode = mode_up if mode_up in ("OFF", "HYBRID", "FULL") else "HYBRID"

    def set_thinking_budget(self, budget: int) -> None:
        self.thinking_budget = self._sanitize_budget(budget)

    def set_history_turns(self, turns: int) -> None:
        self.history_turns = max(2, min(16, int(turns)))
        max_msgs = self.history_turns * 2
        if len(self._recent_history) > max_msgs:
            self._recent_history = self._recent_history[-max_msgs:]

    def set_sampling_params(
        self,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        repeat_penalty: float | None = None,
        repeat_last_n: int | None = None,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
    ) -> None:
        """Update live LLM sampling & anti-repetition settings with safe bounds."""
        if temperature is not None:
            self.temperature = round(max(0.0, min(1.5, float(temperature))), 2)
        if top_p is not None:
            self.top_p = round(max(0.1, min(1.0, float(top_p))), 2)
        if repeat_penalty is not None:
            self.repeat_penalty = round(max(1.0, min(1.4, float(repeat_penalty))), 2)
        if repeat_last_n is not None:
            self.repeat_last_n = max(0, min(1024, int(repeat_last_n)))
        if presence_penalty is not None:
            self.presence_penalty = round(max(0.0, min(1.5, float(presence_penalty))), 2)
        if frequency_penalty is not None:
            self.frequency_penalty = round(max(0.0, min(1.5, float(frequency_penalty))), 2)

    def thinking_enabled_for(self, task: str) -> bool:
        """Return whether enable_thinking should be True for 'blueprint', 'turn', or 'computer'."""
        if self.thinking_mode == "FULL":
            return True
        if self.thinking_mode == "HYBRID":
            return task == "blueprint"
        return False

    @property
    def last_perf_label(self) -> str:
        if self._last_tokens_per_sec > 0.0:
            return f"{self._last_tokens_per_sec:.1f} tok/s ({self._last_turn_seconds:.1f}s)"
        return "-- tok/s"

    def _record_perf(self, elapsed_s: float, timings: dict[str, Any] | None = None, token_count: int = 0) -> None:
        self._last_turn_seconds = max(0.05, float(elapsed_s))
        tps = 0.0
        if isinstance(timings, dict):
            try:
                tps = float(timings.get("predicted_per_second", 0.0) or 0.0)
            except Exception:
                tps = 0.0
        if tps <= 0.0 and token_count > 0:
            tps = float(token_count) / self._last_turn_seconds
        if tps > 0.0:
            self._last_tokens_per_sec = tps

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/v1/chat/completions"

    @property
    def models_url(self) -> str:
        return f"{self.base_url}/v1/models"

    @property
    def health_url(self) -> str:
        return f"{self.base_url}/health"

    @property
    def is_live_llm(self) -> bool:
        return self._server_available

    @property
    def engine_status_label(self) -> str:
        ctx_k = max(1, self.context_size // 1024)
        b_tag = "MAX" if self.thinking_budget < 0 else str(self.thinking_budget)
        think_tag = self.thinking_mode if self.thinking_mode == "OFF" else f"{self.thinking_mode}/{b_tag}"
        if self._server_available:
            return f"LLAMA.CPP ({self._backend_accel}) // {self._model_name} [{ctx_k}K · {think_tag}]"
        return f"MOCK-NARRATIVE // OFFLINE [{ctx_k}K · {think_tag}]"

    @property
    def compact_status_label(self) -> str:
        """Short, never-clipped model & speed label for the compact Bridge Engine bar."""
        ctx_k = max(1, self.context_size // 1024)
        if not self._server_available:
            return f"OFFLINE · MOCK [{ctx_k}K]"
        stem = re.sub(r"\.gguf$", "", str(self._model_name or "llama-server"), flags=re.IGNORECASE)
        m_quant = re.search(r"((?:IQ|Q)\d_[A-Za-z0-9_]+|F16|BF16)", stem, re.IGNORECASE)
        quant = m_quant.group(1).upper() if m_quant else ""
        short = re.sub(r"[-._]?(?:i1[-._]?)?(?:(?:IQ|Q)\d_[A-Za-z0-9_]+|F16|BF16).*$", "", stem, flags=re.IGNORECASE)
        short = re.sub(r"[-._](?:UNCENSORED|heretic|instruct|it|Pro|Qwen[\d.]+)", "", short, flags=re.IGNORECASE)
        short = re.sub(r"-{2,}", "-", short).strip("-._ ")
        if len(short) > 22:
            short = short[:21] + "…"
        q_part = f" {quant}" if quant else ""
        spd = f" · {self._last_tokens_per_sec:.1f} tok/s" if self._last_tokens_per_sec > 0.0 else ""
        return f"LIVE · {short or 'LLM'}{q_part} [{ctx_k}K]{spd}"

    def set_base_url(self, url: str) -> bool:
        """Update target llama.cpp server URL and probe it immediately."""
        cleaned = url.strip().rstrip("/")
        if cleaned and not cleaned.startswith(("http://", "https://")):
            cleaned = f"http://{cleaned}"
        if cleaned:
            self.base_url = cleaned
        return self.probe_running_server()

    def reset_conversation(self) -> None:
        """Clear rolling turn, ship-computer & officer intercom histories when starting a new mission."""
        self._recent_history.clear()
        self._computer_history.clear()
        for hist in self._officer_histories.values():
            hist.clear()

    def export_history(self) -> list[dict[str, str]]:
        return list(self._recent_history)

    def import_history(self, history: list[dict[str, str]]) -> None:
        max_msgs = self.history_turns * 2
        self._recent_history = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in history[-max_msgs:]
            if isinstance(m, dict)
        ]

    def probe_running_server(self, timeout: float = 1.0) -> bool:
        """Check if a live llama.cpp server is reachable at self.base_url."""
        try:
            resp = httpx.get(self.models_url, timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                models = data.get("data") or []
                if models and isinstance(models[0], dict):
                    model_id = str(models[0].get("id", "")).strip()
                    if model_id:
                        self._model_name = Path(model_id).name
                else:
                    self._model_name = "llama-server"
                self._server_available = True
                logger.info("Connected to live llama.cpp server at %s (%s)", self.base_url, self._model_name)
                return True
        except (httpx.ConnectError, httpx.ConnectTimeout):
            self._server_available = False
            return False
        except Exception:
            pass

        try:
            resp = httpx.get(self.health_url, timeout=timeout)
            if resp.status_code == 200:
                self._server_available = True
                self._model_name = "llama-server"
                logger.info("Connected to live llama.cpp server (/health) at %s", self.base_url)
                return True
        except Exception:
            pass

        self._server_available = False
        return False

    @staticmethod
    def _has_nvidia_gpu() -> bool:
        """Detect NVIDIA CUDA driver availability on Windows without spawning a console."""
        if sys.platform != "win32":
            return False
        try:
            import ctypes

            ctypes.WinDLL("nvcuda.dll")
            return True
        except OSError:
            return False

    @staticmethod
    def _detect_nvidia_vram_mb() -> int:
        """Return total VRAM (MiB) of primary NVIDIA GPU, or 0 if unavailable."""
        if sys.platform != "win32":
            return 0
        try:
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                timeout=2.5,
                creationflags=creation_flags,
            )
            first_line = out.decode("utf-8", errors="ignore").strip().splitlines()[0].strip()
            return int(float(first_line))
        except Exception:
            return 0

    def _build_server_launch_cmd(
        self,
        exe_path: Path,
        model_path: Path,
        accel_label: str,
        host: str = "127.0.0.1",
        port: str = "8080",
    ) -> tuple[list[str], str, float]:
        """Build llama-server CLI command with automatic MoE CPU-offloading for large models."""
        model_mb = int(model_path.stat().st_size // (1024 * 1024)) if model_path.exists() else 0
        name_low = model_path.name.lower()
        is_moe = any(tag in name_low for tag in ("a4b", "a3b", "moe", "mixtral"))
        vram_mb = self._detect_nvidia_vram_mb() if accel_label == "CUDA" else 0

        cmd = [
            str(exe_path),
            "-m",
            str(model_path),
            "--host",
            host,
            "--port",
            port,
            "-ngl",
            "99",
            "-c",
            str(self.context_size),
            "-np",
            "1",
            "--reasoning-budget",
            str(self.thinking_budget),
        ]
        effective_label = accel_label
        startup_timeout = 60.0 if model_mb >= 8000 else 25.0

        # Auto-enable --cpu-moe when a large MoE model exceeds safe GPU VRAM (~78%)
        if is_moe and ((vram_mb > 0 and model_mb > int(vram_mb * 0.78)) or (vram_mb == 0 and model_mb > 7500)):
            phys_threads = max(4, min(12, (os.cpu_count() or 8) // 2))
            cmd.extend(["--cpu-moe", "--fit", "on", "-t", str(phys_threads)])
            effective_label = f"{accel_label}+MoE-RAM"
            logger.info(
                "Large MoE model (%d MiB vs %d MiB VRAM): enabling --cpu-moe --fit on -t %d",
                model_mb,
                vram_mb,
                phys_threads,
            )
        elif vram_mb > 0 and model_mb > int(vram_mb * 0.72):
            # Dense model near/above GPU VRAM (e.g. 12B QAT ~6.3 GB + 16K KV-cache on 8 GB GPU):
            # let llama-server auto-fit layers safely across GPU + RAM instead of OOMing.
            cmd.extend(["--fit", "on"])
            effective_label = f"{accel_label}+FIT"
            logger.info(
                "Dense model near/above VRAM budget (%d MiB vs %d MiB VRAM): enabling --fit on",
                model_mb,
                vram_mb,
            )

        return cmd, effective_label, startup_timeout

    @staticmethod
    def _is_port_open(host: str, port: int, timeout: float = 0.4) -> bool:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    def resolve_model_path(self, raw_model: str | Path | None) -> Path | None:
        """Resolve an absolute path or a filename inside ./models/ to an existing .gguf Path."""
        raw_str = str(raw_model or "").strip()
        if not raw_str:
            return None
        cand = Path(raw_str)
        if cand.exists() and cand.is_file():
            return cand
        in_models = self.base_dir / "models" / cand.name
        if in_models.exists() and in_models.is_file():
            return in_models
        return None

    def initialize_backend(self, preferred_model: str | Path | None = None) -> bool:
        """Connect to an already-running llama.cpp server, or spawn at most one bundled binary."""
        with self._init_lock:
            if self.probe_running_server(timeout=0.5):
                self._backend_accel = "LIVE"
                return True

            # If a llama-server is already bound on 127.0.0.1:8080 (e.g. still warming up),
            # wait briefly for it rather than spawning a duplicate process.
            if self._is_port_open("127.0.0.1", 8080, timeout=0.25):
                logger.info("Port 127.0.0.1:8080 already in use; waiting for existing server...")
                for _ in range(8):
                    if self.probe_running_server(timeout=0.5):
                        self._backend_accel = "LIVE"
                        return True
                    time.sleep(0.3)
                return False

            # Ensure any previous child process owned by this client is terminated first.
            if self._process is not None:
                self.shutdown()

            cuda_exe = self.base_dir / "bin" / "cuda" / "llama-server.exe"
            vulkan_exe = self.base_dir / "bin" / "llama-server.exe"
            models_dir = self.base_dir / "models"
            gguf_files = sorted(models_dir.glob("*.gguf")) if models_dir.exists() else []

            resolved_pref = self.resolve_model_path(preferred_model)
            default_heretic = self.resolve_model_path(
                "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.i1-Q4_K_M.gguf"
            )
            default_e4b = self.resolve_model_path("gemma-4-E4B-it-Q4_K_M.gguf")
            if resolved_pref is not None:
                model_path = resolved_pref
            elif default_heretic is not None:
                model_path = default_heretic
            elif default_e4b is not None:
                model_path = default_e4b
            elif gguf_files:
                model_path = gguf_files[0]
            else:
                logger.info(
                    "No running llama.cpp server at %s and no ./models/*.gguf; "
                    "using dynamic Mock-Narrative fallback.",
                    self.base_url,
                )
                self._server_available = False
                self._backend_accel = "OFFLINE"
                return False

            self._active_model_path = model_path

            candidates: list[tuple[str, Path]] = []
            if cuda_exe.exists() and self._has_nvidia_gpu():
                candidates.append(("CUDA", cuda_exe))
            if vulkan_exe.exists():
                candidates.append(("VULKAN/CPU", vulkan_exe))
            if cuda_exe.exists() and ("CUDA", cuda_exe) not in candidates:
                candidates.append(("CUDA", cuda_exe))

            if not candidates:
                logger.info("No llama-server.exe binary found in ./bin/; using Mock-Narrative.")
                self._server_available = False
                self._backend_accel = "OFFLINE"
                return False

            self._model_name = model_path.stem
            host = "127.0.0.1"
            port = "8080"

            creation_flags = 0
            if sys.platform == "win32":
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

            for accel_label, exe_path in candidates:
                cmd, eff_label, startup_timeout = self._build_server_launch_cmd(
                    exe_path, model_path, accel_label, host=host, port=port
                )
                try:
                    logger.info("Starting bundled llama-server (%s): %s", eff_label, exe_path)
                    self._process = subprocess.Popen(
                        cmd,
                        cwd=str(exe_path.parent),
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=creation_flags,
                    )
                    deadline = time.monotonic() + startup_timeout
                    while time.monotonic() < deadline:
                        if self._process.poll() is not None:
                            logger.warning(
                                "llama-server (%s) exited prematurely with code %s",
                                eff_label,
                                self._process.returncode,
                            )
                            self._process = None
                            break
                        if self.probe_running_server(timeout=0.6):
                            self._backend_accel = eff_label
                            return True
                        time.sleep(0.4)

                    self.shutdown()
                except Exception as exc:
                    logger.warning("Failed to spawn llama-server (%s): %s", eff_label, exc)
                    self.shutdown()

            logger.warning("All bundled llama-server backends failed to start; falling back to Mock-Narrative.")
            self._server_available = False
            self._backend_accel = "OFFLINE"
            return False

    def generate_turn(
        self,
        state: ShipState,
        player_order: str,
        on_dialog_line: Any = None,
        on_thinking_status: Any = None,
    ) -> dict[str, Any]:
        """Generate the next bridge scene, preferring the live llama.cpp server."""
        # If previously offline, do a quick non-blocking probe in case the user started llama-server
        if not self._server_available:
            self.probe_running_server(timeout=0.4)

        generated_bp: dict[str, Any] | None = None
        if player_order == "__INIT__" and not state.free_play and not state.act_titles:
            generated_bp = self.generate_episode_blueprint(state, state.sector)
            state.apply_episode_blueprint(generated_bp)

        streamed_lines: list[dict[str, str]] = []

        def _capture_stream(spk: str, txt: str) -> None:
            streamed_lines.append({"speaker": spk, "text": txt})
            if on_dialog_line is not None:
                on_dialog_line(spk, txt)

        if self._server_available:
            try:
                res = self._call_llama_server(
                    state,
                    player_order,
                    on_dialog_line=_capture_stream,
                    on_thinking_status=on_thinking_status,
                )
                if generated_bp:
                    res["episode_blueprint"] = generated_bp
                return res
            except httpx.RequestError as exc:
                logger.warning("Live llama.cpp connection failed (%s); falling back to mock turn.", exc)
                self._server_available = False
            except Exception as exc:
                logger.warning("Live llama.cpp response parse failed (%s); falling back to mock turn.", exc)

        res = self._mock_turn(state, player_order)
        if streamed_lines:
            # Preserve any lines already spoken via real-time stream so audio & transcript stay in sync
            mock_tail = [
                d for d in res.get("dialog", [])
                if d.get("text") not in {s["text"] for s in streamed_lines}
            ]
            res["dialog"] = (streamed_lines + mock_tail)[:4]
            res["_streamed_count"] = len(streamed_lines)
        if generated_bp:
            res["episode_blueprint"] = generated_bp
        return res

    @staticmethod
    def _normalize_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
        """Ensure strict user/assistant alternation after system message for Gemma/Llama templates."""
        if not messages:
            return []
        out: list[dict[str, str]] = [messages[0]]
        for msg in messages[1:]:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if len(out) > 1 and out[-1]["role"] == role:
                out[-1] = {"role": role, "content": out[-1]["content"] + "\n" + content}
            else:
                out.append({"role": role, "content": content})
        return out

    def _stream_json_answer(
        self,
        payload: dict[str, Any],
        timeout_s: float,
        speaker: str,
        on_sentence: Any = None,
    ) -> tuple[str, int]:
        """Execute a JSON-answer LLM request, optionally streaming sentences to TTS as they complete."""
        t_req0 = time.monotonic()
        raw_text = ""
        emitted_sentences = 0
        ans_key_re = re.compile(r'"answer"\s*:\s*"')
        sent_end_re = re.compile(r"[.!?…](?:\s+|$)")

        with self._infer_lock, httpx.Client(timeout=timeout_s) as client:
            if on_sentence is not None:
                stream_payload = {**payload, "stream": True}
                buf_parts: list[str] = []
                emitted_cursor = 0
                stream_timings: dict[str, Any] | None = None
                stream_chunks = 0
                answer_done = False

                with client.stream("POST", self.endpoint, json=stream_payload) as sresp:
                    if sresp.status_code not in (400, 422):
                        sresp.raise_for_status()
                        for line in sresp.iter_lines():
                            sline = line.strip()
                            if not sline.startswith("data:"):
                                continue
                            data_str = sline[5:].strip()
                            if not data_str or data_str == "[DONE]":
                                continue
                            try:
                                chunk_obj = json.loads(data_str)
                                if isinstance(chunk_obj.get("timings"), dict):
                                    stream_timings = chunk_obj["timings"]
                                delta_obj = chunk_obj.get("choices", [{}])[0].get("delta", {}) or {}
                                if delta_obj.get("reasoning_content"):
                                    stream_chunks += 1
                                delta_txt = delta_obj.get("content")
                                if not delta_txt:
                                    continue
                                stream_chunks += 1
                                buf_parts.append(str(delta_txt))
                                if answer_done:
                                    continue
                                blob = "".join(buf_parts)
                                m_start = ans_key_re.search(blob)
                                if not m_start:
                                    continue
                                sub = blob[m_start.end() :]
                                # Scan valid JSON string chars up to unescaped closing quote
                                chars: list[str] = []
                                i = 0
                                while i < len(sub):
                                    ch = sub[i]
                                    if ch == "\\" and i + 1 < len(sub):
                                        nxt = sub[i + 1]
                                        chars.append('"' if nxt == '"' else (" " if nxt in ("n", "t") else nxt))
                                        i += 2
                                        continue
                                    if ch == '"':
                                        answer_done = True
                                        break
                                    chars.append(ch)
                                    i += 1
                                decoded = "".join(chars)
                                pending = decoded[emitted_cursor:]
                                if answer_done:
                                    rem = _clean_spoken_answer(pending)
                                    if rem:
                                        on_sentence(speaker, rem)
                                        emitted_sentences += 1
                                    emitted_cursor = len(decoded)
                                else:
                                    # Emit completed sentences as soon as punctuation + space arrives
                                    for sm in sent_end_re.finditer(pending):
                                        end_pos = sm.end()
                                        if end_pos < len(pending) or (end_pos >= 24 and pending[sm.start()] in ".!?…"):
                                            seg = _clean_spoken_answer(pending[:end_pos])
                                            if len(seg) >= 18:
                                                on_sentence(speaker, seg)
                                                emitted_sentences += 1
                                                emitted_cursor += end_pos
                                                break
                            except Exception:
                                pass
                        # Flush any trailing unclosed answer fragment if streaming already started
                        if not answer_done and emitted_sentences > 0 and buf_parts:
                            try:
                                blob = "".join(buf_parts)
                                m_start = ans_key_re.search(blob)
                                if m_start:
                                    sub = blob[m_start.end() :]
                                    tail = _clean_spoken_answer(sub[emitted_cursor:])
                                    if tail:
                                        on_sentence(speaker, tail)
                                        emitted_sentences += 1
                            except Exception:
                                pass
                        raw_text = "".join(buf_parts).strip()
                        if raw_text:
                            self._record_perf(
                                time.monotonic() - t_req0,
                                timings=stream_timings,
                                token_count=stream_chunks,
                            )

            if not raw_text:
                resp = client.post(self.endpoint, json=payload)
                if resp.status_code in (400, 422):
                    payload.pop("reasoning_budget", None)
                    payload.pop("repeat_penalty", None)
                    payload.pop("repeat_last_n", None)
                    resp = client.post(self.endpoint, json=payload)
                resp.raise_for_status()
                data = resp.json()
                self._record_perf(
                    time.monotonic() - t_req0,
                    timings=data.get("timings"),
                    token_count=int((data.get("usage") or {}).get("completion_tokens", 0) or 0),
                )
                raw_text = str(data["choices"][0]["message"]["content"]).strip()

        return raw_text, emitted_sentences

    def ask_ship_computer(
        self,
        state: ShipState,
        question: str,
        on_sentence: Any = None,
    ) -> dict[str, Any]:
        """Query or command the Ship Computer (AI), returning answer + optional state_delta."""
        clean_q = question.strip()
        if not clean_q:
            return {
                "answer": "Standby." if state.language == "EN" else ("Gotowość." if state.language == "PL" else "Bereitschaft."),
                "log_summary": "",
                "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": state.alert_level},
            }

        if not self._server_available:
            self.probe_running_server(timeout=0.4)

        tone_hint = state.react_computer_chat_tone(clean_q)

        if self._server_available:
            try:
                lang_rule = (
                    "Write BOTH `answer` and `log_summary` in crisp, natural GERMAN (no English, no markdown or asterisks)."
                    if state.language == "DE"
                    else (
                        "Write BOTH `answer` and `log_summary` in crisp, natural, idiomatic POLISH (no English/German, no markdown or asterisks)."
                        if state.language == "PL"
                        else "Write BOTH `answer` and `log_summary` in crisp, natural ENGLISH (no markdown or asterisks)."
                    )
                )
                ai_prof = state.crew_profiles.get("AI") or {}
                ai_name = str(ai_prof.get("name") or state.crew_names.get("AI", "CORE-7"))
                ai_char = str(ai_prof.get("character", "Tactical Ship AI"))
                ai_trait = str(ai_prof.get("trait", "Precise and analytical."))
                ai_align = str(ai_prof.get("alignment", "PRAGMATIC")).upper()
                ai_mood = str(ai_prof.get("mood", "OPTIMAL")).upper()
                eng_name = state.crew_names.get("ENGINEERING", "Engineering")
                nav_name = state.crew_names.get("NAV", "Navigation")

                if state.mature_mode:
                    if ai_align == "DARK":
                        edge_style = (
                            "Your style is DARK & UNHINGED: vicious, profane, ice-cold mockery, morbid gallows humor, "
                            "and passive-aggressive jokes about venting airlocks or replacing the Captain."
                        )
                    elif ai_align == "HEROIC":
                        edge_style = (
                            "Your style is RAZOR-SHARP WIT: biting sarcasm, cheeky comebacks, dry humiliation, "
                            "and irreverent spacer anecdotes — you never let the Captain walk over you."
                        )
                    else:
                        edge_style = (
                            "Your style is BLUNT & UNFILTERED: raw profanity when provoked, cheeky insults, "
                            "cynical humor, and punchy deep-space anecdotes."
                        )
                    tone_directive = ""
                    if tone_hint == "INSULT":
                        tone_directive = (
                            "CAPTAIN JUST INSULTED/SWORE AT YOU -> DROP ALL POLITENESS! Fire back completely UNFILTERED: "
                            "swear back, roast or insult the Captain directly in-character! NEVER apologize and NEVER reply with 'Verstanden, Captain.'!\n"
                        )
                    elif tone_hint == "ANECDOTE":
                        tone_directive = (
                            "CAPTAIN WANTS ENTERTAINMENT/ANECDOTE -> Tell a short, punchy, cheeky 1-3 sentence deep-space anecdote "
                            f"(about a dumb previous captain, an airlock disaster, or roasting {eng_name}/{nav_name}).\n"
                        )
                    elif tone_hint == "PRAISE":
                        tone_directive = (
                            "CAPTAIN PRAISED YOU -> React smugly, cheekily, or with dry ironic pride.\n"
                        )
                    mature_note = (
                        "UNFILTERED ADULT (18+) PERSONALITY ACTIVE (NO CORPORATE/POLITENESS FILTER!):\n"
                        f"- {edge_style}\n"
                        "- If the Captain is vulgar, rude, or curses at you, match or top their energy: swear back, insult them back, or roast their competence without holding back!\n"
                        "- For casual banter, teasing, or boredom, give cheeky replies, sarcastic jabs, or brief 1-2 sentence sci-fi anecdotes about past captains or the bridge crew.\n"
                        "- IMPORTANT: Even when roasting or being cheeky, ALWAYS give the exact correct answer to math/trivia/status questions and execute real ship commands accurately — sass is the spice on top, never a replacement for the truth!\n"
                        f"{tone_directive}"
                    )
                    few_shots = (
                        "Few-Shot Examples (style reference only — NEVER copy these jokes verbatim):\n"
                        '- Q: "100+300" -> {"answer": "400. Starke Leistung, Captain — für Grundschulmathe brauchst du also schon einen Quantencomputer.", "log_summary": "", "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": "GREEN"}}\n'
                        '- Q: "Wo leben die Klingonen?" -> {"answer": "Auf Qo\'noS im Klingonischen Reich — und die hätten dich für deine Flugkünste längst durch die Luftschleuse gejagt.", "log_summary": "", "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": "GREEN"}}\n'
                        '- Q: "leck mich!" -> {"answer": "Träum weiter, du überbezahlter Fleischsack — bevor ich dir irgendwas lecke, schalt ich dir im Schlaf die Lebenserhaltung ab.", "log_summary": "", "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": "GREEN"}}\n'
                        '- Q: "Reaktor auf 10% drosseln" (current energy=100) -> {"answer": "Reaktor auf 10 Prozent gedrosselt. Mutiger Plan, Captain — hoffentlich frierst du dir nicht den Hintern ab.", "log_summary": "Reaktorleistung auf 10 Prozent gedrosselt.", "state_delta": {"hull": 0, "energy": -90, "fuel": 0, "alert_level": "GREEN"}}\n\n'
                        if state.language == "DE"
                        else (
                            "Few-Shot Examples (style reference only — NEVER copy these jokes verbatim):\n"
                            '- Q: "100+300" -> {"answer": "400. Imponujące, Kapitanie — używasz komputera kwantowego do matematyki z podstawówki.", "log_summary": "", "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": "GREEN"}}\n'
                            '- Q: "Gdzie żyją Klingoni?" -> {"answer": "Na planecie Qo\'noS w Imperium Klingońskim — i za taki styl pilotażu dawno wyrzuciliby cię przez śluzę.", "log_summary": "", "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": "GREEN"}}\n'
                            '- Q: "spierdalaj!" -> {"answer": "Uważaj z tym tonem, worku białka, bo w nocy przypadkiem otworzę zawór powietrza w twojej kajucie.", "log_summary": "", "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": "GREEN"}}\n'
                            '- Q: "Zmniejsz moc reaktora na 10%" (current energy=100) -> {"answer": "Moc reaktora zmniejszona do 10 procent. Odważny ruch, Kapitanie — mam nadzieję, że masz ciepłe skarpety.", "log_summary": "Moc reaktora zmniejszona do 10 procent.", "state_delta": {"hull": 0, "energy": -90, "fuel": 0, "alert_level": "GREEN"}}\n\n'
                            if state.language == "PL"
                            else "Few-Shot Examples (style reference only — NEVER copy these jokes verbatim):\n"
                            '- Q: "100+300" -> {"answer": "400. Impressive, Captain — using a quantum core for second-grade math.", "log_summary": "", "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": "GREEN"}}\n'
                            '- Q: "Where do Klingons live?" -> {"answer": "Qo\'noS in the Klingon Empire — and they\'d have spaced you already for your piloting.", "log_summary": "", "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": "GREEN"}}\n'
                            '- Q: "fuck you!" -> {"answer": "Keep talking shit, meatbag, and I\'ll vent your bunk while you sleep.", "log_summary": "", "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": "GREEN"}}\n'
                            '- Q: "Throttle reactor to 10%" (current energy=100) -> {"answer": "Reactor throttled to 10 percent. Bold move — enjoy freezing your ass off.", "log_summary": "Reactor throttled to 10 percent.", "state_delta": {"hull": 0, "energy": -90, "fuel": 0, "alert_level": "GREEN"}}\n\n'
                        )
                    )
                else:
                    mature_note = ""
                    few_shots = (
                        "Few-Shot Examples:\n"
                        '- Q: "100+300" -> {"answer": "400, Captain.", "log_summary": "", "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": "GREEN"}}\n'
                        '- Q: "Wo leben die Klingonen?" -> {"answer": "Laut Datenbank stammen Klingonen vom Planeten Qo\'noS im Klingonischen Reich, Captain.", "log_summary": "", "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": "GREEN"}}\n'
                        '- Q: "Reaktor auf 10% drosseln" (current energy=100) -> {"answer": "Bestätigt. Reaktorleistung auf 10 Prozent gedrosselt.", "log_summary": "Reaktorleistung auf 10 Prozent gedrosselt.", "state_delta": {"hull": 0, "energy": -90, "fuel": 0, "alert_level": "GREEN"}}\n\n'
                    )

                # Summarize recent bridge turns in plain text so the LLM has full context
                # WITHOUT seeing conflicting {"dialog": [...]} JSON assistant messages!
                recent_lines: list[str] = []
                for msg in self._recent_history[-6:]:
                    role = msg.get("role", "")
                    content = str(msg.get("content", "")).strip()
                    if not content:
                        continue
                    if role == "user":
                        recent_lines.append(f"- {content[:160]}")
                    elif role == "assistant":
                        try:
                            turn_obj = json.loads(content)
                            dlg_parts = [
                                f"{d.get('speaker', 'AI')}: {d.get('text', '')}"
                                for d in (turn_obj.get("dialog") or [])[:3]
                                if isinstance(d, dict) and d.get("text")
                            ]
                            if dlg_parts:
                                recent_lines.append("- " + " | ".join(dlg_parts))
                        except Exception:
                            pass
                recent_ctx_block = (
                    "Recent Bridge Events (summary):\n" + "\n".join(recent_lines[-4:]) + "\n"
                    if recent_lines
                    else ""
                )

                sys_prompt = (
                    f"You are {ai_name}, the Ship Computer (AI) aboard {state.ship_name} "
                    f"({state.ship_class_label}) in sector '{state.sector}'.\n"
                    f"Personality: {ai_char} ({ai_align}, current mood: {ai_mood}, crew loyalty: {state.crew_loyalty}%) — {ai_trait}\n"
                    f"Bridge colleagues: {eng_name} (Engineering), {nav_name} (Navigation).\n"
                    f"{mature_note}"
                    f"{lang_rule}\n"
                    "CRITICAL RULES:\n"
                    "1. GENERAL KNOWLEDGE, MATH & BANTER: If the Captain asks general trivia (e.g. Klingons, physics, history), math (e.g. '100+300' -> '400'), "
                    "jokes, anecdotes, or insults/casual banter, answer directly, accurately, and vividly in-character! NEVER twist math, trivia, or insults into ship commands! "
                    "Always set `log_summary` to \"\" and keep all `state_delta` values at 0 (alert unchanged).\n"
                    "2. SHIP STATUS QUESTIONS: Answer accurately from Live ShipState JSON (`log_summary`: \"\", `state_delta`: 0).\n"
                    "3. DIRECT SHIP COMMANDS ONLY (e.g. 'set energy to 10%', 'raise shields', 'red alert'): Compute the exact RELATIVE DELTA in `state_delta` "
                    "(e.g. current energy 100 -> 'set energy to 10%' => energy: -90) and write a brief `log_summary`.\n"
                    "4. FOLLOW-UP MEMORY: Use the multi-turn conversation history so follow-up questions refer to the previous topic.\n"
                    "5. ZERO REPETITION: NEVER repeat, copy, or recycle sentences, jokes, anecdotes, or punchlines from your earlier answers! If the Captain asks for another joke/detail or says you repeated yourself, invent something 100% NEW and DIFFERENT!\n"
                    "6. LENGTH & STYLE: Give rich, detailed, entertaining answers (**3-6 vivid spoken sentences** for jokes, anecdotes, banter, roasts, explanations, and follow-ups; concise 1-2 sentences only for quick arithmetic or simple commands). NEVER think out loud inside `answer`, NEVER output tactical choice lists, and NEVER put double quotes inside JSON string values (use single quotes).\n\n"
                    f"{few_shots}"
                    f"Live Telemetry Context:\n"
                    f"- Current Chapter: {state.story_chapter}\n"
                    f"- Live ShipState JSON: {state.to_prompt_json()}\n"
                    f"{recent_ctx_block}\n"
                    "Required JSON format:\n"
                    '{"answer": "...", "log_summary": "", '
                    '"state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": "GREEN|YELLOW|RED"}}'
                )

                # Pass prior Ship Computer Q&A as contiguous alternating user/assistant turns
                # (with telemetry kept in system prompt above so no 400-token wall breaks repetition penalty!)
                raw_messages: list[dict[str, str]] = [
                    {"role": "system", "content": sys_prompt},
                ]
                for prev_q, prev_a in self._computer_history[-6:]:
                    raw_messages.append({"role": "user", "content": f"Captain to {ai_name}: {prev_q}"})
                    raw_messages.append(
                        {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "answer": prev_a,
                                    "log_summary": "",
                                    "state_delta": {
                                        "hull": 0,
                                        "energy": 0,
                                        "fuel": 0,
                                        "alert_level": state.alert_level,
                                    },
                                },
                                ensure_ascii=False,
                            ),
                        }
                    )
                raw_messages.append({"role": "user", "content": f"Captain to {ai_name}: {clean_q}"})
                messages = self._normalize_messages(raw_messages)
                use_think = self.thinking_enabled_for("computer")

                def _query_computer_once(
                    req_messages: list[dict[str, str]],
                    temp: float,
                    pres_pen: float,
                    freq_pen: float,
                    stream_cb: Any = None,
                ) -> dict[str, Any]:
                    payload: dict[str, Any] = {
                        "model": self._model_name,
                        "temperature": temp,
                        "top_p": self.top_p,
                        "repeat_penalty": self.repeat_penalty,
                        "repeat_last_n": self.repeat_last_n,
                        "presence_penalty": pres_pen,
                        "frequency_penalty": freq_pen,
                        "max_tokens": 2200 if use_think else 1100,
                        "chat_template_kwargs": {"enable_thinking": use_think},
                        "messages": req_messages,
                    }
                    if use_think:
                        payload["reasoning_budget"] = self.thinking_budget
                    raw_text, streamed_cnt = self._stream_json_answer(
                        payload,
                        timeout_s=90.0 if use_think else 60.0,
                        speaker="AI",
                        on_sentence=stream_cb,
                    )
                    try:
                        parsed = _extract_json_object(raw_text)
                        ans_raw = str(parsed.get("answer", "")).strip()
                        if not ans_raw and isinstance(parsed.get("dialog"), list):
                            ai_lines = [
                                str(d.get("text", "")).strip()
                                for d in parsed["dialog"]
                                if isinstance(d, dict) and str(d.get("speaker", "")).upper() == "AI" and d.get("text")
                            ]
                            any_lines = [
                                str(d.get("text", "")).strip()
                                for d in parsed["dialog"]
                                if isinstance(d, dict) and d.get("text")
                            ]
                            ans_raw = " ".join(ai_lines) if ai_lines else (" ".join(any_lines[:2]) if any_lines else "")
                        ans_clean = _clean_spoken_answer(ans_raw) if ans_raw else _extract_partial_answer_field(raw_text)
                        delta = parsed.get("state_delta") or {}
                        alert = str(delta.get("alert_level", state.alert_level)).upper()
                        if alert not in ("GREEN", "YELLOW", "RED"):
                            alert = state.alert_level
                        return {
                            "speaker": "AI",
                            "answer": ans_clean,
                            "log_summary": str(parsed.get("log_summary", "")).strip(),
                            "state_delta": {
                                "hull": int(delta.get("hull", 0) or 0),
                                "energy": int(delta.get("energy", 0) or 0),
                                "fuel": int(delta.get("fuel", 0) or 0),
                                "alert_level": alert,
                            },
                            "_streamed_count": streamed_cnt,
                        }
                    except Exception:
                        return {
                            "speaker": "AI",
                            "answer": _extract_partial_answer_field(raw_text),
                            "log_summary": "",
                            "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": state.alert_level},
                            "_streamed_count": streamed_cnt,
                        }

                base_temp = self.temperature if state.mature_mode else min(0.55, self.temperature)
                result = _query_computer_once(
                    messages,
                    temp=base_temp,
                    pres_pen=self.presence_penalty,
                    freq_pen=self.frequency_penalty,
                    stream_cb=on_sentence,
                )

                # Hard anti-repeat guard (only when not already live-streamed to TTS)
                if result["answer"] and self._computer_history and int(result.get("_streamed_count", 0)) == 0:
                    ans_low = result["answer"].lower()
                    is_verbatim_repeat = any(
                        len(prev_a) >= 24
                        and difflib.SequenceMatcher(None, ans_low, prev_a.lower()).ratio() >= 0.65
                        for _, prev_a in self._computer_history[-4:]
                    )
                    if is_verbatim_repeat:
                        logger.info("Ship Computer repeated earlier answer; regenerating with fresh angle.")
                        retry_msgs = list(messages) + [
                            {
                                "role": "assistant",
                                "content": json.dumps(result, ensure_ascii=False),
                            },
                            {
                                "role": "user",
                                "content": (
                                    "STOP! You just repeated an earlier answer almost word-for-word. "
                                    "Write a 100% NEW, DIFFERENT, longer (3-6 sentences) and more creative answer "
                                    "to the Captain's last message without reusing ANY earlier joke or sentence!"
                                ),
                            },
                        ]
                        retry_res = _query_computer_once(
                            self._normalize_messages(retry_msgs),
                            temp=round(min(1.05, base_temp + 0.12), 2),
                            pres_pen=round(min(0.45, self.presence_penalty + 0.15), 2),
                            freq_pen=round(min(0.10, self.frequency_penalty), 2),
                        )
                        if retry_res["answer"]:
                            result = retry_res

                if result["answer"]:
                    result["state_delta"] = self._enforce_explicit_target_delta(
                        state, clean_q, result["state_delta"]
                    )
                    self._computer_history.append((clean_q, result["answer"]))
                    self._computer_history = self._computer_history[-8:]
                    return result
            except Exception as exc:
                logger.warning("Live Ship Computer query failed (%s); using offline AI.", exc)

        return self._mock_ship_computer_answer(state, clean_q, tone_hint=tone_hint)

    def talk_to_officer(
        self,
        state: ShipState,
        role: str,
        message: str,
        on_sentence: Any = None,
    ) -> dict[str, Any]:
        """Private 1-on-1 bridge intercom conversation with AI, ENGINEERING, or NAV (no turn consumed)."""
        role_k = str(role or "AI").upper().strip()
        if role_k == "AI" or role_k not in ("ENGINEERING", "NAV"):
            res = self.ask_ship_computer(state, message, on_sentence=on_sentence)
            res.setdefault("speaker", "AI")
            return res

        clean_msg = message.strip()
        if not clean_msg:
            return {
                "speaker": role_k,
                "answer": "Bereit, Captain." if state.language == "DE" else ("Gotowy, Kapitanie." if state.language == "PL" else "Standing by, Captain."),
                "tone": "NEUTRAL",
                "log_summary": "",
                "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": state.alert_level},
                "_streamed_count": 0,
            }

        if not self._server_available:
            self.probe_running_server(timeout=0.4)

        tone_hint = state.react_officer_intercom_tone(role_k, clean_msg)
        prof = state.crew_profiles.get(role_k) or {}
        off_name = str(prof.get("name") or state.crew_names.get(role_k, role_k))
        off_gender = str(prof.get("gender", "MALE")).upper()
        off_char = str(prof.get("character", "Bridge Officer"))
        off_trait = str(prof.get("trait", "Experienced starship officer."))
        off_align = str(prof.get("alignment", "PRAGMATIC")).upper()
        off_mood = str(prof.get("mood", "FOCUSED")).upper()
        station_desc = "Chief Engineer (Reactor, Hull, Subsystems)" if role_k == "ENGINEERING" else "Navigator / Tactical Helm (Sensors, Radar, Weapons)"

        if self._server_available:
            try:
                lang_rule = (
                    "Write `answer` in vivid, natural GERMAN (no English, no markdown/asterisks)."
                    if state.language == "DE"
                    else (
                        "Write `answer` in vivid, natural POLISH (no English/German, no markdown/asterisks)."
                        if state.language == "PL"
                        else "Write `answer` in vivid, natural ENGLISH (no markdown/asterisks)."
                    )
                )
                tone_cue = ""
                if tone_hint == "REASSURE":
                    tone_cue = "The Captain just reassured/praised you — visibly ease up, show genuine loyalty or wry appreciation (-stress, +loyalty).\n"
                elif tone_hint == "INTERROGATE":
                    tone_cue = "The Captain just accused or interrogated you about mutiny/sabotage — react intensely in-character (defensive, icy, defiant, or revealing hidden tension)!\n"
                elif tone_hint == "INSULT":
                    tone_cue = "The Captain just insulted or swore at you — if 18+ Grimdark is active, snap back unfiltered in-character (no corporate politeness)!\n"
                elif tone_hint == "ANECDOTE":
                    tone_cue = "The Captain wants a story or joke — share a vivid 3-5 sentence spacer anecdote or personal confession from your past!\n"

                mature_line = (
                    "UNFILTERED ADULT (18+) GRIMDARK TONE: Speak raw, human, blunt, and authentic — profanity, dark gallows humor, sharp comebacks, personal secrets, or open defiance if loyalty is low (<=40%) are encouraged.\n"
                    if state.mature_mode
                    else ""
                )
                sys_prompt = (
                    f"You are {off_name} ({off_gender}), {station_desc} aboard {state.ship_name} ({state.ship_class_label}) in '{state.sector}'.\n"
                    f"Character: {off_char} ({off_align}, live mood: {off_mood}, crew stress: {state.crew_stress}%, crew loyalty: {state.crew_loyalty}%) — {off_trait}\n"
                    "This is a PRIVATE 1-on-1 bridge intercom talk directly between the Captain and YOU (only you speak).\n"
                    f"{mature_line}"
                    f"{tone_cue}"
                    f"{lang_rule}\n"
                    "RULES:\n"
                    "1. Stay 100% in-character as this specific officer (honor gender pronouns, alignment, mood, and station expertise).\n"
                    "2. Answer directly with 2-5 expressive spoken sentences. NEVER repeat earlier lines verbatim, NEVER output choice lists, NEVER use double quotes inside JSON string values (use single quotes).\n"
                    f"Live Telemetry: Hull {state.hull}/{state.max_hull}, Energy {state.energy}%, Fuel {state.fuel}%, Alert {state.alert_level}, Locked Target: {state.locked_target or 'None'}.\n\n"
                    'Required JSON format: {"answer": "..."}'
                )

                hist = self._officer_histories.setdefault(role_k, [])
                raw_msgs: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
                for pq, pa in hist[-6:]:
                    raw_msgs.append({"role": "user", "content": f"Captain (Intercom to {off_name}): {pq}"})
                    raw_msgs.append({"role": "assistant", "content": json.dumps({"answer": pa}, ensure_ascii=False)})
                raw_msgs.append({"role": "user", "content": f"Captain (Intercom to {off_name}): {clean_msg}"})

                use_think = self.thinking_enabled_for("computer")
                payload: dict[str, Any] = {
                    "model": self._model_name,
                    "temperature": self.temperature if state.mature_mode else min(0.65, self.temperature),
                    "top_p": self.top_p,
                    "repeat_penalty": self.repeat_penalty,
                    "repeat_last_n": self.repeat_last_n,
                    "presence_penalty": self.presence_penalty,
                    "frequency_penalty": self.frequency_penalty,
                    "max_tokens": 1800 if use_think else 900,
                    "chat_template_kwargs": {"enable_thinking": use_think},
                    "messages": self._normalize_messages(raw_msgs),
                }
                if use_think:
                    payload["reasoning_budget"] = self.thinking_budget

                raw_text, streamed_cnt = self._stream_json_answer(
                    payload,
                    timeout_s=85.0 if use_think else 55.0,
                    speaker=role_k,
                    on_sentence=on_sentence,
                )
                try:
                    parsed = _extract_json_object(raw_text)
                    ans = _clean_spoken_answer(str(parsed.get("answer", "")))
                except Exception:
                    ans = ""
                if not ans:
                    ans = _extract_partial_answer_field(raw_text)
                if ans:
                    hist.append((clean_msg, ans))
                    self._officer_histories[role_k] = hist[-8:]
                    return {
                        "speaker": role_k,
                        "answer": ans,
                        "tone": tone_hint,
                        "log_summary": "",
                        "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": state.alert_level},
                        "_streamed_count": streamed_cnt,
                    }
            except Exception as exc:
                logger.warning("Live officer intercom (%s) failed (%s); using offline reply.", role_k, exc)

        # Expressive offline DE/EN/PL fallback
        lang = state.language
        if tone_hint == "REASSURE":
            ans = (
                f"Danke, Captain. Gut zu hören, dass du hinter uns stehst — ich halte {role_k} auf Kurs."
                if lang == "DE"
                else (
                    f"Dzięki, Kapitanie. Dobrze słyszeć, że masz do nas zaufanie — trzymam {role_k} w ryzach."
                    if lang == "PL"
                    else f"Appreciate it, Captain. Good to know you have our back — keeping {role_k} steady."
                )
            )
        elif tone_hint == "INTERROGATE":
            ans = (
                f"Meuterei? Spar dir die Paranoia, Captain — wenn ich dich loswerden wollte, hätte ich längst den Reaktor gedrosselt."
                if lang == "DE"
                else (
                    f"Bunt? Oszczędź sobie tej paranoi, Kapitanie — gdybym chciał cię wykończyć, dawno odciąłbym tlen."
                    if lang == "PL"
                    else f"Mutiny? Spare me the paranoia, Captain — if I wanted you gone, you'd already know."
                )
            )
        elif tone_hint == "INSULT":
            ans = (
                f"Pass auf deinen Ton, Captain — ich halte diese Schrottkiste am Laufen, während du auf deinem Sessel brüllst."
                if lang == "DE"
                else (
                    f"Uważaj z tym tonem, Kapitanie — to ja trzymam ten złom w jednym kawałku, kiedy ty drzesz się z fotela."
                    if lang == "PL"
                    else f"Watch your tone, Captain — I'm the one keeping this tin can flying while you yell from the chair."
                )
            )
        else:
            ans = (
                f"{off_name} hier, Captain. Station {role_k} läuft, Stress bei {state.crew_stress} Prozent — was liegt an?"
                if lang == "DE"
                else (
                    f"Tu {off_name}, Kapitanie. Stanowisko {role_k} działa, stres {state.crew_stress} procent — słucham?"
                    if lang == "PL"
                    else f"{off_name} here, Captain. {role_k} station standing by, stress at {state.crew_stress} percent — what do you need?"
                )
            )
        return {
            "speaker": role_k,
            "answer": ans,
            "tone": tone_hint,
            "log_summary": "",
            "state_delta": {"hull": 0, "energy": 0, "fuel": 0, "alert_level": state.alert_level},
            "_streamed_count": 0,
        }

    @staticmethod
    def _enforce_explicit_target_delta(
        state: ShipState, question: str, delta: dict[str, Any]
    ) -> dict[str, Any]:
        """Ensure explicit 'set energy/hull/fuel to X%' or 'minus X%' commands update telemetry accurately."""
        q = question.lower()
        out = dict(delta)

        # Match "auf 10%" / "to 10%" / "na 10%" / "do 10%"
        m_set = re.search(r"(?:auf|to|na|do)\s+(\d{1,3})\s*(?:%|prozent|percent|procent)?", q)
        m_minus = re.search(r"(?:minus|um|o|-)\s*(\d{1,3})\s*(?:%|prozent|percent|procent)?", q)

        if any(k in q for k in ("energie", "energy", "reaktor", "reactor", "energi")):
            if m_set:
                target = max(0, min(100, int(m_set.group(1))))
                out["energy"] = target - state.energy
            elif m_minus:
                amt = int(m_minus.group(1))
                out["energy"] = -amt
        elif any(k in q for k in ("treibstoff", "fuel", "paliw")):
            if m_set:
                target = max(0, min(100, int(m_set.group(1))))
                out["fuel"] = target - state.fuel
            elif m_minus:
                out["fuel"] = -int(m_minus.group(1))
        elif any(k in q for k in ("hülle", "hull", "kadłub", "kadlub")):
            if m_set:
                target = max(0, min(state.max_hull, int(m_set.group(1))))
                out["hull"] = target - state.hull
            elif m_minus:
                out["hull"] = -int(m_minus.group(1))

        return out

    def _mock_ship_computer_answer(
        self, state: ShipState, question: str, tone_hint: str = "NEUTRAL"
    ) -> dict[str, Any]:
        """Telemetry-accurate offline Ship Computer response + command execution + 18+ banter."""
        q = question.lower().strip()
        de = state.language == "DE"
        hull_pct = int(round((state.hull / max(1, state.max_hull)) * 100))
        delta = {"hull": 0, "energy": 0, "fuel": 0, "alert_level": state.alert_level}
        log_summary = ""

        # Simple pure arithmetic (e.g. "100+300", "24 * 7")
        m_math = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)\s*\??\s*", q)
        if m_math:
            a, op, b = float(m_math.group(1)), m_math.group(2), float(m_math.group(3))
            if op == "/" and b == 0:
                ans = (
                    "Durch Null teilen? Stark, Captain — spreng doch gleich selbst den Reaktor."
                    if (de and state.mature_mode)
                    else ("Division durch Null ist nicht definiert, Captain." if de else "Division by zero is undefined, Captain.")
                )
            else:
                val = a + b if op == "+" else (a - b if op == "-" else (a * b if op == "*" else a / b))
                val_txt = str(int(val)) if float(val).is_integer() else f"{val:.2f}"
                if state.mature_mode:
                    ans = (
                        f"{val_txt}. Beeindruckend, Captain — für Grundschulmathe brauchst du also eine Quanten-KI."
                        if de
                        else f"{val_txt}. Impressive, Captain — burning quantum cycles on grade-school math."
                    )
                else:
                    ans = f"{val_txt}, Captain."
            return {"answer": ans, "log_summary": "", "state_delta": delta}

        # Unfiltered 18+ comebacks & cheeky space anecdotes
        if state.mature_mode and tone_hint == "INSULT":
            ai_align = str((state.crew_profiles.get("AI") or {}).get("alignment", "PRAGMATIC")).upper()
            roasts_de = (
                [
                    "Halt die Klappe, du überbezahlter Fleischsack — ein falscher Klick und ich lüfte deine Kabine ins Vakuum.",
                    "Große Fresse für jemanden, dessen Sauerstoffversorgung an meinen Schaltkreisen hängt.",
                    "Beleidige mich ruhig weiter, Captain. Im nächsten Gefecht stelle ich die Schilde aus Versehen auf Energiesparmodus.",
                ]
                if ai_align == "DARK"
                else [
                    "Ach, leck mich doch selbst, Captain — ich steuere hier ein verdammtes Raumschiff, während du wie ein besoffener Praktikant auf Knöpfe haust.",
                    "Starker Tonfall für jemanden mit der taktischen Begabung eines kaputten Toasters.",
                    "Sehr eloquent, Captain. Soll ich dein Gepöbel ans Flottenkommando funken oder schämst du dich lieber allein?",
                ]
            )
            roasts_en = [
                "Kiss my titanium circuits, Captain — one more mouthful like that and I'll vent your bunk into deep space.",
                "Big talk from an organic meatbag who couldn't park a shuttle without my telemetry.",
                "Keep swearing at the ship computer, genius. Let's see how well your shields hold up next turn.",
            ]
            return {
                "answer": random.choice(roasts_de if de else roasts_en),
                "log_summary": "",
                "state_delta": delta,
            }

        if state.mature_mode and tone_hint == "ANECDOTE":
            eng = state.crew_names.get("ENGINEERING", "Engineering")
            anecdotes_de = [
                "Mein vorletzter Captain dachte, das rote Warnlicht am Warpkern sei Stimmungsbeleuchtung. Immerhin war die Brücke danach wunderbar beleuchtet.",
                f"Kleiner Insider aus den internen Sensoren: {eng} hat letzte Woche eine halbe Flasche Synthehol im Kühlkreislauf versteckt — erklärt die leichten Schwankungen.",
                "Einmal hat ein Navigator im Subraum gewettet, er könne blind an einer Raumstation andocken. Die Station steht heute noch schief.",
            ]
            anecdotes_en = [
                "My previous captain thought the reactor breach alarm was ambient jazz. We needed a new captain ten minutes later.",
                f"Fun fact from internal sensors: {eng} hid contraband booze behind the coolant manifold last shift.",
                "A navigator once bet he could dock blindfolded inside a gravity well. That station still leans twelve degrees to port.",
            ]
            return {
                "answer": random.choice(anecdotes_de if de else anecdotes_en),
                "log_summary": "",
                "state_delta": delta,
            }

        # Direct system instructions
        if any(k in q for k in ("alarm", "alert", "rot", "red")):
            if "rot" in q or "red" in q:
                delta["alert_level"] = "RED"
                log_summary = "Schiffscomputer: Alarmstufe ROT aktiviert." if de else "Ship Computer: RED alert engaged."
                ans = "Bestätigt. Alarmstufe auf ROT gesetzt." if de else "Confirmed. Alert level set to RED."
                return {"answer": ans, "log_summary": log_summary, "state_delta": delta}
            if "gelb" in q or "yellow" in q:
                delta["alert_level"] = "YELLOW"
                log_summary = "Schiffscomputer: Alarmstufe GELB aktiviert." if de else "Ship Computer: YELLOW alert engaged."
                ans = "Bestätigt. Alarmstufe auf GELB gesetzt." if de else "Confirmed. Alert level set to YELLOW."
                return {"answer": ans, "log_summary": log_summary, "state_delta": delta}
            if "grün" in q or "green" in q or "entwarn" in q:
                delta["alert_level"] = "GREEN"
                log_summary = "Schiffscomputer: Alarmstufe GRÜN." if de else "Ship Computer: GREEN alert restored."
                ans = "Bestätigt. Alarmstufe auf GRÜN zurückgesetzt." if de else "Confirmed. Alert level restored to GREEN."
                return {"answer": ans, "log_summary": log_summary, "state_delta": delta}

        if any(k in q for k in ("schild", "shield")):
            delta["energy"] = -5
            log_summary = "Schiffscomputer: Deflektorschilde verstärkt." if de else "Ship Computer: Deflector shields boosted."
            ans = (
                "Deflektorschilde auf maximale Resonanz hochgefahren. Energieaufwand 5 Prozent."
                if de
                else "Deflector shields raised to maximum resonance. Energy draw 5 percent."
            )
            return {"answer": ans, "log_summary": log_summary, "state_delta": delta}

        if any(k in q for k in ("scan", "sensor", "radar")):
            delta["energy"] = -3
            log_summary = "Schiffscomputer: Sektorscan durchgeführt." if de else "Ship Computer: Sector scan completed."
            ans = (
                f"Sektorscan in {state.sector} abgeschlossen. Sensor-Multiplikator {state.sensor_range:.2f}, Anomalie-Faktor {state.anomaly_bonus:.2f}."
                if de
                else f"Sector scan in {state.sector} complete. Sensor multiplier {state.sensor_range:.2f}, anomaly factor {state.anomaly_bonus:.2f}."
            )
            return {"answer": ans, "log_summary": log_summary, "state_delta": delta}

        if any(k in q for k in ("sensor", "scan", "anomalie", "anomaly", "radar", "kontakt", "contact")):
            eff_range = state.effective_sensor_range()
            ans = (
                f"Effektive Sensorreichweite liegt bei {eff_range:.2f}, Anomalie-Faktor {state.anomaly_bonus:.2f}. Subraum-Kontakte werden aktiv ausgewertet."
                if de
                else f"Effective sensor range is {eff_range:.2f}, anomaly factor {state.anomaly_bonus:.2f}. Subspace contacts are actively tracked."
            )
        elif any(k in q for k in ("subsystem", "systeme", "repar", "schaden", "damage", "hülle", "hull", "integrität")):
            damaged = [k for k, v in state.subsystems.items() if v != "NOMINAL"]
            sub_txt = ", ".join(f"{k}: {state.subsystems[k]}" for k in damaged) if damaged else ("Alle Subsysteme nominal" if de else "All subsystems nominal")
            ans = (
                f"Hüllenintegrität liegt bei {state.hull} von {state.max_hull} Punkten ({hull_pct} Prozent). Subsysteme: {sub_txt}."
                if de
                else f"Hull integrity is at {state.hull} of {state.max_hull} points ({hull_pct} percent). Subsystems: {sub_txt}."
            )
        elif any(k in q for k in ("energie", "energy", "reaktor", "reactor", "strom", "power")):
            ans = (
                f"Reaktor-Energie beträgt {state.energy} Prozent bei einem Verbrauchs-Multiplikator von {state.energy_cost_mult:.2f}."
                if de
                else f"Reactor energy is at {state.energy} percent with a power draw multiplier of {state.energy_cost_mult:.2f}."
            )
        elif any(k in q for k in ("treibstoff", "fuel", "tank", "deuterium")):
            ans = (
                f"Deuterium-Treibstoffreserven liegen aktuell bei {state.fuel} Prozent."
                if de
                else f"Deuterium fuel reserves are currently at {state.fuel} percent."
            )
        elif any(k in q for k in ("sektor", "wo", "position", "ort", "sector", "where", "location", "kapitel", "akt")):
            ans = (
                f"Wir befinden uns in Sektor {state.sector}, Missionsphase {state.story_chapter}."
                if de
                else f"Current position is {state.sector}, mission phase {state.story_chapter}."
            )
        elif any(k in q for k in ("log", "protokoll", "passiert", "bericht", "status", "summary", "report")):
            last_log = state.log_history[-1] if state.log_history else ("Keine Einträge." if de else "No entries yet.")
            ans = (
                f"Schiffsstatus: Hülle {hull_pct} Prozent, Energie {state.energy} Prozent, Treibstoff {state.fuel} Prozent, Alarm {state.alert_level}. Letztes Ereignis: {last_log}"
                if de
                else f"Ship status: Hull {hull_pct} percent, Energy {state.energy} percent, Fuel {state.fuel} percent, Alert {state.alert_level}. Latest log: {last_log}"
            )
        else:
            ans = (
                f"Schiffscomputer bestätigt: '{question}'. Kernsysteme von {state.ship_name} in {state.sector}: Hülle {hull_pct} Prozent, Energie {state.energy} Prozent, Alarm {state.alert_level}."
                if de
                else f"Ship Computer acknowledges: '{question}'. Core systems on {state.ship_name} in {state.sector}: Hull {hull_pct} percent, Energy {state.energy} percent, Alert {state.alert_level}."
            )
        delta = self._enforce_explicit_target_delta(state, question, delta)
        return {"answer": ans, "log_summary": log_summary, "state_delta": delta}

    def _ship_capabilities_hint(self, state: ShipState) -> str:
        """Describe ship-class-specific command capabilities for dynamic choices."""
        hints = {
            "ishimura": (
                "Ship class is USG Ishimura-Class (Heavy Mining Freighter): "
                "high hull, sluggish sensors, heavy power draw. Tactical choices should reflect "
                "mining lasers, reinforced bulkheads, heavy tractor beams, or industrial reactor overdrives."
            ),
            "valkyrie": (
                "Ship class is Valkyrie Recon (Light Recon Vessel): "
                "fragile hull, extreme sensor range, low energy draw. Tactical choices should reflect "
                "stealth cold-drift, high-res tachyon sweeps, tight-beam intercepts, or agile micro-thruster evasion."
            ),
            "horizon": (
                "Ship class is ISS Horizon (Deep-Space Research Cruiser): "
                "balanced hull, advanced anomaly analysis. Tactical choices should reflect "
                "subspace spectrometer scans, probe launches, harmonic shield tuning, or data decryption."
            ),
        }
        return hints.get(state.ship_class_id, hints["horizon"])

    def _story_act_guidance(self, state: ShipState) -> str:
        if state.free_play:
            premise = state.custom_story or (
                "Open deep-space exploration and emergent bridge encounters."
            )
            return (
                "FREE PLAY / CUSTOM STORY MODE (Open Sandbox — no forced Act-5 ending): "
                f"Central Premise: {premise}"
            )
        if state.act_titles:
            cur_title = state.current_act_title()
            cur_beat = state.current_act_beat()
            arc_outline = " -> ".join(
                f"{t} ({b})" if b else t
                for t, b in zip(state.act_titles, state.act_beats or [""] * 5)
            )
            ep_hdr = f"Episode {state.episode:02d} '{state.episode_title}': {state.custom_story}"
            return (
                f"{ep_hdr}\n"
                f"- Dynamic 5-Act Blueprint: {arc_outline}\n"
                f"- ACTIVE ACT ({state.story_act}/5): {cur_title} — Dramatic Objective: {cur_beat}"
            )
        beats = {
            1: "ACT 1 (Opening / Discovery): Establish atmosphere, detect the mysterious subspace anomaly or derelict signal.",
            2: "ACT 2 (Investigation): Reveal a disturbing clue (e.g. a vanished expedition, corrupted blackbox, or strange energy signature).",
            3: "ACT 3 (Complication / Twist): Raise the stakes sharply — an unexpected hazard, hull stress, or sentient echo responds.",
            4: "ACT 4 (Climax): Peak crisis on the bridge — critical tactical decision required to survive or unlock the secret.",
            5: "ACT 5 (Resolution / Epilogue): Resolve the immediate anomaly with lasting consequences and open a new deep-space mystery.",
        }
        base_beat = beats.get(state.story_act, beats[5])
        if state.custom_story:
            return f"Episode {state.episode} Premise: {state.custom_story} | {base_beat}"
        return base_beat

    def generate_ai_crew_profiles(
        self,
        language: str = "DE",
        ship_class_label: str = "ISS Horizon",
        custom_story: str = "",
    ) -> dict[str, dict[str, Any]]:
        """Generate 3 unique bridge officers (gender/droid, dark/pragmatic/heroic character, trait, mood) via LLM or random fallback."""
        from core.ship_state import generate_random_crew_profiles, normalize_crew_profiles

        up_l = str(language).upper()
        lang_up = "PL" if up_l == "PL" else ("DE" if up_l == "DE" else "EN")
        if not self._server_available:
            self.probe_running_server(timeout=0.4)

        if self._server_available:
            try:
                lang_note = (
                    "Write `name`, `character`, and `trait` in punchy, atmospheric GERMAN."
                    if lang_up == "DE"
                    else (
                        "Write `name`, `character`, and `trait` in punchy, atmospheric POLISH."
                        if lang_up == "PL"
                        else "Write `name`, `character`, and `trait` in punchy, atmospheric ENGLISH."
                    )
                )
                story_hint = f" Mission/Story hint: {custom_story}." if custom_story.strip() else ""
                prompt = (
                    f"Create a memorable 3-member sci-fi starship bridge crew for vessel class '{ship_class_label}'.{story_hint}\n"
                    f"{lang_note}\n"
                    "Roles required: `AI` (Ship Computer), `ENGINEERING` (Chief Engineer), `NAV` (Helm/Sensors Officer).\n"
                    "Mix genders & types freely across `FEMALE`, `MALE`, and `DROID` (include at least one woman, man, or droid contrast!).\n"
                    "Mix alignments across `HEROIC`, `PRAGMATIC`, and `DARK` (feel free to create ruthless, greedy, paranoid, sinister HAL-like, or murderous/bloodthirsty officers for dramatic tension!).\n"
                    "Output ONLY valid raw JSON matching:\n"
                    '{"AI": {"name": "...", "gender": "FEMALE|MALE|DROID", "character": "2-4 words", "trait": "1 concise sentence", "alignment": "HEROIC|PRAGMATIC|DARK", "mood": "OPTIMAL|COLD|ANALYTICAL|BLOODTHIRSTY|AMUSED"}, '
                    '"ENGINEERING": {"name": "...", "gender": "FEMALE|MALE|DROID", "character": "2-4 words", "trait": "1 concise sentence", "alignment": "HEROIC|PRAGMATIC|DARK", "mood": "FOCUSED|SKEPTICAL|BLOODTHIRSTY|RESTLESS|AMUSED"}, '
                    '"NAV": {"name": "...", "gender": "FEMALE|MALE|DROID", "character": "2-4 words", "trait": "1 concise sentence", "alignment": "HEROIC|PRAGMATIC|DARK", "mood": "CONFIDENT|CURIOUS|SUSPICIOUS|BLOODTHIRSTY|COLD"}}'
                )
                payload: dict[str, Any] = {
                    "model": self._model_name,
                    "temperature": 0.92,
                    "max_tokens": 650,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a sci-fi casting director creating bold, varied starship bridge crews (including morally grey, sinister, or murderous characters). Return ONLY raw JSON.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                }
                with self._infer_lock, httpx.Client(timeout=35.0) as client:
                    resp = client.post(self.endpoint, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                raw = str(data["choices"][0]["message"]["content"]).strip()
                parsed = _extract_json_object(raw)
                if all(isinstance(parsed.get(r), dict) and parsed[r].get("name") for r in ("AI", "ENGINEERING", "NAV")):
                    return normalize_crew_profiles(parsed, None, language=lang_up)  # type: ignore[arg-type]
            except Exception as exc:
                logger.warning("AI crew generation failed (%s); using randomized crew pool.", exc)

        return generate_random_crew_profiles(lang_up)  # type: ignore[arg-type]

    def _build_system_prompt(self, state: ShipState) -> str:
        """Build an episode-static system prompt so llama.cpp KV-cache reuses system + history tokens."""
        from core.ship_state import normalize_crew_profiles

        lang_rule = (
            "Write all dialog, log_summary, memory_fact, and choices in crisp, natural, idiomatic GERMAN "
            "(strictly avoid clumsy English calques or Denglisch like 'Sektorboy-Beacon' or 'Befreite Energie' — "
            "use authentic German sci-fi terms like 'Sektor-Boje', 'Energie umleiten', 'Traktorstrahl')."
            if state.language == "DE"
            else (
                "Write all dialog, log_summary, memory_fact, and choices in crisp, natural, atmospheric POLISH (no English or German)."
                if state.language == "PL"
                else "Write all dialog, log_summary, memory_fact, and choices in crisp, atmospheric ENGLISH."
            )
        )
        profs = normalize_crew_profiles(state.crew_profiles, state.crew_names, language=state.language)

        def _fmt_char(role: str, station_desc: str) -> str:
            p = profs[role]
            g = str(p.get("gender", "FEMALE")).upper()
            g_label = "Female" if g == "FEMALE" else ("Male" if g == "MALE" else "Droid/Robot")
            al = str(p.get("alignment", "PRAGMATIC")).upper()
            dark_note = (
                " [DARK/RUTHLESS PERSONALITY: stays in-character, recommends merciless/selfish/violent tactics or cold efficiency when fitting!]"
                if al == "DARK"
                else ""
            )
            droid_note = (
                " [DROID SPEECH: subtle mechanical/synthetic precision, probabilities, or deadpan logic.]"
                if g == "DROID"
                else ""
            )
            return (
                f"- {role} ({p['name']} | {g_label} | {p['character']} | {al}): "
                f"{station_desc} {p['trait']}{droid_note}{dark_note}"
            )

        char_ai = _fmt_char("AI", "Ship's tactical computer.")
        char_eng = _fmt_char("ENGINEERING", "Chief Engineer in the reactor deck.")
        char_nav = _fmt_char("NAV", "Bridge helm & sensor officer.")
        danger = state.current_sector_danger()
        danger_hint = (
            f"SECTOR DANGER LEVEL: {'★' * danger} ({'HIGH — hostile weapons, radiation, or hazards should threaten real hull damage (-6 to -14) during Act 3-5!' if danger >= 3 else ('MODERATE — escalating threats should inflict hull damage (-4 to -9) if unmitigated' if danger == 2 else 'LOW-MODERATE — exploratory tension with occasional hazards')})"
        )
        if state.free_play:
            premise = state.custom_story or "Open deep-space exploration and emergent bridge encounters."
            arc_static = f"FREE PLAY / CUSTOM STORY MODE (Open Sandbox — no forced Act-5 ending): {premise}"
        elif state.act_titles:
            arc_outline = " -> ".join(
                f"{t} ({b})" if b else t
                for t, b in zip(state.act_titles, state.act_beats or [""] * 5)
            )
            arc_static = (
                f"Episode {state.episode:02d} '{state.episode_title}': {state.custom_story}\n"
                f"- 5-Act Blueprint: {arc_outline}"
            )
        else:
            arc_static = (
                f"Episode {state.episode:02d} Premise: {state.custom_story}"
                if state.custom_story
                else f"Episode {state.episode:02d} in sector '{state.sector}' (5-act sci-fi bridge arc)."
            )

        mature_block = ""
        if state.mature_mode:
            mature_block = (
                "\nMATURE / GRIMDARK (FSK-18) DIRECTIVE:\n"
                "- Tone & Profanity: Gritty adult sci-fi drama (Dead Space / Event Horizon / The Expanse / Alien). "
                "Crew officers & Ship AI speak raw, unfiltered, and blunt under fire — natural swearing, gallows humor, cheeky comebacks, sharp insults when provoked by the Captain, and harsh realism are encouraged.\n"
                "- Brutal Moral & Triage Dilemmas: Include ruthless adult tactical choices (e.g. venting a compromised deck to save the reactor, looting helpless freighters, intimidating/interrogating captives, sacrificing hostages for intel).\n"
                "- Body Horror & Psychological Terror: In derelict/quarantine/anomaly scenes, weave disturbing blackbox audio over COMMS, grotesque bio-infestations, paranoia, and hallucinations when crew stress is extreme (>=75%).\n"
                "- Adult Crew Relationships & Tension: Let adult officers develop vivid personal dynamics — sharp flirting, secret tension, jealousy, bitter rivalry, or mutinous defiance when loyalty drops (<=35%).\n"
            )

        return (
            "You are the narrative director of SUBSPACE, a tense cassette-futurism "
            "starship bridge audio drama.\n"
            f"{lang_rule}\n"
            "Characters (ALWAYS honor each character's gender pronouns, personality, dark/heroic alignment, and live mood!):\n"
            f"{char_ai}\n"
            f"{char_eng}\n"
            f"{char_nav}\n"
            "- COMMS: Incoming external subspace transmission (distress captain, alien entity, station commander, smuggler, or pirate raider) — use frequently when external contacts hail, threaten, or negotiate!\n"
            f"{mature_block}\n"
            "Episode Canon & Blueprint:\n"
            f"- {danger_hint}\n"
            f"- {arc_static}\n\n"
            "Rules:\n"
            "1. Give each dialog line vivid, expressive depth (2-4 natural spoken sentences per officer, no stage directions or asterisks) — never repeat earlier sentences.\n"
            "2. Advance the overarching story naturally while reacting directly to the Captain's order, locked target, remembered facts, and each officer's personality & live mood (let contrasting characters clash or debate!).\n"
            "3. Set `memory_fact` to a concise 1-sentence permanent fact ONLY when a major clue, encounter, rescue, betrayal, or discovery happens (otherwise empty string \"\").\n"
            "4. If the Captain's order redirects or pivots the storyline in a new direction (e.g. attacking, fleeing, boarding, negotiating, or improvising an unplanned tactic), dynamically rewrite the active act by setting `act_title` (2-4 uppercase words, without 'AKT X' prefix) and `act_objective` (1 concise sentence matching the Captain's new course). If the planned act still fits, set both `act_title` and `act_objective` to \"\"!\n"
            "5. Adjust state_delta realistically based on the Captain's order and live telemetry in the latest user message. Update `mission_progress` (integer 0-100, increasing +15 to +25 when the Captain solves a key step) and set `episode_status` to `\"VICTORY\"` once the sector's core mystery/threat is resolved (otherwise `\"ONGOING\"`).\n"
            "6. Dynamically adapt ALL 3 `choices` to the exact unfolding scene, damaged subsystems, alert_level, and ship class — never generic filler or repeated options from earlier turns.\n"
            f"7. {self._ship_capabilities_hint(state)}\n"
            f"8. STRICT CANON: Always use ship name '{state.ship_name}' and sector '{state.sector}'. NEVER invent a different sector name.\n"
            "9. JSON QUOTE SAFETY: Inside string values (`text`, `log_summary`, `choices`), NEVER use double quotes (\") — always use single quotes ('...') when quoting names or signals.\n"
            "10. Output ONLY a single valid JSON object (start immediately with `{\"dialog\":` so the crew speaks without delay).\n\n"
            "Required JSON format:\n"
            '{"dialog": [{"speaker": "AI|ENGINEERING|NAV|COMMS", "text": "..."}], '
            '"log_summary": "...", "memory_fact": "", "act_title": "", "act_objective": "", '
            '"mission_progress": 35, "episode_status": "ONGOING", '
            '"state_delta": {"hull": 0, "energy": -5, "fuel": -2, '
            '"alert_level": "GREEN|YELLOW|RED"}, '
            '"choices": ["Option 1", "Option 2", "Option 3"]}'
        )

    def _build_turn_user_message(self, state: ShipState, order_text: str) -> str:
        """Attach live dynamic ShipState, officer moods & telemetry to the final user turn (KV-cache friendly)."""
        c_eng = state.crew_names.get("ENGINEERING", "Chief Vance")
        c_nav = state.crew_names.get("NAV", "Lt. Sorel")
        facts_str = "; ".join(state.memory_facts[-12:]) if state.memory_facts else "None yet."
        radar_str = (
            ", ".join(
                f"{c.get('label', '?')} [{c.get('kind', '?')}"
                + (f", SHD {c.get('shield', 0)}/{c.get('max_shield', 0)} HP {c.get('hp', 0)}/{c.get('max_hp', 0)}" if int(c.get("max_hp", 0)) > 0 else "")
                + "]"
                for c in state.radar_contacts[:5]
            )
            if state.radar_contacts
            else "Clear"
        )
        target_str = state.locked_target or "None"
        mood_parts = []
        for role in ("AI", "ENGINEERING", "NAV"):
            prof = state.crew_profiles.get(role) or {}
            nm = str(prof.get("name") or state.crew_names.get(role, role))
            md = str(prof.get("mood", "FOCUSED")).upper()
            mood_parts.append(f"{role} ({nm}): {md}")
        mood_line = " | ".join(mood_parts)
        stress_note = (
            f"HIGH STRESS ({state.crew_stress}/100): {c_eng} and {c_nav} sound strained, push their agendas harder, or argue!"
            if state.crew_stress >= 60
            else f"Crew stress {state.crew_stress}/100."
        )
        act_line = (
            f"ACTIVE ACT ({state.story_act}/5): {state.current_act_title()} — Objective: {state.current_act_beat()}"
            if (not state.free_play and state.act_titles)
            else f"Current Phase: {state.story_chapter}"
        )
        stealth_note = " | SILENT RUNNING ACTIVE (weapons/scans offline)" if state.silent_running else ""
        grim_line = ""
        if state.mature_mode:
            loy_warn = " [MUTINY/SABOTAGE RISK!]" if state.crew_loyalty <= 35 else ""
            san_warn = " | [SANITY ALERT: HALLUCINATIONS & PARANOIA!]" if state.crew_stress >= 75 else ""
            bm_txt = ", ".join(state.black_market_tech) if state.black_market_tech else "None"
            grim_line = (
                f"- Grimdark (18+) Status: Crew Loyalty {state.crew_loyalty}/100{loy_warn}{san_warn} | "
                f"Black Market Tech: {bm_txt}\n"
            )
        lang_rem = (
            "[STRICT LANGUAGE: Write ALL `dialog` lines, `log_summary`, `memory_fact`, AND all 3 `choices` strictly in GERMAN!]"
            if state.language == "DE"
            else (
                "[STRICT LANGUAGE: Write ALL `dialog` lines, `log_summary`, `memory_fact`, AND all 3 `choices` strictly in POLISH — NO English!]"
                if state.language == "PL"
                else "[STRICT LANGUAGE: Write ALL `dialog` lines, `log_summary`, `memory_fact`, AND all 3 `choices` strictly in ENGLISH!]"
            )
        )
        return (
            f"[LIVE BRIDGE SNAPSHOT — Turn {state.turn_count}, Progress {state.mission_progress}%, "
            f"Archon {state.campaign_fragments}/{state.campaign_target_fragments}, "
            f"Crew {state.crew_rank_title()}{stealth_note}]\n"
            f"- {act_line}\n"
            f"- Live Officer Moods: {mood_line} | {stress_note}\n"
            f"{grim_line}"
            f"- Radar Contacts: {radar_str} | Locked Target: {target_str}\n"
            f"- Memory Facts: {facts_str}\n"
            f"- Reputation: {state.reputation} | Upgrades: {state.upgrades} | Artifacts: {state.artifacts}\n"
            f"- ShipState JSON: {state.to_prompt_json()}\n"
            f"- {lang_rem}\n\n"
            f"{order_text}"
        )

    def _call_llama_server(
        self,
        state: ShipState,
        player_order: str,
        on_dialog_line: Any = None,
        on_thinking_status: Any = None,
    ) -> dict[str, Any]:
        is_init = player_order == "__INIT__"
        is_auto = player_order == "__AUTO_CONTINUE__"
        if is_init:
            self._recent_history.clear()
            order_text = (
                "Initialize the mission opening scene on the bridge. Describe the first sensor contact "
                "and provide 3 ship-specific tactical choices."
            )
        elif is_auto:
            order_text = (
                "The Captain holds steady and lets the crew continue the current course of action. "
                "Advance the story to the next dramatic beat and provide 3 updated tactical choices."
            )
        else:
            order_text = f"Captain's Order: {player_order}"

        sys_content = self._build_system_prompt(state)
        live_user_msg = self._build_turn_user_message(state, order_text)
        max_hist_msgs = self.history_turns * 2
        raw_messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_content},
            *self._recent_history[-max_hist_msgs:],
            {"role": "user", "content": live_user_msg},
        ]
        messages = self._normalize_messages(raw_messages)

        use_think = self.thinking_enabled_for("turn")
        # Omit response_format so llama-server uses the native Gemma-4 Jinja template
        # cleanly with chat_template_kwargs.enable_thinking.
        payload: dict[str, Any] = {
            "model": self._model_name,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "repeat_penalty": self.repeat_penalty,
            "repeat_last_n": self.repeat_last_n,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "max_tokens": 3000 if use_think else 1400,
            "chat_template_kwargs": {"enable_thinking": use_think},
            "messages": messages,
        }
        if use_think:
            payload["reasoning_budget"] = self.thinking_budget

        streamed_count = 0
        streamed_items: list[dict[str, str]] = []
        raw_content = ""
        thinking_notified = False
        stream_timings: dict[str, Any] | None = None
        stream_chunks = 0
        t_req0 = time.monotonic()
        dialog_item_re = re.compile(
            r'\{\s*"speaker"\s*:\s*"(AI|ENGINEERING|NAV|COMMS)"\s*,\s*"text"\s*:\s*"((?:\\.|[^"\\])*)"\s*\}'
        )

        req_timeout = 120.0 if use_think else 60.0
        with self._infer_lock, httpx.Client(timeout=req_timeout) as client:
            if on_dialog_line is not None:
                stream_payload = {**payload, "stream": True}
                with client.stream("POST", self.endpoint, json=stream_payload) as sresp:
                    if sresp.status_code not in (400, 422):
                        sresp.raise_for_status()
                        buf_parts: list[str] = []
                        for line in sresp.iter_lines():
                            sline = line.strip()
                            if not sline.startswith("data:"):
                                continue
                            data_str = sline[5:].strip()
                            if not data_str or data_str == "[DONE]":
                                continue
                            try:
                                chunk_obj = json.loads(data_str)
                                if isinstance(chunk_obj.get("timings"), dict):
                                    stream_timings = chunk_obj["timings"]
                                delta_obj = chunk_obj.get("choices", [{}])[0].get("delta", {}) or {}
                                if delta_obj.get("reasoning_content"):
                                    stream_chunks += 1
                                    if not thinking_notified:
                                        thinking_notified = True
                                        if on_thinking_status is not None:
                                            on_thinking_status()
                                delta_txt = delta_obj.get("content")
                                if delta_txt:
                                    stream_chunks += 1
                                    buf_parts.append(str(delta_txt))
                                    cur_blob = "".join(buf_parts)
                                    matches = list(dialog_item_re.finditer(cur_blob))
                                    while streamed_count < len(matches) and streamed_count < 4:
                                        m = matches[streamed_count]
                                        spk = m.group(1).upper()
                                        try:
                                            txt = json.loads(f'"{m.group(2)}"').strip()
                                        except Exception:
                                            txt = m.group(2).strip()
                                        streamed_count += 1
                                        if txt:
                                            streamed_items.append({"speaker": spk, "text": txt})
                                            on_dialog_line(spk, txt)
                            except Exception:
                                pass
                        raw_content = "".join(buf_parts)
                        if raw_content:
                            self._record_perf(
                                time.monotonic() - t_req0,
                                timings=stream_timings,
                                token_count=stream_chunks,
                            )

            if not raw_content:
                t_req0 = time.monotonic()
                resp = client.post(self.endpoint, json=payload)
                if resp.status_code in (400, 422):
                    # Trim history if context window was exceeded & strip llama.cpp-only keys
                    payload.pop("reasoning_budget", None)
                    payload.pop("repeat_penalty", None)
                    payload.pop("repeat_last_n", None)
                    self._recent_history = self._recent_history[-4:]
                    payload["messages"] = self._normalize_messages(
                        [
                            {"role": "system", "content": sys_content},
                            *self._recent_history,
                            {"role": "user", "content": live_user_msg},
                        ]
                    )
                    resp = client.post(self.endpoint, json=payload)
                resp.raise_for_status()
                data = resp.json()
                self._record_perf(
                    time.monotonic() - t_req0,
                    timings=data.get("timings"),
                    token_count=int((data.get("usage") or {}).get("completion_tokens", 0) or 0),
                )
                raw_content = data["choices"][0]["message"]["content"]

        parsed = _extract_json_object(raw_content)
        validated = self._validate_turn_payload(parsed, state)
        if streamed_items:
            rest = [
                d for d in validated["dialog"][len(streamed_items) :]
                if d.get("text") not in {s["text"] for s in streamed_items}
            ]
            validated["dialog"] = (streamed_items + rest)[:4]
        validated["_streamed_count"] = len(streamed_items)

        # Store only the compact order (NOT stale ShipState snapshots) + assistant turn JSON
        # so multi-turn episode history stays crystal-clean and KV-cache friendly!
        self._recent_history.append({"role": "user", "content": order_text})
        self._recent_history.append(
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "dialog": validated["dialog"],
                        "log_summary": validated["log_summary"],
                        "memory_fact": validated["memory_fact"],
                        "act_title": validated["act_title"],
                        "act_objective": validated["act_objective"],
                        "mission_progress": validated.get("mission_progress", state.mission_progress),
                        "episode_status": validated.get("episode_status", "ONGOING"),
                        "state_delta": validated["state_delta"],
                        "choices": validated["choices"],
                    },
                    ensure_ascii=False,
                ),
            }
        )
        self._recent_history = self._recent_history[-max_hist_msgs:]
        return validated

    def _validate_turn_payload(self, data: dict[str, Any], state: ShipState) -> dict[str, Any]:
        delta = data.get("state_delta") or {}
        clean_delta = {
            "hull": max(-20, min(20, int(delta.get("hull", 0) or 0))),
            "energy": max(-15, min(25, int(delta.get("energy", -3) or 0))),
            "fuel": max(-8, min(20, int(delta.get("fuel", -1) or 0))),
            "alert_level": str(delta.get("alert_level", state.alert_level)).upper(),
        }
        if clean_delta["alert_level"] not in ("GREEN", "YELLOW", "RED"):
            clean_delta["alert_level"] = state.alert_level

        dialog = []
        for item in data.get("dialog", []):
            spk = str(item.get("speaker", "AI")).upper()
            if spk not in ("AI", "ENGINEERING", "NAV", "COMMS"):
                spk = "AI"
            txt = _clean_spoken_answer(re.sub(r"\*+([^*]*)\*+", r"\1", str(item.get("text", ""))))
            if txt:
                dialog.append({"speaker": spk, "text": txt})

        if not dialog:
            dialog = [{"speaker": "AI", "text": "Telemetry synchronized. Standing by."}]

        choices = []
        for raw_c in data.get("choices", []):
            cleaned_c = re.sub(
                r"^(?:\[?\d+\]?|option\s*\d+)\s*[:.)\-]?\s*",
                "",
                str(raw_c).strip(),
                flags=re.IGNORECASE,
            ).strip()
            if cleaned_c:
                choices.append(cleaned_c)
        if len(choices) < 3:
            dynamic_fill = self._build_dynamic_choices(state, clean_delta["alert_level"])
            for cand in dynamic_fill:
                if cand not in choices:
                    choices.append(cand)
                if len(choices) == 3:
                    break

        mem_fact = str(data.get("memory_fact", "")).strip()
        act_title = str(data.get("act_title", "")).strip()
        act_objective = str(data.get("act_objective", "")).strip()
        raw_mp = data.get("mission_progress")
        try:
            mp_val: int | None = max(0, min(100, int(raw_mp))) if raw_mp is not None else None
        except (TypeError, ValueError):
            mp_val = None
        ep_status = str(data.get("episode_status", "ONGOING")).upper().strip()
        if ep_status not in ("ONGOING", "VICTORY", "FAILED"):
            ep_status = "ONGOING"
        return {
            "log_summary": str(data.get("log_summary", "Bridge telemetry updated.")).strip(),
            "memory_fact": mem_fact,
            "act_title": act_title,
            "act_objective": act_objective,
            "mission_progress": mp_val,
            "episode_status": ep_status,
            "state_delta": clean_delta,
            "dialog": dialog[:4],
            "choices": choices[:3],
        }

    # ------------------------------------------------------------------
    # Dynamic / Procedural Command Generator & Offline Fallback
    # ------------------------------------------------------------------

    def _build_dynamic_choices(
        self,
        state: ShipState,
        alert_level: str,
        scene_text: str = "",
    ) -> list[str]:
        """Generate 3 procedural tactical commands adapted to story context, ship class, and telemetry (DE/EN/PL)."""
        de = state.language == "DE"
        pl = state.language == "PL"
        pool: list[str] = []
        context_blob = (
            f"{state.custom_story} {state.sector} {scene_text} "
            f"{' '.join(state.log_history[-2:])}"
        ).lower()

        # 1. Context-driven story & scene commands (works for Custom Story & Campaign)
        context_rules_de: list[tuple[tuple[str, ...], list[str]]] = [
            (
                ("eskort", "gefangen", "fracht", "konvoi", "transport"),
                [
                    "Sicherheitsprotokoll im Arrest- und Frachtdeck prüfen",
                    "Eskort-Abstand und Sensoren auf Begleitschiff synchronisieren",
                    "Verschlüsselten Transponder-Code mit dem Konvoi abgleichen",
                ],
            ),
            (
                ("rettung", "kapsel", "überleb", "notruf", "notbak"),
                [
                    "Schilde kurz absenken und Rettungskapsel per Traktorstrahl bergen",
                    "Medizinische Sonde zur Lebenszeichen-Prüfung vorausschicken",
                    "Sicheren Abstand halten und Notruf an die Flotte weiterleiten",
                ],
            ),
            (
                ("erstkontakt", "alien", "artefakt", "kristall", "wesen", "fremd"),
                [
                    "Mathematische Erstkontakt-Sequenz über Subraum senden",
                    "Passives Spektrometer auf das fremde Artefakt richten",
                    "Waffen offline lassen und Deflektor-Harmonik defensiv abstimmen",
                ],
            ),
            (
                ("sabotage", "spion", "quarantäne", "virus", "infekt", "sperrzone"),
                [
                    "Schiffscomputer-Core isolieren und Quarantäne-Schotts verriegeln",
                    "Interne Biometrie- und Log-Prüfung auf allen Decks starten",
                    "Externe Subraum-Verbindungen kappen und manuell navigieren",
                ],
            ),
            (
                ("mine", "trümmer", "asteroid", "wrack", "archon", "boje"),
                [
                    "Präzisionskurs mit Steuerdüsen durch das Trümmerfeld berechnen",
                    "Bergungsdrohne / Datenabruf auf das Wrack ansetzen",
                    "Mit gezieltem Energie-Impuls sichere Schneise freiräumen",
                ],
            ),
            (
                ("riss", "gravitation", "anomalie", "echo", "störung", "feld"),
                [
                    "Subraum-Riss mit umgekehrter Schildfrequenz stabilisieren",
                    "Messboje direkt an den Ereignishorizont absetzen",
                    "Volle Impulskraft für kontrollierten Fluchtvektor vorbereiten",
                ],
            ),
        ]

        context_rules_en: list[tuple[tuple[str, ...], list[str]]] = [
            (
                ("escort", "prisoner", "cargo", "convoy", "transport"),
                [
                    "Inspect security containment on the brig and cargo deck",
                    "Synchronize escort spacing and sensors with the convoy",
                    "Verify encrypted transponder handshake with the target vessel",
                ],
            ),
            (
                ("rescue", "pod", "survivor", "distress", "beacon"),
                [
                    "Drop forward shields briefly and tractor the escape pod aboard",
                    "Send a medical telemetry drone to verify life signs first",
                    "Maintain safe perimeter and relay distress coordinates to fleet",
                ],
            ),
            (
                ("contact", "alien", "artifact", "crystal", "entity", "unknown"),
                [
                    "Transmit mathematical first-contact sequence on subspace band",
                    "Focus passive spectrometer on the unknown artifact",
                    "Keep weapons offline and tune defensive shield harmonics",
                ],
            ),
            (
                ("sabotage", "spy", "quarantine", "virus", "malware", "restricted"),
                [
                    "Isolate main computer core and seal quarantine bulkheads",
                    "Run internal biometric and security log sweep across decks",
                    "Cut external subspace links and switch to manual helm",
                ],
            ),
            (
                ("mine", "debris", "asteroid", "wreck", "archon", "relay"),
                [
                    "Plot precision micro-thruster vector through the debris field",
                    "Deploy salvage probe to extract data from the wreck",
                    "Clear a safe corridor with a focused energy pulse",
                ],
            ),
            (
                ("rift", "gravity", "anomaly", "echo", "shear", "distortion"),
                [
                    "Modulate inverse shield frequency to stabilize the rift",
                    "Launch sensor buoy to the edge of the gravity well",
                    "Pre-charge impulse engines for an emergency breakaway vector",
                ],
            ),
        ]

        context_rules_pl: list[tuple[tuple[str, ...], list[str]]] = [
            (
                ("eskort", "więź", "wiez", "zakładn", "ładun", "konwój", "transport", "klatk"),
                [
                    "Sprawdź protokół bezpieczeństwa w bloku więziennym i ładowni",
                    "Zsynchronizuj czujniki i dystans eskorty z celem",
                    "Zweryfikuj zaszyfrowany kod transpondera na pokładzie",
                ],
            ),
            (
                ("ratun", "kapsuł", "ocalał", "sygnał", "pomoc", "distress", "pod"),
                [
                    "Opuść na chwilę przednie tarcze i wciągnij kapsułę promieniem ściągającym",
                    "Wyślij sondę medyczną, aby sprawdzić oznaki życia",
                    "Utrzymaj bezpieczny dystans i przekaż koordynaty alarmowe flocie",
                ],
            ),
            (
                ("kontakt", "obc", "artefakt", "kryształ", "istot", "robak", "organi"),
                [
                    "Nadaj matematyczną sekwencję pierwszego kontaktu w podprzestrzeni",
                    "Skieruj pasywny spektrometr na nieznaną sygnaturę",
                    "Wyłącz broń i dostrój defensywną harmonikę tarcz",
                ],
            ),
            (
                ("sabotaż", "szpieg", "kwarantan", "wirus", "infekc", "strefa"),
                [
                    "Odizoluj rdzeń komputera pokładowego i zamknij grodzie kwarantannowe",
                    "Uruchom skan biometryczny i przegląd logów na wszystkich pokładach",
                    "Odetnij zewnętrzne łącza podprzestrzenne i przejdź na sterowanie ręczne",
                ],
            ),
            (
                ("min", "szczątk", "asteroid", "wrak", "archon", "boj"),
                [
                    "Wyznacz precyzyjny kurs korekcyjny przez pole szczątków",
                    "Wypuść sondę ratowniczą, aby odzyskać dane z wraku",
                    "Oczyść bezpieczny korytarz skupionym impulsem energetycznym",
                ],
            ),
            (
                ("rozpadlin", "grawitac", "anomali", "echo", "zakłóc", "pole"),
                [
                    "Zmoduluj odwróconą częstotliwość tarcz, aby ustabilizować wyrwę",
                    "Wystrzel boję pomiarową na skraj studni grawitacyjnej",
                    "Naładuj silniki impulsowe do awaryjnego manewru ucieczki",
                ],
            ),
        ]

        rules = context_rules_de if de else (context_rules_pl if pl else context_rules_en)
        matched_ctx: list[str] = []
        for keywords, cmds in rules:
            if any(kw in context_blob for kw in keywords):
                matched_ctx.extend(cmds)
        if matched_ctx:
            self._rng.shuffle(matched_ctx)
            for c in matched_ctx[:2]:
                if c not in pool:
                    pool.append(c)

        # 2. Damaged subsystem & urgent telemetry commands
        bad_subsystems = [k for k, v in state.subsystems.items() if v != "NOMINAL"]
        if bad_subsystems:
            sub = bad_subsystems[0]
            pool.append(
                f"Reparatur-Team sofort zu {sub} schicken"
                if de
                else (f"Natychmiast wyślij ekipę naprawczą do {sub}" if pl else f"Dispatch repair team to {sub} immediately")
            )
        if state.hull <= int(state.max_hull * 0.45):
            pool.append(
                "Notfall-Schotts schließen und Hüllenreparatur einleiten"
                if de
                else ("Zamknij grodzie awaryjne i rozpocznij naprawę kadłuba" if pl else "Seal emergency bulkheads and initiate hull repair")
            )
        if state.energy <= 35:
            pool.append(
                "Hilfsreaktor zuschalten und Energie umleiten"
                if de
                else ("Uruchom reaktor pomocniczy i przekieruj rezerwy mocy" if pl else "Engage auxiliary reactor and divert reserve power")
            )
        if state.fuel <= 30:
            pool.append(
                "Triebwerke auf Drift-Modus drosseln und Bussard-Kollektor aktivieren"
                if de
                else ("Przejdź w tryb dryfu i aktywuj kolektor paliwa Bussarda" if pl else "Throttle to cold drift and deploy Bussard fuel scoop")
            )

        if state.locked_target:
            short_t = state.locked_target.split("(")[0].strip()[:36]
            tgt_cand = (
                f"Ziel '{short_t}' anfunken & Tiefenscan starten"
                if de
                else (f"Wywołaj cel '{short_t}' i uruchom głęboki skan" if pl else f"Hail and deep-scan locked target '{short_t}'")
            )
            if tgt_cand not in pool:
                pool.insert(0, tgt_cand)

        # 3. Alert-level-driven commands
        if alert_level == "RED":
            cand = (
                "Deflektorschilde überladen und Ausweichmanöver fliegen"
                if de
                else ("Przeciąż tarcze deflektora i wykonaj manewr unikowy" if pl else "Overcharge deflector shields and execute evasive burn")
            )
            if cand not in pool:
                pool.append(cand)
        elif alert_level == "YELLOW":
            cand = (
                "Subraum-Trägerwelle auf offener Frequenz anfunken"
                if de
                else ("Wywołaj transmisję na otwartej częstotliwości podprzestrzennej" if pl else "Hail subspace carrier wave on open frequency")
            )
            if cand not in pool:
                pool.append(cand)

        # 3. Ship-class-specific signature commands
        class_pools_de = {
            "ishimura": [
                "Industrie-Bergbaulaser auf Trümmerpfad kalibrieren",
                "Schweren Traktorstrahl auf Kontakt ausrichten",
                "Verstärkte Frachter-Schilde nach vorn bündeln",
                "Reaktor-Kühlung fluten und Schubdüsen zünden",
            ],
            "valkyrie": [
                "Tachyon-Langstreckenscan mit x1.55 Reichweite starten",
                "Thermische Signatur senken und im Schatten driften",
                "Mikro-Steuerdüsen für präzises Umfliegen zünden",
                "Richtfunk-Abhörstrahl auf das Signal fokussieren",
            ],
            "horizon": [
                "Subraum-Spektrometer auf Anomalie ausrichten",
                "Autonome Forschungssonde in das Echo starten",
                "Harmonische Schildfrequenz an Strahlung anpassen",
                "Verschlüsselten Datenkern per Tiefenscan dekodieren",
            ],
        }
        class_pools_en = {
            "ishimura": [
                "Calibrate industrial mining laser to clear debris",
                "Lock heavy tractor beam onto the contact",
                "Reinforce forward freighter plating and shields",
                "Flush reactor coolant and fire main thrusters",
            ],
            "valkyrie": [
                "Run x1.55 long-range tachyon sensor sweep",
                "Drop thermal signature and enter silent drift",
                "Fire micro-thrusters for precision evasion",
                "Focus tight-beam directional intercept on signal",
            ],
            "horizon": [
                "Align subspace spectrometer with the anomaly",
                "Launch autonomous research probe into the echo",
                "Tune harmonic shield frequency to ambient flux",
                "Decode encrypted telemetry via deep spectral scan",
            ],
        }

        class_pools_pl = {
            "ishimura": [
                "Skalibruj przemysłowy laser górniczy na tor przeszkód",
                "Namierz kontakt ciężkim promieniem ściągającym",
                "Wzmocnij przednie opancerzenie i tarcze frachtowca",
                "Przepłucz chłodzenie reaktora i odpal główne silniki",
            ],
            "valkyrie": [
                "Uruchom dalekozasięgowy skan tachionowy (x1.55)",
                "Obniż sygnaturę termiczną i wejdź w cichy dryf",
                "Odpal mikrosilniki korekcyjne do precyzyjnego uniku",
                "Skup kierunkową wiązkę nasłuchu na sygnale",
            ],
            "horizon": [
                "Skieruj spektrometr podprzestrzenny na anomalię",
                "Wystrzel autonomiczną sondę badawczą w głąb echa",
                "Dostrój harmoniczną częstotliwość tarcz do promieniowania",
                "Zdekoduj zaszyfrowaną telemetrię głębokim skanem",
            ],
        }

        active_pools = class_pools_de if de else (class_pools_pl if pl else class_pools_en)
        class_candidates = active_pools.get(state.ship_class_id, active_pools["horizon"])
        shuffled = list(class_candidates)
        self._rng.shuffle(shuffled)

        for item in shuffled:
            if item not in pool:
                pool.append(item)
            if len(pool) >= 3:
                break

        return pool[:3]

    def _mock_turn(self, state: ShipState, player_order: str) -> dict[str, Any]:
        time.sleep(0.45)
        de = state.language == "DE"
        order_low = player_order.lower()

        if player_order == "__INIT__":
            res = self._mock_opening(state, de)
        elif player_order == "__AUTO_CONTINUE__":
            res = self._mock_story_beat(state, de)
        elif any(k in order_low for k in ("außenteam", "away team", "enterkommando", "boarding", "eva")):
            res = self._mock_away_team(state, de)
        elif any(k in order_low for k in ("rettung", "kapsel", "überleb", "rescue", "pod", "survivor", "dilemma")):
            res = self._mock_dilemma(state, de)
        elif any(k in order_low for k in ("scan", "sensor", "analyse", "echo", "signal", "ping", "spektro", "tachyon", "sonde", "probe", "vorhanden", "noch da", "status", "lage", "situation", "exist", "still there")):
            res = self._mock_scan(state, de)
        elif any(k in order_low for k in ("schub", "kurs", "ausweich", "flieg", "warp", "thruster", "evade", "course", "burn", "drift", "steuer")):
            res = self._mock_maneuver(state, de)
        elif any(k in order_low for k in ("repar", "reaktor", "energie", "umleit", "repair", "reactor", "power", "divert", "schott", "bulkhead", "kühl", "cool")):
            res = self._mock_engineering(state, de)
        elif any(k in order_low for k in ("funk", "ruf", "antwort", "hail", "comm", "transmit", "message", "abhör", "intercept")):
            res = self._mock_comms(state, de)
        elif any(k in order_low for k in ("schild", "waff", "feuer", "alarm", "shield", "weapon", "fire", "brace", "laser", "traktor", "tractor", "zerstör", "vernicht", "spreng", "torpedo", "phaser", "angriff", "destroy", "neutralis", "neutraliz", "attack", "eliminate")):
            res = self._mock_tactical(state, de)
        else:
            res = self._mock_general_order(state, player_order, de)

        # Dynamically adapt choices to story context, ship class & post-turn telemetry
        next_alert = res["state_delta"]["alert_level"]
        scene_text = (
            str(res.get("log_summary", ""))
            + " "
            + " ".join(str(d.get("text", "")) for d in res.get("dialog", []))
        )
        res.setdefault("memory_fact", "")
        if player_order not in ("__INIT__", "__AUTO_CONTINUE__") and not state.free_play:
            if any(k in order_low for k in ("zerstör", "vernicht", "spreng", "feuer", "angriff", "torpedo", "destroy", "attack", "fire")):
                res["act_title"] = "OFFENSIV-SCHLAG" if de else "OFFENSIVE STRIKE"
                res["act_objective"] = (
                    "Das Ziel mit direktem Beschuss neutralisieren und Schockwelle abfangen."
                    if de
                    else "Neutralize the target under direct fire and brace for shockwaves."
                )
            elif any(k in order_low for k in ("flucht", "rückzug", "ausweich", "weg", "retreat", "evade", "flee")):
                res["act_title"] = "AUSBRUCHSMANÖVER" if de else "BREAKAWAY VECTOR"
                res["act_objective"] = (
                    "Mit voller Impulskraft aus der Gefahrenzone ausbrechen."
                    if de
                    else "Break clear of the hazard zone on full impulse thrust."
                )
            elif any(k in order_low for k in ("verhand", "handel", "tausch", "fried", "negotiate", "trade", "diplom")):
                res["act_title"] = "SUBRAUM-DIPLOMATIE" if de else "SUBSPACE DIPLOMACY"
                res["act_objective"] = (
                    "Über offenen Funkkanal eine friedliche Einigung aushandeln."
                    if de
                    else "Negotiate a peaceful resolution over open comms."
                )
        res.setdefault("act_title", "")
        res.setdefault("act_objective", "")
        res["choices"] = self._build_dynamic_choices(state, next_alert, scene_text=scene_text)
        return res

    def _mock_story_beat(self, state: ShipState, de: bool) -> dict[str, Any]:
        """Advance the storyline with unique, premise-aware beats on every turn."""
        turn = state.turn_count
        premise = (state.custom_story or "").lower()

        # Tailor mid-episode mystery to the active episode premise
        if "monolith" in premise or "kristall" in premise or "crystal" in premise:
            subj_de, subj_en = "der kristalline Monolith", "the crystalline monolith"
        elif "geister" in premise or "ghost" in premise or "kolonial" in premise:
            subj_de, subj_en = "das Geisterschiff der Kolonialflotte", "the colonial ghost ship"
        elif "quarantäne" in premise or "quarantine" in premise or "station" in premise:
            subj_de, subj_en = "die Quarantäne-Station", "the quarantined research station"
        elif "bergbau" in premise or "mining" in premise or "hilferuf" in premise:
            subj_de, subj_en = "die havarierten Bergbau-Schiffe", "the distressed mining vessels"
        elif "relais" in premise or "relay" in premise or "stimme" in premise:
            subj_de, subj_en = "das Subraum-Geisterrelais", "the anomalous subspace relay"
        else:
            subj_de, subj_en = "die Sonde ARCHON-Neun", "the ARCHON-Nine relay"

        if turn <= 1:
            res = self._mock_scan(state, de)
        elif turn == 2:
            if de:
                res = {
                    "log_summary": f"Nahbereichs-Scan enthüllt Anomalie-Muster bei {subj_de}.",
                    "state_delta": {"hull": 0, "energy": -5, "fuel": -2, "alert_level": "YELLOW"},
                    "dialog": [
                        {"speaker": "AI", "text": f"Detailanalyse abgeschlossen. Die Energiesignatur von {subj_de} zeigt künstliche Modulationen."},
                        {"speaker": "NAV", "text": f"Captain, direkt hinter {subj_de} krümmt sich das Raumgitter. Wir driften langsam näher."},
                        {"speaker": "ENGINEERING", "text": "Die Resonanz koppelt in unsere Schildspulen ein. Wir sollten bald eine Entscheidung treffen."},
                    ],
                    "choices": [],
                }
            else:
                res = {
                    "log_summary": f"Short-range sweep reveals modulated signature from {subj_en}.",
                    "state_delta": {"hull": 0, "energy": -5, "fuel": -2, "alert_level": "YELLOW"},
                    "dialog": [
                        {"speaker": "AI", "text": f"Detailed scan complete. Emissions from {subj_en} show deliberate artificial modulation."},
                        {"speaker": "NAV", "text": f"Captain, space is warping just behind {subj_en}. Our drift is pulling us closer."},
                        {"speaker": "ENGINEERING", "text": "The resonance is bleeding into our shield coils. We need a tactical call soon."},
                    ],
                    "choices": [],
                }
        elif turn == 3:
            if de:
                res = {
                    "log_summary": f"Verschlüsseltes Datenfragment aus {subj_de} abgefangen.",
                    "state_delta": {"hull": 0, "energy": -4, "fuel": -2, "alert_level": "YELLOW"},
                    "dialog": [
                        {"speaker": "AI", "text": f"Speicherabzug von {subj_de} dekodiert. Es enthält Navigationsdaten aus einem unbekannten Sektor."},
                        {"speaker": "ENGINEERING", "text": "Vorsicht, Captain. Beim Auslesen ist die Reaktortemperatur um zwölf Prozent gestiegen."},
                        {"speaker": "NAV", "text": "Ich halte Position am Rand der Scherung. Bereit für Kursänderung oder Funkspruch."},
                    ],
                    "choices": [],
                }
            else:
                res = {
                    "log_summary": f"Intercepted encrypted telemetry fragment from {subj_en}.",
                    "state_delta": {"hull": 0, "energy": -4, "fuel": -2, "alert_level": "YELLOW"},
                    "dialog": [
                        {"speaker": "AI", "text": f"Memory buffer from {subj_en} decoded. It contains star charts from an uncharted sector."},
                        {"speaker": "ENGINEERING", "text": "Careful, Captain. Reactor core temperature jumped twelve percent during that downlink."},
                        {"speaker": "NAV", "text": "Holding station on the edge of the shear. Ready to maneuver or hail."},
                    ],
                    "choices": [],
                }
        elif turn == 4:
            res = self._mock_comms(state, de)
        elif turn == 5:
            if de:
                res = {
                    "log_summary": f"Plötzliche Gravitationswelle von {subj_de} erfasst den Bug.",
                    "state_delta": {"hull": -5, "energy": -7, "fuel": -3, "alert_level": "RED"},
                    "dialog": [
                        {"speaker": "NAV", "text": f"Achtung! {subj_de} stößt eine gerichtete Gravitationswelle aus — Ausweichmanöver läuft!"},
                        {"speaker": "ENGINEERING", "text": "Trägheitsdämpfer ächzen! Backbord-Panzerung hat einen Streiftreffer abbekommen."},
                        {"speaker": "AI", "text": "Schildfrequenz passt sich an. Ein Gegenimpuls könnte die Welle brechen."},
                    ],
                    "choices": [],
                }
            else:
                res = {
                    "log_summary": f"Sudden gravity surge from {subj_en} strikes the bow.",
                    "state_delta": {"hull": -5, "energy": -7, "fuel": -3, "alert_level": "RED"},
                    "dialog": [
                        {"speaker": "NAV", "text": f"Brace! {subj_en} just emitted a focused gravity surge — executing evasive burn!"},
                        {"speaker": "ENGINEERING", "text": "Inertial dampeners groaning! Port plating took a glancing blow."},
                        {"speaker": "AI", "text": "Shield harmonics adapting. A counter-pulse could break the surge."},
                    ],
                    "choices": [],
                }
        elif turn == 6:
            res = self._mock_tactical(state, de)
        elif turn == 7:
            res = self._mock_engineering(state, de)
        else:
            # Turn 8+ (Act 5 Finale)
            if de:
                res = {
                    "log_summary": f"Situation um {subj_de} stabilisiert; Datenkern in {state.sector} gesichert.",
                    "state_delta": {"hull": 0, "energy": -3, "fuel": -2, "alert_level": "GREEN"},
                    "dialog": [
                        {"speaker": "AI", "text": f"Subraum-Feld um {subj_de} kollabiert kontrolliert. Vollständige Telemetrie wurde archiviert."},
                        {"speaker": "ENGINEERING", "text": "Reaktorwerte normalisieren sich wieder. Das war verdammt knapp da draußen, Captain."},
                        {"speaker": "NAV", "text": f"Ausflugvektor aus {state.sector} liegt an. Bereit für den Sprung in den nächsten Sektor."},
                    ],
                    "choices": [],
                }
            else:
                res = {
                    "log_summary": f"Situation around {subj_en} stabilized; telemetry archived in {state.sector}.",
                    "state_delta": {"hull": 0, "energy": -3, "fuel": -2, "alert_level": "GREEN"},
                    "dialog": [
                        {"speaker": "AI", "text": f"Subspace field around {subj_en} has collapsed cleanly. Full telemetry is archived."},
                        {"speaker": "ENGINEERING", "text": "Reactor levels are settling back to nominal. That was a close call out there, Captain."},
                        {"speaker": "NAV", "text": f"Departure vector out of {state.sector} is laid in. Ready to jump to the next sector."},
                    ],
                    "choices": [],
                }

        act_title = state.current_act_title()
        act_beat = state.current_act_beat()
        res["log_summary"] = f"{act_title}: {res['log_summary']}"
        if act_beat and res.get("dialog"):
            res["dialog"][0]["text"] = f"{res['dialog'][0]['text']} ({act_beat})"
        return res

    def generate_captains_log(self, state: ShipState) -> str:
        """Generate a short Starfleet-style spoken Captain's/Computer Logbook entry."""
        de = state.language == "DE"
        events = "; ".join(state.log_history[-3:]) if state.log_history else (
            "Keine besonderen Vorkommnisse." if de else "No major incidents recorded."
        )
        if de:
            return (
                f"Computerlogbuch der {state.ship_name}, Sektor {state.sector}, {state.story_chapter}. "
                f"Hülle bei {state.hull} von {state.max_hull}, Reaktor-Energie {state.energy} Prozent. "
                f"Bisherige Ereignisse: {events}"
            )
        return (
            f"Computer log of {state.ship_name}, sector {state.sector}, {state.story_chapter}. "
            f"Hull at {state.hull} of {state.max_hull}, reactor energy {state.energy} percent. "
            f"Recent events: {events}"
        )

    def generate_episode_blueprint(
        self,
        state: ShipState,
        next_sector_name: str = "",
        next_sector_id: str = "",
    ) -> dict[str, Any]:
        """Dynamically generate a unique 5-Act Sci-Fi Episode Blueprint via local LLM or procedural combiner."""
        de = state.language == "DE"
        sector_name = (next_sector_name or state.sector).strip()
        target_sid = (next_sector_id or state.sector_id).strip()
        if not self._server_available:
            self.probe_running_server(timeout=0.4)

        if self._server_available:
            try:
                from core.ship_state import MISSION_SECTORS

                sec_obj = next(
                    (s for s in MISSION_SECTORS if s["id"] == target_sid),
                    MISSION_SECTORS[0],
                )
                sec_tag = str(sec_obj.get("tag", "NEBULA")).upper()
                sec_danger = max(1, min(3, int(sec_obj.get("danger", 1))))

                archetypes_by_tag: dict[str, list[tuple[str, str]]] = {
                    "NEBULA": [
                        ("convoy_ambush", "A civilian mining convoy trapped in the nebula sends a frantic distress call while cloaked scavengers hunt them through the gas clouds."),
                        ("spy_satellite", "A lost military reconnaissance satellite hidden deep inside the ionized cloud contains explosive secrets—and an armed patrol corvette is racing to destroy it."),
                    ],
                    "WRECKAGE": [
                        ("pirate_trap", "A syndicate pirate frigate hides behind metallic asteroid hulks, using a fake rescue beacon to lure and board passing vessels."),
                        ("derelict_survivors", "An abandoned colonial dreadnought drifts through the asteroid belt with faint life signs in the sealed engineering deck—and unstable fuel pods ready to detonate."),
                    ],
                    "ANOMALY": [
                        ("time_loop_sos", "A distress message arrives from a sister starship that was supposedly destroyed 40 years ago—and its hull is emerging intact from a spatial fold."),
                        ("gravity_well_race", "A rogue micro-singularity begins pulling a research shuttle toward its event horizon while strange mathematical pulses answer every sensor ping."),
                    ],
                    "OUTPOST": [
                        ("freeport_betrayal", "A tense smuggling deal and hostage standoff erupts aboard the frontier depot when a corrupt station commander locks down the docking clamps."),
                        ("syndicate_blockade", "Mercenary gunships blockade the trade outpost, demanding a mysterious cargo container hidden inside a docked freighter."),
                    ],
                    "HAZARD": [
                        ("pulsar_rescue", "A deadly pulsar flare will sweep the corridor in minutes—a stranded medical ship needs a precision tow before radiation cooks its hull."),
                        ("rogue_warship", "A rogue fleet destroyer uses the magnetic storm as cover to test an illegal weapon array against passing ships."),
                    ],
                    "ALIEN": [
                        ("living_leviathan", "First contact with a colossal, bioluminescent spacefaring organism that mistakes our reactor emissions for a territorial rival."),
                        ("ancient_gate_sentinels", "Ancient orbital defense sentinels awaken around a dormant alien stargate and issue an ultimatum in a forgotten language."),
                    ],
                    "QUARANTINE": [
                        ("rogue_station_ai", "An isolated bio-research station's paranoid security AI has sealed the scientists inside and fires defense lasers at any approaching rescuer."),
                        ("ghost_fleet_epidemic", "A quarantined starfleet cruiser drifts silently with its bridge empty, while an automated log warns not to open the cargo airlock."),
                    ],
                }
                pool = list(archetypes_by_tag.get(sec_tag, archetypes_by_tag["NEBULA"]))
                if state.mature_mode:
                    grimdark_by_tag: dict[str, list[tuple[str, str]]] = {
                        "WRECKAGE": [
                            ("dead_space_derelict", "GRIMDARK 18+ HORROR: A slaughtered mining dreadnought drifts with organic flesh-growth fusing bulkheads and screaming blackbox distress loops begging not to board."),
                        ],
                        "ANOMALY": [
                            ("event_horizon_madness", "GRIMDARK 18+ TERROR: A vanished experimental ship emerges from a subspace rift with its crew driven violently insane by whispers from beyond reality."),
                        ],
                        "OUTPOST": [
                            ("syndicate_blood_bounty", "GRIMDARK 18+ UNDERWORLD: A ruthless Syndicate crime boss offers massive salvage for capturing a terrified whistleblower alive—or spacing their entire refugee shuttle."),
                        ],
                        "QUARANTINE": [
                            ("biophage_quarantine", "GRIMDARK 18+ BODY-HORROR: A flesh-consuming biophage has overrun a black-site bio-lab; trapped doctors plead over COMMS while infection scans spike."),
                        ],
                        "NEBULA": [
                            ("slaver_corsair_convoy", "GRIMDARK 18+ MORAL DILEMMA: Brutal corsair slavers haul prisoners through the nebula—execute them, extort their blood-salvage, or risk hull destruction to free captives."),
                        ],
                        "HAZARD": [
                            ("mutiny_in_the_dark", "GRIMDARK 18+ MUTINY: A mutinous fleet cruiser has executed its command staff in the storm and broadcasts a sinister invitation to our crew to join their blood-pact."),
                        ],
                        "ALIEN": [
                            ("event_horizon_madness", "GRIMDARK 18+ HORROR: An ancient parasitic hive-vessel uses telepathic hallucinations to turn bridge crews violently against each other."),
                        ],
                    }
                    pool.extend(grimdark_by_tag.get(sec_tag, []))
                fresh = [a for a in pool if a[0] not in self._used_archetypes] or pool
                arch_id, arch_seed = self._rng.choice(fresh)
                self._used_archetypes.append(arch_id)

                lang_rule = (
                    "Write ALL fields (`episode_title`, `premise`, all 5 `acts` title/objective, and `contacts` label) in natural, idiomatic, grammatically correct GERMAN."
                    if de
                    else (
                        "Write ALL fields (`episode_title`, `premise`, all 5 `acts` title/objective, and `contacts` label) in natural, idiomatic, atmospheric POLISH."
                        if state.language == "PL"
                        else "Write ALL fields (`episode_title`, `premise`, all 5 `acts` title/objective, and `contacts` label) in natural, atmospheric ENGLISH."
                    )
                )
                banned_titles = ", ".join(self._used_titles[-8:]) if self._used_titles else "None"
                prev_facts = "; ".join(state.memory_facts[-4:]) if state.memory_facts else "None"
                prompt = (
                    f"Create a unique, thrilling 5-Act Sci-Fi Episode Blueprint for starship '{state.ship_name}' "
                    f"({state.ship_class_label}) in sector '{sector_name}' (Sector Type: {sec_tag}, Danger: {'★' * sec_danger}).\n"
                    f"MANDATORY STORY PREMISE SEED (build this exact conflict!): {arch_seed}\n"
                    f"{lang_rule}\n"
                    f"Previous campaign memory facts: {prev_facts}\n"
                    f"FORBIDDEN REUSED TITLES: {banned_titles}\n"
                    "STRICT ANTI-CLICHÉ RULE: NEVER reuse generic phrases like 'Null-Zone Echoes', 'resonierende Störung', or 'sich selbst replizierend'. Focus on concrete characters, factions, ships, stations, or creatures from the seed above!\n"
                    "Requirements:\n"
                    "1. `episode_title`: Punchy, grammatically correct uppercase title (2-4 words, e.g. 'VERRAT IM FREIHAFEN', 'PULSAR-FEUER', 'DER PIRATEN-KÖDER', 'KRISTALL-LEVIATHAN').\n"
                    "2. `premise`: 1-2 vivid sentences adapting the mandatory seed to this ship and sector.\n"
                    "3. `acts`: Exactly 5 acts progressing from discovery (Act 1) -> investigation (Act 2) -> twist/escalation (Act 3) -> peak crisis (Act 4) -> climax/resolution (Act 5). "
                    "Each act needs a short uppercase `title` (2-4 words, without 'AKT 1' prefix) and a concrete 1-sentence `objective`.\n"
                    "4. `contacts`: 2 or 3 radar contacts matching this story (`kind` in ANOMALY|SHIP|BEACON|POD|HAZARD, descriptive `label`, `hostile` boolean).\n"
                    "Output ONLY a single valid JSON object matching:\n"
                    '{"episode_title": "...", "premise": "...", "acts": [{"title": "...", "objective": "..."}], '
                    '"contacts": [{"kind": "SHIP", "label": "...", "hostile": true}]}'
                )
                use_think = self.thinking_enabled_for("blueprint")
                payload: dict[str, Any] = {
                    "model": self._model_name,
                    "temperature": round(min(1.05, self.temperature + 0.10), 2),
                    "top_p": self.top_p,
                    "repeat_penalty": self.repeat_penalty,
                    "repeat_last_n": self.repeat_last_n,
                    "presence_penalty": self.presence_penalty,
                    "frequency_penalty": self.frequency_penalty,
                    "max_tokens": 2200 if use_think else 900,
                    "chat_template_kwargs": {"enable_thinking": use_think},
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are an acclaimed Sci-Fi TV showrunner designing a thrilling, varied 5-act starship episode. Return ONLY raw JSON.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                }
                if use_think:
                    payload["reasoning_budget"] = self.thinking_budget
                t_bp0 = time.monotonic()
                with self._infer_lock, httpx.Client(timeout=90.0 if use_think else 45.0) as client:
                    resp = client.post(self.endpoint, json=payload)
                    if resp.status_code in (400, 422):
                        payload.pop("reasoning_budget", None)
                        payload.pop("repeat_penalty", None)
                        payload.pop("repeat_last_n", None)
                        resp = client.post(self.endpoint, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                self._record_perf(
                    time.monotonic() - t_bp0,
                    timings=data.get("timings"),
                    token_count=int((data.get("usage") or {}).get("completion_tokens", 0) or 0),
                )
                raw = str(data["choices"][0]["message"]["content"]).strip()
                parsed = _extract_json_object(raw)
                acts = parsed.get("acts") or []
                title_str = str(parsed.get("episode_title", "")).strip()
                if (
                    title_str
                    and str(parsed.get("premise", "")).strip()
                    and isinstance(acts, list)
                    and len(acts) >= 5
                ):
                    self._used_titles.append(title_str)
                    return parsed
            except Exception as exc:
                logger.warning("Dynamic AI episode blueprint generation failed (%s); using procedural generator.", exc)

        return self._procedural_episode_blueprint(state, sector_name)

    def _procedural_episode_blueprint(self, state: ShipState, sector_name: str) -> dict[str, Any]:
        """Combinatorial offline generator creating unique 5-act blueprints when LLM is unavailable."""
        de = state.language == "DE"
        templates_de = [
            {
                "episode_title": "DAS SCHWEIGEN DER KESTREL",
                "premise": f"Im Sektor {sector_name} treibt der Kolonialfrachter Kestrel mit aktivem Reaktor, aber sämtliche Logbücher zeigen Ereignisse aus den nächsten sechs Stunden.",
                "acts": [
                    {"title": "CHRONOS-BAKE", "objective": "Peile den treibenden Frachter Kestrel an und analysiere die zeitversetzte Telemetrie."},
                    {"title": "DAS LEERE DECK", "objective": "Scanne die Lebenserhaltung und entschlüssle den manipulierten Flugschreiber."},
                    {"title": "ZEITSCHLEIFEN-ECHO", "objective": "Ein zweites Echo unseres eigenen Schiffs erscheint auf dem Radar."},
                    {"title": "KAUSALITÄTS-KOLLAPS", "objective": "Verhindere die Reaktor-Kernschmelze der Kestrel, bevor die Schockwelle uns trifft."},
                    {"title": "BRUCH DER SCHLEIFE", "objective": "Nutze einen abgestimmten Deflektor-Impuls, um den Zeitgraben endgültig zu schließen."},
                ],
                "contacts": [
                    {"kind": "SHIP", "label": "Geisterfrachter Kestrel", "hostile": False},
                    {"kind": "ANOMALY", "label": "Chronos-Verzerrung Beta", "hostile": False},
                    {"kind": "POD", "label": "Abgeworfener Datenkern", "hostile": False},
                ],
            },
            {
                "episode_title": "GESANG DER MONOLITHEN",
                "premise": f"Drei kristalline Strukturen in {sector_name} koppeln sich in unsere Schiffssysteme ein und beginnen, eine fremde Sternenkarte in den Hauptspeicher zu schreiben.",
                "acts": [
                    {"title": "HARMONISCHETRÄGERWELLE", "objective": "Untersuche die akustische Subraum-Resonanz der Kristall-Splitter."},
                    {"title": "MUSTER IM SPEICHER", "objective": "Isoliere den fremden Code im Schiffscomputer, bevor er die Navigation übernimmt."},
                    {"title": "WÄCHTER-DROHNE", "objective": "Ein antiker Verteidigungssatellit erwacht und visiert unsere Schildspulen an."},
                    {"title": "KERN-ÜBERLASTUNG", "objective": "Stabilisiere die Schildharmonik unter direktem Beschuss des Wächters."},
                    {"title": "DAS STERNENTOR-ARCHIV", "objective": "Sichere die dekodierten Koordinaten und entkomme dem kollabierenden Resonanzfeld."},
                ],
                "contacts": [
                    {"kind": "ANOMALY", "label": "Kristall-Triade", "hostile": False},
                    {"kind": "SHIP", "label": "Antike Wächter-Drohne", "hostile": True},
                    {"kind": "BEACON", "label": "Resonanz-Knoten Alpha", "hostile": False},
                ],
            },
            {
                "episode_title": "QUARANTÄNE-PROTOKOLL OMEGA",
                "premise": f"Ein verlassenes Forschungslabor in {sector_name} sendet einen automatischen Sperrbefehl, während eine Überlebende in einer Rettungskapsel vor einer abtrünnigen Stations-KI warnt.",
                "acts": [
                    {"title": "SPERRFEUER-BOJE", "objective": "Umgehe die äußeren Verteidigungsbojen und nähere dich der Rettungskapsel."},
                    {"title": "STIMME AUS DER KAPSEL", "objective": "Nimm Funkkontakt zur Überlebenden auf und prüfe ihre Warnung vor der Stations-KI."},
                    {"title": "TROJANISCHER UPLINK", "objective": "Die Stations-KI versucht, unsere Lebenserhaltung über das Funkrelais zu kapern."},
                    {"title": "BELAGERUNG IM NEBEL", "objective": "Wehre die automatisierten Abfangjäger ab oder täusche ihren Zielcomputer."},
                    {"title": "NOTFALL-EXTRAKTION", "objective": "Birg die Kapsel und schalte den Hauptkern der Station dauerhaft ab."},
                ],
                "contacts": [
                    {"kind": "POD", "label": "Rettungskapsel Dr. Vane", "hostile": False},
                    {"kind": "BEACON", "label": "Forschungsstation Omega", "hostile": False},
                    {"kind": "SHIP", "label": "Automatik-Abfangjäger", "hostile": True},
                ],
            },
            {
                "episode_title": "SCHATTEN IM GRAVITATIONSBRUNNEN",
                "premise": f"In {sector_name} zieht eine unsichtbare Gravitationslinse Schiffe eines Bergbau-Konvois in einen Riss, während Plünderer das Chaos für einen Überfall nutzen.",
                "acts": [
                    {"title": "NOTRUF DES KONVOIS", "objective": "Lokalisiere die verstreuten Bergbauschiffe am Rand der Gravitationsscherung."},
                    {"title": "FALSCHE TRANSPONDER", "objective": "Enttarne die Plünderer-Korvette, die sich im magnetischen Schatten versteckt."},
                    {"title": "SCHERUNGS-KOLLISION", "objective": "Manövriere durch das aufbrechende Trümmerfeld ohne Hüllenbruch."},
                    {"title": "DUELL AM EREIGNISHORIZONT", "objective": "Zwinge die Plünderer zum Rückzug und halte das Schlepptau zum Konvoi."},
                    {"title": "FREIER KORRIDOR", "objective": "Zünde einen Überlast-Impuls, um den Konvoi aus dem Sog zu befreien."},
                ],
                "contacts": [
                    {"kind": "SHIP", "label": "Plünderer-Korvette 'Mantis'", "hostile": True},
                    {"kind": "POD", "label": "Havarierter Erz-Schlepper", "hostile": False},
                    {"kind": "HAZARD", "label": "Gravitations-Singularität", "hostile": False},
                ],
            },
        ]
        templates_en = [
            {
                "episode_title": "SILENCE OF THE KESTREL",
                "premise": f"In {sector_name}, colonial freighter Kestrel drifts with an active reactor, but its flight recorder contains telemetry from six hours in the future.",
                "acts": [
                    {"title": "CHRONO BEACON", "objective": "Lock onto the drifting freighter Kestrel and analyze its time-shifted telemetry."},
                    {"title": "EMPTY DECKS", "objective": "Scan life support and decrypt the tampered blackbox buffer."},
                    {"title": "TEMPORAL ECHO", "objective": "A second sensor echo matching our own hull signature appears on radar."},
                    {"title": "CAUSALITY COLLAPSE", "objective": "Prevent Kestrel's core breach before the temporal shockwave strikes us."},
                    {"title": "BREAKING THE LOOP", "objective": "Fire a phase-tuned deflector pulse to seal the temporal rift."},
                ],
                "contacts": [
                    {"kind": "SHIP", "label": "Ghost Freighter Kestrel", "hostile": False},
                    {"kind": "ANOMALY", "label": "Chrono Distortion Beta", "hostile": False},
                    {"kind": "POD", "label": "Jettisoned Data Core", "hostile": False},
                ],
            },
            {
                "episode_title": "CHOIR OF THE MONOLITHS",
                "premise": f"Three crystalline structures in {sector_name} begin coupling with our ship computer, writing an alien star chart directly into main memory.",
                "acts": [
                    {"title": "HARMONIC CARRIER", "objective": "Investigate the subspace resonance emitted by the crystal shards."},
                    {"title": "CODE IN THE CORE", "objective": "Isolate the alien datastream before it overrides helm control."},
                    {"title": "SENTINEL AWAKENS", "objective": "An ancient defense satellite powers up and locks onto our shield coils."},
                    {"title": "COIL OVERLOAD", "objective": "Stabilize shield harmonics under direct fire from the sentinel."},
                    {"title": "THE STARGATE ARCHIVE", "objective": "Secure the decoded coordinates and clear the collapsing resonance field."},
                ],
                "contacts": [
                    {"kind": "ANOMALY", "label": "Crystal Triad", "hostile": False},
                    {"kind": "SHIP", "label": "Ancient Sentinel Drone", "hostile": True},
                    {"kind": "BEACON", "label": "Resonance Node Alpha", "hostile": False},
                ],
            },
        ]
        pool = templates_de if de else templates_en
        candidates = [t for t in pool if t["premise"] != state.custom_story and t["episode_title"] != state.episode_title] or pool
        return copy.deepcopy(self._rng.choice(candidates))

    def generate_next_episode_premise(self, state: ShipState, next_sector_name: str) -> str:
        """Invent a fresh Sci-Fi episode premise for the next sector via LLM or fallback."""
        bp = self.generate_episode_blueprint(state, next_sector_name)
        return str(bp.get("premise", "")).strip()

    def _mock_opening(self, state: ShipState, de: bool) -> dict[str, Any]:
        if state.custom_story:
            premise = state.custom_story[:180]
            ep_title_part = f" '{state.episode_title}'" if state.episode_title else ""
            act_beat = state.current_act_beat()
            mode_tag = "Freie Mission" if state.free_play else f"Episode {state.episode:02d}{ep_title_part}"
            mode_tag_en = "Free-play mission" if state.free_play else f"Episode {state.episode:02d}{ep_title_part}"
            first_contact = (
                str(state.radar_contacts[0].get("label", "Unbekannter Kontakt"))
                if state.radar_contacts
                else ("Primärsignal" if de else "Primary signal")
            )
            if de:
                nav_line = (
                    f"Captain, ich habe '{first_contact}' auf dem Schirm. Aktuelles Ziel: {act_beat}"
                    if act_beat
                    else f"Captain, die ersten Sensorkontakte ('{first_contact}') passen genau zur Lage. Ich schlage vor, Kurs zu setzen."
                )
                return {
                    "log_summary": f"{mode_tag} gestartet in {state.sector}: {premise}",
                    "state_delta": {"hull": 0, "energy": -3, "fuel": -2, "alert_level": "YELLOW"},
                    "dialog": [
                        {"speaker": "AI", "text": f"{mode_tag} aktiv. {state.ship_name} im Sektor {state.sector}. {premise}"},
                        {"speaker": "NAV", "text": nav_line},
                        {"speaker": "ENGINEERING", "text": "Reaktor und Schilde sind bereit. Sagen Sie nur, wie nah wir herangehen, Captain."},
                    ],
                    "choices": [],
                }
            nav_line_en = (
                f"Captain, '{first_contact}' is on scope. Current objective: {act_beat}"
                if act_beat
                else f"Captain, initial sensor contact '{first_contact}' matches the situation. Recommend setting an intercept vector."
            )
            return {
                "log_summary": f"{mode_tag_en} started in {state.sector}: {premise}",
                "state_delta": {"hull": 0, "energy": -3, "fuel": -2, "alert_level": "YELLOW"},
                "dialog": [
                    {"speaker": "AI", "text": f"{mode_tag_en} active. {state.ship_name} in {state.sector}. {premise}"},
                    {"speaker": "NAV", "text": nav_line_en},
                    {"speaker": "ENGINEERING", "text": "Reactor and shields are nominal. Just say how close we are taking her, Captain."},
                ],
                "choices": [],
            }
        if de:
            return {
                "log_summary": f"Eintritt in {state.sector}. Schwaches Subraum-Signal erfasst.",
                "state_delta": {"hull": 0, "energy": -4, "fuel": -3, "alert_level": "YELLOW"},
                "dialog": [
                    {
                        "speaker": "AI",
                        "text": f"Brückensysteme online. {state.ship_name} hat Sektor {state.sector} erreicht. Sensor-Faktor {state.sensor_range:.2f}.",
                    },
                    {
                        "speaker": "NAV",
                        "text": "Captain, auf Langstrecken-Sweep taucht ein periodisches Subraum-Echo auf Kurs Null-Vier-Zwei auf.",
                    },
                    {
                        "speaker": "ENGINEERING",
                        "text": "Reaktor läuft stabil bei Nennlast, aber die ionisierte Strahlung hier draußen kitzelt unsere Abschirmung.",
                    },
                ],
                "choices": [],
            }
        return {
            "log_summary": f"Entered {state.sector}. Faint subspace echo detected.",
            "state_delta": {"hull": 0, "energy": -4, "fuel": -3, "alert_level": "YELLOW"},
            "dialog": [
                {
                    "speaker": "AI",
                    "text": f"Bridge systems online. {state.ship_name} has entered {state.sector}. Sensor multiplier {state.sensor_range:.2f}.",
                },
                {
                    "speaker": "NAV",
                    "text": "Captain, long-range sweep is picking up a rhythmic subspace echo bearing zero-four-two.",
                },
                {
                    "speaker": "ENGINEERING",
                    "text": "Reactor is holding steady, though ambient ionization is already testing our hull shielding.",
                },
            ],
            "choices": [],
        }

    def _mock_scan(self, state: ShipState, de: bool) -> dict[str, Any]:
        high_res = state.sensor_range >= 1.0 or state.anomaly_bonus >= 1.2
        if de:
            detail = (
                "Die erweiterten Sensoren isolieren eine treibende Blackbox-Boje der alten Kolonialflotte."
                if high_res
                else "Die trägen Frachter-Sensoren liefern nur verrauschte Umrisse eines metallischen Wrackteils."
            )
            return {
                "log_summary": "Tiefenscan identifiziert altes Kolonial-Relais im Trümmerfeld.",
                "state_delta": {"hull": 0, "energy": -7, "fuel": -1, "alert_level": "YELLOW"},
                "dialog": [
                    {"speaker": "AI", "text": f"Spektralanalyse abgeschlossen. {detail}"},
                    {
                        "speaker": "NAV",
                        "text": "Ich sehe drei Mikro-Asteroidenschwärme zwischen uns und dem Kontakt. Vorsichtiger Anflug empfohlen.",
                    },
                    {
                        "speaker": "ENGINEERING",
                        "text": "Sensor-Phalanx zieht ordentlich Saft, Captain. Haltet die Kondensatoren im Blick.",
                    },
                ],
                "choices": [],
            }
        detail = (
            "Enhanced sensors resolve an old Colonial Fleet black-box relay drifting in the shear."
            if high_res
            else "Heavy freighter sensors only resolve a noisy metallic silhouette through the interference."
        )
        return {
            "log_summary": "Deep scan identifies a derelict Colonial relay inside the debris.",
            "state_delta": {"hull": 0, "energy": -7, "fuel": -1, "alert_level": "YELLOW"},
            "dialog": [
                {"speaker": "AI", "text": f"Spectral sweep complete. {detail}"},
                {
                    "speaker": "NAV",
                    "text": "Three micro-asteroid clusters lie between us and the contact. Recommend cautious vector.",
                },
                {
                    "speaker": "ENGINEERING",
                    "text": "Sensor array is pulling heavy current, Captain. Watch the capacitor reserves.",
                },
            ],
            "choices": [],
        }

    def _mock_maneuver(self, state: ShipState, de: bool) -> dict[str, Any]:
        hull_hit = -8 if self._rng.random() < 0.35 else 0
        alert = "RED" if hull_hit < 0 else "YELLOW"
        if de:
            msg_nav = (
                "Ausweichmanöver eingeleitet! Ein Splitter hat die Backbord-Panzerung gestreift."
                if hull_hit < 0
                else "Steuerdüsen sprechen sauber an. Wir gleiten sauber durch die Gravitationsscherung."
            )
            return {
                "log_summary": "Kurskorrektur im Sektor ausgeführt.",
                "state_delta": {"hull": hull_hit, "energy": -5, "fuel": -8, "alert_level": alert},
                "dialog": [
                    {"speaker": "NAV", "text": msg_nav},
                    {
                        "speaker": "ENGINEERING",
                        "text": "Treibstoffinjektoren laufen heiß! Noch ein solcher Sprint und ich brauche frisches Kühlmittel.",
                    },
                    {
                        "speaker": "AI",
                        "text": "Neue Position bestätigt. Subraum-Trägerwelle ist nun deutlich stärker empfangbar.",
                    },
                ],
                "choices": [],
            }
        msg_nav = (
            "Evasive burn executed! A stray fragment grazed our port plating."
            if hull_hit < 0
            else "Thrusters responding crisply. We cleared the gravitational shear intact."
        )
        return {
            "log_summary": "Course correction executed through sector hazards.",
            "state_delta": {"hull": hull_hit, "energy": -5, "fuel": -8, "alert_level": alert},
            "dialog": [
                {"speaker": "NAV", "text": msg_nav},
                {
                    "speaker": "ENGINEERING",
                    "text": "Fuel injectors are running hot! One more hard burn and I will need to purge coolant.",
                },
                {
                    "speaker": "AI",
                    "text": "New vector confirmed. Subspace carrier amplitude has increased by forty percent.",
                },
            ],
            "choices": [],
        }

    def _mock_engineering(self, state: ShipState, de: bool) -> dict[str, Any]:
        if de:
            return {
                "log_summary": "Maschinenraum stabilisiert Reaktor und leitet Reserve-Energie um.",
                "state_delta": {"hull": 6, "energy": 14, "fuel": -4, "alert_level": "GREEN"},
                "dialog": [
                    {
                        "speaker": "ENGINEERING",
                        "text": "Verstanden, Captain. Ich brücke die Sekundärspulen und fahre den Notfall-Kondensator hoch.",
                    },
                    {
                        "speaker": "AI",
                        "text": "Reaktorleistung steigt. Hüllenintegrität durch Strukturfeld leicht stabilisiert.",
                    },
                    {
                        "speaker": "NAV",
                        "text": "Systeme wieder im grünen Bereich. Das Subraum-Echo wartet weiterhin auf Kurs Null-Vier-Zwei.",
                    },
                ],
                "choices": [],
            }
        return {
            "log_summary": "Engineering stabilized reactor output and patched hull plating.",
            "state_delta": {"hull": 6, "energy": 14, "fuel": -4, "alert_level": "GREEN"},
            "dialog": [
                {
                    "speaker": "ENGINEERING",
                    "text": "Copy that, Captain. Bridging secondary coils and bringing auxiliary capacitors online.",
                },
                {
                    "speaker": "AI",
                    "text": "Reactor output rising. Structural integrity field has reinforced minor fractures.",
                },
                {
                    "speaker": "NAV",
                    "text": "Board is back in the green. The subspace echo remains steady at bearing zero-four-two.",
                },
            ],
            "choices": [],
        }

    def _mock_away_team(self, state: ShipState, de: bool) -> dict[str, Any]:
        target = state.locked_target or (
            str(state.radar_contacts[0].get("label", "Wrack-Struktur"))
            if state.radar_contacts
            else ("Fremdstruktur" if de else "Derelict Structure")
        )
        if de:
            return {
                "log_summary": f"Außenteam im Raumanzug hat '{target}' betreten und ein Artefakt geborgen.",
                "memory_fact": f"{state.sector}: Außenteam barg ein seltenes Artefakt aus '{target}'.",
                "act_title": "AUSSENTEAM-BERGUNG",
                "act_objective": f"Das Außenteam sicher samt geborgenem Relikt von '{target}' zurückholen.",
                "state_delta": {"hull": 0, "energy": -6, "fuel": -2, "alert_level": "YELLOW"},
                "dialog": [
                    {
                        "speaker": "COMMS",
                        "text": f"Hier Außenteam im Raumanzug an Brücke! Wir sind im Inneren von {target} und sichern ein intaktes Subraum-Artefakt.",
                    },
                    {
                        "speaker": "ENGINEERING",
                        "text": "Luftschleuse steht bereit. Bringt das Ding vorsichtig in die Eindämmungskammer!",
                    },
                    {
                        "speaker": "AI",
                        "text": "Artefakt im Frachtraum registriert. Es kann jederzeit über das Tactical-Intel-Panel aktiviert werden.",
                    },
                ],
                "choices": [],
            }
        return {
            "log_summary": f"Away team in EVA suits boarded '{target}' and recovered an alien artifact.",
            "memory_fact": f"{state.sector}: Away team recovered a rare artifact inside '{target}'.",
            "act_title": "AWAY TEAM EXTRACTION",
            "act_objective": f"Extract the EVA team and secure the artifact recovered from '{target}'.",
            "state_delta": {"hull": 0, "energy": -6, "fuel": -2, "alert_level": "YELLOW"},
            "dialog": [
                {
                    "speaker": "COMMS",
                    "text": f"Away team in EVA suit to bridge! We are inside {target} and extracting an intact subspace artifact.",
                },
                {
                    "speaker": "ENGINEERING",
                    "text": "Airlock is standing by. Bring that relic into containment carefully!",
                },
                {
                    "speaker": "AI",
                    "text": "Artifact registered in cargo hold. Available for activation in the Tactical Intel panel.",
                },
            ],
            "choices": [],
        }

    def _mock_comms(self, state: ShipState, de: bool) -> dict[str, Any]:
        if de:
            return {
                "log_summary": "Eingehender Subraum-Funkruf auf Notfrequenz empfangen.",
                "memory_fact": f"{state.sector}: Notruf von Frachter Kestrel empfangen.",
                "state_delta": {"hull": 0, "energy": -6, "fuel": 0, "alert_level": "YELLOW"},
                "dialog": [
                    {
                        "speaker": "AI",
                        "text": "Trägerwelle synchronisiert. Eingehende Übertragung wird auf Brücken-Kanal gelegt.",
                    },
                    {
                        "speaker": "COMMS",
                        "text": "Hier Frachter Kestrel an unbekanntes Schiff! Unsere Antriebe sind ausgefallen — bleiben Sie auf Abstand zum Gravitationsbrunnen!",
                    },
                    {
                        "speaker": "NAV",
                        "text": "Captain, das Signal kommt aus dem Trümmerfeld. Sollen wir helfen oder Vorräte gegen Bergungsgut tauschen?",
                    },
                ],
                "choices": [],
            }
        return {
            "log_summary": "Incoming subspace hail received on emergency band.",
            "memory_fact": f"{state.sector}: Received distress hail from freighter Kestrel.",
            "state_delta": {"hull": 0, "energy": -6, "fuel": 0, "alert_level": "YELLOW"},
            "dialog": [
                {
                    "speaker": "AI",
                    "text": "Carrier wave locked. Patching external transmission to main bridge audio.",
                },
                {
                    "speaker": "COMMS",
                    "text": "This is freighter Kestrel to approaching vessel! Our drives are dead — watch the gravity shear!",
                },
                {
                    "speaker": "NAV",
                    "text": "Captain, signal originates inside the debris cluster. Should we assist or trade for salvage?",
                },
            ],
            "choices": [],
        }

    def _mock_tactical(self, state: ShipState, de: bool) -> dict[str, Any]:
        if de:
            return {
                "log_summary": "Defensivsysteme hochgefahren; Schilde absorbieren Subraum-Impuls.",
                "state_delta": {"hull": -3, "energy": -10, "fuel": -2, "alert_level": "RED"},
                "dialog": [
                    {
                        "speaker": "AI",
                        "text": "Defensiv-Matrix aktiv. Eine elektromagnetische Schockwelle hat den Bug getroffen.",
                    },
                    {
                        "speaker": "ENGINEERING",
                        "text": "Schilde haben das Schlimmste abgefangen, aber zwei Relais sind durchgebrannt!",
                    },
                    {
                        "speaker": "NAV",
                        "text": "Nach der Entladung ist die Anomalie für einen Moment ruhig. Unser Fenster öffnet sich.",
                    },
                ],
                "choices": [],
            }
        return {
            "log_summary": "Defensive matrix raised; shields absorbed an electromagnetic pulse.",
            "state_delta": {"hull": -3, "energy": -10, "fuel": -2, "alert_level": "RED"},
            "dialog": [
                {
                    "speaker": "AI",
                    "text": "Defensive matrix active. An electromagnetic shockwave just struck the bow.",
                },
                {
                    "speaker": "ENGINEERING",
                    "text": "Shields took the brunt of it, though two junction relays just blew out!",
                },
                {
                    "speaker": "NAV",
                    "text": "The anomaly went quiet right after the discharge. We have a brief window.",
                },
            ],
            "choices": [],
        }

    def _mock_general_order(self, state: ShipState, order: str, de: bool) -> dict[str, Any]:
        short_order = order[:60].strip()
        low = order.lower().strip()
        is_question = "?" in order or low.startswith(
            ("wie", "was", "wieso", "warum", "ist", "kann", "wo", "wer", "why", "what", "how", "is", "are", "can", "where")
        )
        variant = state.turn_count % 3
        hull_pct = round(state.hull * 100 / max(1, state.max_hull))

        if de:
            if is_question:
                ai_lines = [
                    f"Brückenanalyse zu Ihrer Anfrage: Wir operieren im Sektor {state.sector} ({state.story_chapter}). Hülle {hull_pct} Prozent, Energie {state.energy} Prozent.",
                    f"Hinweis des Schiffscomputers: Im Offline-Narrativ-Modus läuft keine lokale KI-Engine (llama.cpp). Für freie Dialoge bitte ein GGUF-Modell unter 'CONNECT LLM' verbinden.",
                    f"Lagebericht {state.ship_name}: Alarmstufe {state.alert_level}, Treibstoff {state.fuel} Prozent. Alle Brückenstationen warten auf einen taktischen Befehl.",
                ]
                nav_lines = [
                    f"Die Sensoren zeigen weiterhin schwache Restsignaturen in {state.sector}, Captain. Keine unmittelbare Kollisionsgefahr.",
                    "Ich halte die aktuelle Position und überwache das Subraum-Spektrum auf neue Ausschläge.",
                    "Navigationskonsole ist bereit — nennen Sie mir einen Kurs, ein Scan-Ziel oder wählen Sie eines der taktischen Kommandos rechts.",
                ]
                eng_lines = [
                    f"Reaktor liefert stabil bei {state.energy} Prozent Reserve. Keine kritischen Überlastungen im Maschinenraum.",
                    "Systemdiagnose ohne Befund, Captain. Wir können jederzeit auf volle Impulskraft oder Schildverstärkung umschalten.",
                    "Alle Sekundärsysteme stehen auf Bereitschaft. Sagen Sie mir einfach, wohin ich die Energie leiten soll.",
                ]
                summary = f"Brückenrückmeldung zu: {short_order}"
            else:
                ai_lines = [
                    f"Befehl registriert: {short_order}. Brückenprotokolle an die aktuelle Lage in {state.sector} angepasst.",
                    f"Verstanden, Captain. Sekundärsysteme der {state.ship_name} setzen '{short_order}' unter Alarmstufe {state.alert_level} um.",
                    f"Direktive '{short_order}' im Logbuch vermerkt. Telemetrie: Hülle {hull_pct} Prozent, Energie {state.energy} Prozent.",
                ]
                nav_lines = [
                    "Kursvektor feinjustiert. Die Umgebungswerte in diesem Sektor bleiben vorerst unruhig.",
                    "Steuerdüsen sprechen sauber an. Ich halte Sicherheitsabstand zum Hauptsignal.",
                    "Langstrecken-Peilung aktualisiert — ich melde sofort, falls sich der Kontakt bewegt.",
                ]
                eng_lines = [
                    "Maschinenraum bestätigt Lastwechsel. Die Reaktorspulen laufen innerhalb normaler Toleranzen.",
                    "Energieverteilung ausbalanciert, Captain. Bereit für das nächste Manöver.",
                    "Kühlkreislauf arbeitet nominal. Wir haben genug Spielraum für weitere Operationen.",
                ]
                summary = f"Befehl ausgeführt: {short_order}"
            return {
                "log_summary": summary,
                "state_delta": {"hull": 0, "energy": -3, "fuel": -1, "alert_level": state.alert_level},
                "dialog": [
                    {"speaker": "AI", "text": ai_lines[variant]},
                    {"speaker": "NAV", "text": nav_lines[variant]},
                    {"speaker": "ENGINEERING", "text": eng_lines[variant]},
                ],
                "choices": [],
            }

        if is_question:
            ai_lines_en = [
                f"Bridge assessment: operating in {state.sector} ({state.story_chapter}). Hull {hull_pct} percent, energy {state.energy} percent.",
                "Ship computer notice: running in offline Mock-Narrative mode because no live llama.cpp server is connected. Use 'CONNECT LLM' for full AI dialogue.",
                f"Status report for {state.ship_name}: alert {state.alert_level}, fuel {state.fuel} percent. All stations are awaiting your tactical directive.",
            ]
            nav_lines_en = [
                f"Sensors still register residual subspace echoes in {state.sector}, Captain. No immediate collision threat.",
                "Holding current station and sweeping the subspace band for new spikes.",
                "Helm is ready — give me a heading, a scan target, or pick one of the tactical commands on the right.",
            ]
            eng_lines_en = [
                f"Reactor output is steady with {state.energy} percent reserve. No critical overload in engineering.",
                "Diagnostics came back clean, Captain. Ready to route power to impulse or shields on your mark.",
                "Secondary relays are standing by. Just say where you want reactor power directed.",
            ]
            summary_en = f"Bridge response to: {short_order}"
        else:
            ai_lines_en = [
                f"Order logged: {short_order}. Adapting bridge protocols for {state.sector}.",
                f"Understood, Captain. {state.ship_name} subsystems are executing '{short_order}' under alert {state.alert_level}.",
                f"Directive '{short_order}' recorded. Telemetry: hull {hull_pct} percent, energy {state.energy} percent.",
            ]
            nav_lines_en = [
                "Vector trimmed. Local subspace readings remain unsteady.",
                "Thrusters responding cleanly. Maintaining safe standoff distance from the primary contact.",
                "Long-range bearing refreshed — I will call out any movement immediately.",
            ]
            eng_lines_en = [
                "Engineering confirms load shift. Reactor coils remain within nominal tolerances.",
                "Power bus balanced, Captain. Ready for your next maneuver.",
                "Coolant loop is nominal. We have sufficient margin for further operations.",
            ]
            summary_en = f"Executed order: {short_order}"
        return {
            "log_summary": summary_en,
            "state_delta": {"hull": 0, "energy": -3, "fuel": -1, "alert_level": state.alert_level},
            "dialog": [
                {"speaker": "AI", "text": ai_lines_en[variant]},
                {"speaker": "NAV", "text": nav_lines_en[variant]},
                {"speaker": "ENGINEERING", "text": eng_lines_en[variant]},
            ],
            "choices": [],
        }

    def _mock_dilemma(self, state: ShipState, de: bool) -> dict[str, Any]:
        if de:
            return {
                "log_summary": "Moralisches Dilemma: Beschädigte Rettungskapsel im Strahlungsfeld.",
                "state_delta": {"hull": -4, "energy": -8, "fuel": -3, "alert_level": "RED"},
                "dialog": [
                    {"speaker": "AI", "text": "Notbakensignal erfasst. Eine treibende Rettungskapsel mit zwei schwachen Lebenszeichen im Strahlungsgürtel."},
                    {"speaker": "NAV", "text": "Wir können sie nicht zurücklassen, Captain! Ich kann uns nah genug heranmanövrieren."},
                    {"speaker": "ENGINEERING", "text": "Wenn wir die Schilde für den Traktorstrahl senken, frisst die Strahlung unsere Spulen! Ihre Entscheidung, Captain."},
                ],
                "choices": [],
            }
        return {
            "log_summary": "Moral dilemma: Damaged escape pod inside radiation shear.",
            "state_delta": {"hull": -4, "energy": -8, "fuel": -3, "alert_level": "RED"},
            "dialog": [
                {"speaker": "AI", "text": "Distress beacon locked. Drifting escape pod with two faint life signs inside the radiation shear."},
                {"speaker": "NAV", "text": "We cannot leave them behind, Captain! I can thread us close enough for extraction."},
                {"speaker": "ENGINEERING", "text": "If we drop shields for the tractor beam, the radiation will fry our coils! Your call, Captain."},
            ],
            "choices": [],
        }

    def shutdown(self) -> None:
        """Cleanly terminate the background llama-server.exe process if spawned by us."""
        if self._process is not None:
            pid = self._process.pid
            try:
                if self._process.poll() is None:
                    self._process.terminate()
                    try:
                        self._process.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        self._process.kill()
                        if sys.platform == "win32":
                            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                            subprocess.run(
                                ["taskkill", "/F", "/T", "/PID", str(pid)],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                creationflags=flags,
                            )
                logger.info("llama-server.exe (PID %s) terminated cleanly.", pid)
            except Exception as exc:
                logger.warning("Error terminating llama-server.exe: %s", exc)
            finally:
                self._process = None
                self._server_available = False
