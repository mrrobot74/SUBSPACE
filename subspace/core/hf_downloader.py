"""
SUBSPACE — HuggingFace GGUF Model Browser & Portable Downloader.

Allows browsing curated or custom HuggingFace repositories for `.gguf` models
and streaming them directly into `./models/` with live progress and cancellation.

Author: mr.robot (mr.robotic@googlemail.com)
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import threading
import time

import httpx
from PySide6.QtCore import QThread, Signal

logger = logging.getLogger("subspace.hf")


@dataclass(frozen=True)
class RecommendedModel:
    label: str
    repo_id: str
    filename: str
    note: str


RECOMMENDED_GGUF_MODELS: list[RecommendedModel] = [
    RecommendedModel(
        label="DeepSeek-V4-Pro-Qwen3.5-9B Uncensored Heretic [DEFAULT] (i1-Q4_K_M · ~5.4 GB · DE/EN/PL)",
        repo_id="mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-i1-GGUF",
        filename="DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.i1-Q4_K_M.gguf",
        note="Standard-Modell (imatrix-GGUF, ~5.4 GB): unzensiertes 18+ Sci-Fi-RP, stark in DE/EN/PL, läuft komplett auf 8-GB-GPU inkl. 16K Kontext.",
    ),
    RecommendedModel(
        label="Gemma-4-E4B-It (Q4_K_M · ~4.6 GB · DE/EN · Kompakt)",
        repo_id="unsloth/gemma-4-E4B-it-GGUF",
        filename="gemma-4-E4B-it-Q4_K_M.gguf",
        note="Kompakte Alternative: läuft 100% auf 8-GB-GPU inkl. 16K Kontext, sehr schnell (~4.6 GB).",
    ),
    RecommendedModel(
        label="Gemma-4-12B-It-QAT (UD-Q4_K_XL · ~6.3 GB · Top 8-GB-GPU)",
        repo_id="unsloth/gemma-4-12B-it-qat-GGUF",
        filename="gemma-4-12B-it-qat-UD-Q4_K_XL.gguf",
        note="Quantization-Aware Trained 12B (~6.3 GB): riesiger Sprung bei Dialogen & Plots; nutzt bei 16K automatisch --fit on.",
    ),
    RecommendedModel(
        label="Gemma-4-12B-It (IQ4_XS · ~5.9 GB · Kompakt für 8 GB VRAM)",
        repo_id="unsloth/gemma-4-12b-it-GGUF",
        filename="gemma-4-12b-it-IQ4_XS.gguf",
        note="Kompaktere 12B-Variante (~5.9 GB) mit etwas mehr VRAM-Reserve für 16K Kontext + Whisper auf 8-GB-GPUs.",
    ),
    RecommendedModel(
        label="Gemma-4-26B-A4B-It [MoE · Hybrid GPU+RAM] (UD-Q4_K_XL · ~15.8 GB)",
        repo_id="unsloth/gemma-4-26B-A4B-it-GGUF",
        filename="gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        note="26B MoE (nur ~4B aktiv): maximale Story-Qualität! Nutzt automatisch --cpu-moe auf 8-GB-GPU + >=32 GB RAM (HYBRID/OFF empfohlen).",
    ),
    RecommendedModel(
        label="Gemma-4-E4B-It (Q5_K_M · ~5.1 GB · Hohe Präzision)",
        repo_id="unsloth/gemma-4-E4B-it-GGUF",
        filename="gemma-4-E4B-it-Q5_K_M.gguf",
        note="Leicht höhere Quantisierung als Q4_K_M (~5.1 GB), passt ebenfalls komplett auf eine 8-GB-GPU.",
    ),
    RecommendedModel(
        label="Gemma-4-E2B-It (Q4_K_M · ~2.9 GB · Kompakt · DE/EN)",
        repo_id="unsloth/gemma-4-E2B-it-GGUF",
        filename="gemma-4-E2B-it-Q4_K_M.gguf",
        note="Kompakte Alternative (~2.9 GB): extrem schnell auf kleineren GPUs oder CPU.",
    ),
    RecommendedModel(
        label="Qwen2.5-7B-Instruct (Q4_K_M · ~4.4 GB · DE/EN)",
        repo_id="bartowski/Qwen2.5-7B-Instruct-GGUF",
        filename="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        note="Ideal für 8 GB VRAM (RTX 4060), stark in Deutsch & JSON-Schema.",
    ),
    RecommendedModel(
        label="Llama-3.1-8B-Instruct (Q4_K_M · ~4.9 GB · DE/EN)",
        repo_id="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        filename="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        note="Starker Allrounder für Rollenspiel & strukturierte Antworten.",
    ),
    RecommendedModel(
        label="Qwen2.5-3B-Instruct (Q4_K_M · ~2.1 GB · Schnell)",
        repo_id="Qwen/Qwen2.5-3B-Instruct-GGUF",
        filename="qwen2.5-3b-instruct-q4_k_m.gguf",
        note="Sehr schnell und kompakt, ideal für geringen VRAM/RAM.",
    ),
    RecommendedModel(
        label="Gemma-2-9B-It (Q4_K_M · ~5.8 GB · DE/EN)",
        repo_id="bartowski/gemma-2-9b-it-GGUF",
        filename="gemma-2-9b-it-Q4_K_M.gguf",
        note="Sehr lebendige Dialoge auf Deutsch & Englisch.",
    ),
]


class HFRepoListWorker(QThread):
    """Fetches available `.gguf` files and sizes from a HuggingFace repository."""

    files_ready = Signal(list)  # list of (filename, size_bytes)
    failed = Signal(str)

    def __init__(self, repo_id: str) -> None:
        super().__init__()
        self.repo_id = repo_id.strip()

    def run(self) -> None:
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            tree = api.list_repo_tree(self.repo_id, recursive=True)
            ggufs: list[tuple[str, int]] = []
            for entry in tree:
                path = getattr(entry, "path", "") or ""
                if path.lower().endswith(".gguf"):
                    size = int(getattr(entry, "size", 0) or 0)
                    ggufs.append((path, size))
            ggufs.sort(key=lambda x: x[0])
            self.files_ready.emit(ggufs)
        except Exception as exc:
            self.failed.emit(str(exc))


class HFDownloadWorker(QThread):
    """Streams a `.gguf` file from HuggingFace into `./models/` with progress."""

    # Use `object` to avoid 32-bit Qt int overflow on >2 GB GGUF files.
    progress = Signal(object, object)  # downloaded_bytes, total_bytes
    finished_ok = Signal(str)  # destination path
    failed = Signal(str)

    def __init__(self, repo_id: str, filename: str, models_dir: Path) -> None:
        super().__init__()
        self.repo_id = repo_id.strip()
        self.filename = filename.strip()
        self.models_dir = models_dir
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        leaf_name = Path(self.filename).name
        dest_path = self.models_dir / leaf_name
        part_path = self.models_dir / f"{leaf_name}.part"

        try:
            from huggingface_hub import hf_hub_url

            url = hf_hub_url(repo_id=self.repo_id, filename=self.filename)
            with httpx.Client(follow_redirects=True, timeout=60.0) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length", 0) or 0)
                    downloaded = 0
                    last_emit = 0.0
                    with open(part_path, "wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                            if self._cancel_event.is_set():
                                raise RuntimeError("Download cancelled by user.")
                            if chunk:
                                f.write(chunk)
                                downloaded += len(chunk)
                                now = time.monotonic()
                                if now - last_emit >= 0.1 or (total > 0 and downloaded >= total):
                                    self.progress.emit(downloaded, total)
                                    last_emit = now

            if dest_path.exists():
                dest_path.unlink()
            part_path.rename(dest_path)
            self.finished_ok.emit(str(dest_path))
        except Exception as exc:
            if part_path.exists():
                try:
                    part_path.unlink()
                except Exception:
                    pass
            self.failed.emit(str(exc))


class KokoroVoiceDownloadWorker(QThread):
    """Background QThread to download a Kokoro-82M HQ ONNX voice pack (DE or EN) into ./voices/."""

    progress = Signal(int, str)  # pct (0-100), status message
    finished_ok = Signal(str)  # pack_id
    failed = Signal(str)

    def __init__(self, voices_dir: Path, pack_id: str) -> None:
        super().__init__()
        self.voices_dir = voices_dir
        self.pack_id = pack_id

    def run(self) -> None:
        try:
            from core.kokoro_engine import KOKORO_VOICE_PACKS, download_kokoro_pack

            spec = next((p for p in KOKORO_VOICE_PACKS if p.pack_id == self.pack_id), None)
            if spec is None:
                raise RuntimeError(f"Unknown Kokoro pack: {self.pack_id}")
            download_kokoro_pack(
                self.voices_dir,
                spec,
                on_progress=lambda pct, msg: self.progress.emit(int(pct), str(msg)),
            )
            self.finished_ok.emit(self.pack_id)
        except Exception as exc:
            self.failed.emit(str(exc))

