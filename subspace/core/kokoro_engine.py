"""
SUBSPACE — Native Kokoro-82M ONNX TTS Engine (German & English, 0 MB VRAM).

Runs Kokoro-82M ONNX models directly on CPU via `onnxruntime` + `piper`'s
bundled `espeak-ng` phonemizer (zero extra dependencies, 0 MB GPU VRAM).

Supports:
  - German Female HQ:  `kokoro-de-victoria-int8.onnx` + `kokoro-de-victoria.bin`
  - German Male HQ:    `kokoro-de-martin.onnx` + `kokoro-de-martin.npz`
  - English Multi HQ:  `kokoro-en-v1.0-int8.onnx` + `kokoro-en-v1.0-voices.bin`
                       (50+ voices incl. af_heart, af_sky, af_bella, af_nova,
                        am_adam, am_michael, bf_emma, bm_george)

Author: mr.robot (mr.robotic@googlemail.com)
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re
import threading
import unicodedata
from typing import Any, Callable

import numpy as np

logger = logging.getLogger("subspace.kokoro")

KOKORO_SAMPLE_RATE = 24000
MAX_PHONEME_TOKENS = 480  # Kokoro positional limit is 510; keep safe margin

# Official Kokoro-82M phoneme-to-ID vocabulary (hexgrad/Kokoro-82M & kikiri-german)
KOKORO_VOCAB: dict[str, int] = {
    ";": 1, ":": 2, ",": 3, ".": 4, "!": 5, "?": 6,
    "—": 9, "…": 10, '"': 11, "(": 12, ")": 13, "“": 14, "”": 15, " ": 16,
    "\u0303": 17, "ʣ": 18, "ʥ": 19, "ʦ": 20, "ʨ": 21, "ᵝ": 22, "ꭧ": 23,
    "A": 24, "I": 25, "O": 31, "Q": 33, "S": 35, "T": 36, "W": 39, "Y": 41, "ᵊ": 42,
    "a": 43, "b": 44, "c": 45, "d": 46, "e": 47, "f": 48, "h": 50, "i": 51,
    "j": 52, "k": 53, "l": 54, "m": 55, "n": 56, "o": 57, "p": 58, "q": 59,
    "r": 60, "s": 61, "t": 62, "u": 63, "v": 64, "w": 65, "x": 66, "y": 67, "z": 68,
    "ɑ": 69, "ɐ": 70, "ɒ": 71, "æ": 72, "β": 75, "ɔ": 76, "ɕ": 77, "ç": 78,
    "ɖ": 80, "ð": 81, "ʤ": 82, "ə": 83, "ɚ": 85, "ɛ": 86, "ɜ": 87, "ɟ": 90,
    "ɡ": 92, "ɥ": 99, "ɨ": 101, "ɪ": 102, "ʝ": 103, "ɯ": 110, "ɰ": 111, "ŋ": 112,
    "ɳ": 113, "ɲ": 114, "ɴ": 115, "ø": 116, "ɸ": 118, "θ": 119, "œ": 120,
    "ɹ": 123, "ɾ": 125, "ɻ": 126, "ʁ": 128, "ɽ": 129, "ʂ": 130, "ʃ": 131,
    "ʈ": 132, "ʧ": 133, "ʊ": 135, "ʋ": 136, "ʌ": 138, "ɣ": 139, "ɤ": 140,
    "χ": 142, "ʎ": 143, "ʒ": 147, "ʔ": 148, "ˈ": 156, "ˌ": 157, "ː": 158,
    "ʰ": 162, "ʲ": 164, "↓": 169, "→": 171, "↗": 172, "↘": 173, "ᵻ": 177,
}

# Curated studio English speakers inside kokoro-en-v1.0-voices.bin
ENGLISH_CURATED_VOICES: tuple[tuple[str, str, str, str], ...] = (
    ("af_heart", "Heart (EN-US · Female)", "FEMALE", "en-us"),
    ("af_sky", "Sky (EN-US · Female)", "FEMALE", "en-us"),
    ("af_bella", "Bella (EN-US · Female)", "FEMALE", "en-us"),
    ("af_nova", "Nova (EN-US · Female)", "FEMALE", "en-us"),
    ("bf_emma", "Emma (EN-GB · Female)", "FEMALE", "en-gb"),
    ("am_adam", "Adam (EN-US · Male)", "MALE", "en-us"),
    ("am_michael", "Michael (EN-US · Male)", "MALE", "en-us"),
    ("bm_george", "George (EN-GB · Male)", "MALE", "en-gb"),
)


@dataclass(frozen=True)
class KokoroPackSpec:
    pack_id: str
    title_de: str
    title_en: str
    lang: str  # "DE" or "EN"
    approx_mb: int
    files: tuple[tuple[str, str], ...]  # (local_filename, download_url)


KOKORO_VOICE_PACKS: tuple[KokoroPackSpec, ...] = (
    KokoroPackSpec(
        pack_id="kokoro_de_victoria",
        title_de="Kokoro-82M DE · Victoria (Weiblich, HQ INT8, ~115 MB)",
        title_en="Kokoro-82M DE · Victoria (German Female, HQ INT8, ~115 MB)",
        lang="DE",
        approx_mb=115,
        files=(
            (
                "kokoro-de-victoria-int8.onnx",
                "https://huggingface.co/Benjamin-Wegener/kokoro-german-victoria-onnx-int8/resolve/main/model.int8.onnx",
            ),
            (
                "kokoro-de-victoria.bin",
                "https://huggingface.co/Benjamin-Wegener/kokoro-german-victoria-onnx-int8/resolve/main/voices.bin",
            ),
        ),
    ),
    KokoroPackSpec(
        pack_id="kokoro_de_martin",
        title_de="Kokoro-82M DE · Martin (Männlich, HQ FP32, ~326 MB)",
        title_en="Kokoro-82M DE · Martin (German Male, HQ FP32, ~326 MB)",
        lang="DE",
        approx_mb=326,
        files=(
            (
                "kokoro-de-martin.onnx",
                "https://huggingface.co/Godelaune/Kokoro-82M-ONNX-German-Martin/resolve/main/kokoro-martin.onnx",
            ),
            (
                "kokoro-de-martin.npz",
                "https://huggingface.co/Godelaune/Kokoro-82M-ONNX-German-Martin/resolve/main/voices-martin.npz",
            ),
        ),
    ),
    KokoroPackSpec(
        pack_id="kokoro_en_v1",
        title_de="Kokoro-82M EN · Multi-Voice Pack (8 US/UK Stimmen, HQ INT8, ~120 MB)",
        title_en="Kokoro-82M EN · Multi-Voice Pack (8 US/UK Voices, HQ INT8, ~120 MB)",
        lang="EN",
        approx_mb=120,
        files=(
            (
                "kokoro-en-v1.0-int8.onnx",
                "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
            ),
            (
                "kokoro-en-v1.0-voices.bin",
                "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
            ),
        ),
    ),
    KokoroPackSpec(
        pack_id="piper_pl_hq",
        title_de="Piper HQ PL · Polski Pakiet (Gosia + Darkman + MC Speech, ~190 MB)",
        title_en="Piper HQ PL · Polish Voice Pack (Gosia + Darkman + MC Speech, ~190 MB)",
        lang="PL",
        approx_mb=190,
        files=(
            (
                "pl_PL-gosia-medium.onnx",
                "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/pl/pl_PL/gosia/medium/pl_PL-gosia-medium.onnx",
            ),
            (
                "pl_PL-gosia-medium.onnx.json",
                "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/pl/pl_PL/gosia/medium/pl_PL-gosia-medium.onnx.json",
            ),
            (
                "pl_PL-darkman-medium.onnx",
                "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/pl/pl_PL/darkman/medium/pl_PL-darkman-medium.onnx",
            ),
            (
                "pl_PL-darkman-medium.onnx.json",
                "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/pl/pl_PL/darkman/medium/pl_PL-darkman-medium.onnx.json",
            ),
            (
                "pl_PL-mc_speech-medium.onnx",
                "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/pl/pl_PL/mc_speech/medium/pl_PL-mc_speech-medium.onnx",
            ),
            (
                "pl_PL-mc_speech-medium.onnx.json",
                "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/pl/pl_PL/mc_speech/medium/pl_PL-mc_speech-medium.onnx.json",
            ),
        ),
    ),
)


@dataclass
class KokoroVoiceDescriptor:
    voice_id: str  # e.g. "kokoro:de_victoria", "kokoro:de_martin", "kokoro:af_heart"
    label: str
    lang: str  # "DE" or "EN"
    espeak_lang: str  # "de", "en-us", "en-gb"
    gender: str  # "FEMALE" or "MALE"
    model_path: Path
    style_table: np.ndarray  # shape [N, 256] float32


def normalize_text_for_kokoro(text: str, lang: str = "DE") -> str:
    """Clean sci-fi telemetry symbols & common abbreviations for natural Kokoro prosody."""
    s = (text or "").strip()
    if not s:
        return ""
    s = s.replace("—", ", ").replace("–", ", ").replace("...", "…")
    if lang.upper() == "DE":
        replacements = (
            (r"\bz\.\s*B\.", "zum Beispiel"),
            (r"\bd\.\s*h\.", "das heißt"),
            (r"\bca\.", "zirka"),
            (r"\bDr\.", "Doktor"),
            (r"\bProf\.", "Professor"),
            (r"\bLt\.", "Lieutenant"),
            (r"\bCmdr\.", "Commander"),
            (r"\bCpt\.", "Captain"),
            (r"(\d+)\s*%", r"\1 Prozent"),
            (r"(\d+)\s*°", r"\1 Grad"),
            (r"\bGHz\b", "Gigahertz"),
            (r"\bMHz\b", "Megahertz"),
            (r"\bkHz\b", "Kilohertz"),
            (r"\bHz\b", "Hertz"),
        )
    else:
        replacements = (
            (r"\be\.g\.", "for example"),
            (r"\bi\.e\.", "that is"),
            (r"\bDr\.", "Doctor"),
            (r"\bLt\.", "Lieutenant"),
            (r"\bCmdr\.", "Commander"),
            (r"\bCpt\.", "Captain"),
            (r"(\d+)\s*%", r"\1 percent"),
            (r"(\d+)\s*°", r"\1 degrees"),
            (r"\bGHz\b", "gigahertz"),
            (r"\bMHz\b", "megahertz"),
            (r"\bkHz\b", "kilohertz"),
            (r"\bHz\b", "hertz"),
        )
    for pat, repl in replacements:
        s = re.sub(pat, repl, s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _load_style_table_from_bin(path: Path) -> np.ndarray | None:
    """Load raw float32 [N, 256] binary style vector (e.g. Victoria voices.bin)."""
    raw = np.fromfile(str(path), dtype=np.float32)
    if raw.size < 256:
        return None
    n_rows = raw.size // 256
    return raw[: n_rows * 256].reshape(n_rows, 256)


def _load_style_tables_from_npz(path: Path) -> dict[str, np.ndarray]:
    """Load named voice style tables from .npz or numpy-zip .bin (kokoro-v1.0 / martin)."""
    tables: dict[str, np.ndarray] = {}
    with np.load(str(path), allow_pickle=False) as data:
        for key in data.files:
            arr = np.asarray(data[key], dtype=np.float32)
            if arr.ndim == 3 and arr.shape[-1] == 256:
                arr = arr.reshape(-1, 256)
            elif arr.ndim == 2 and arr.shape[-1] == 256:
                pass
            elif arr.ndim == 1 and arr.size == 256:
                arr = arr.reshape(1, 256)
            else:
                continue
            tables[str(key)] = arr
    return tables


def is_pack_installed(voices_dir: Path, spec: KokoroPackSpec) -> bool:
    return all((voices_dir / fname).is_file() and (voices_dir / fname).stat().st_size > 1024 for fname, _ in spec.files)


def download_kokoro_pack(
    voices_dir: Path,
    spec: KokoroPackSpec,
    on_progress: Callable[[int, str], None] | None = None,
) -> Path:
    """Download all files of a Kokoro-82M ONNX pack atomically into voices_dir."""
    import httpx

    voices_dir.mkdir(parents=True, exist_ok=True)
    total_files = len(spec.files)
    last_path = voices_dir
    for idx, (fname, url) in enumerate(spec.files):
        dest = voices_dir / fname
        tmp = voices_dir / f"{fname}.part"
        with httpx.Client(follow_redirects=True, timeout=180.0) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                total_bytes = int(resp.headers.get("content-length") or 0)
                downloaded = 0
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=131072):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if on_progress is not None:
                            file_frac = (downloaded / total_bytes) if total_bytes > 0 else 0.5
                            overall_pct = int(((idx + file_frac) / max(1, total_files)) * 100)
                            mb_done = downloaded / (1024 * 1024)
                            mb_tot = total_bytes / (1024 * 1024) if total_bytes > 0 else float(spec.approx_mb)
                            on_progress(
                                min(99, overall_pct),
                                f"{fname} ({mb_done:.1f}/{mb_tot:.1f} MB)",
                            )
        tmp.replace(dest)
        last_path = dest
    if on_progress is not None:
        on_progress(100, f"{spec.pack_id} OK")
    return last_path


class KokoroNativeEngine:
    """Multi-model native Kokoro-82M ONNX synthesizer (DE + EN, CPU-only, 0 VRAM)."""

    def __init__(self, voices_dir: Path) -> None:
        self.voices_dir = voices_dir
        self._voices: dict[str, KokoroVoiceDescriptor] = {}
        self._sessions: dict[Path, Any] = {}
        self._session_meta: dict[Path, dict[str, Any]] = {}
        self._phonemizer: Any = None
        self._lock = threading.Lock()
        self.reload()

    def reload(self) -> None:
        """Scan voices_dir for Kokoro German & English ONNX packs."""
        with self._lock:
            self._voices.clear()
            if not self.voices_dir.exists():
                return
            try:
                import onnxruntime  # type: ignore  # noqa: F401
                from piper.phonemize_espeak import EspeakPhonemizer  # type: ignore

                if self._phonemizer is None:
                    self._phonemizer = EspeakPhonemizer()
            except Exception as exc:
                logger.warning("Kokoro native runtime unavailable (%s).", exc)
                return

            # 1. German Female HQ — Victoria (INT8)
            vic_model = self.voices_dir / "kokoro-de-victoria-int8.onnx"
            vic_bin = self.voices_dir / "kokoro-de-victoria.bin"
            if vic_model.is_file() and vic_bin.is_file():
                try:
                    tbl = _load_style_table_from_bin(vic_bin)
                    if tbl is not None:
                        self._voices["kokoro:de_victoria"] = KokoroVoiceDescriptor(
                            voice_id="kokoro:de_victoria",
                            label="[HQ KOKORO DE] Victoria (Deutsch · Weiblich)",
                            lang="DE",
                            espeak_lang="de",
                            gender="FEMALE",
                            model_path=vic_model,
                            style_table=tbl,
                        )
                except Exception as exc:
                    logger.warning("Failed loading Kokoro DE Victoria: %s", exc)

            # 2. German Male HQ — Martin
            mar_model = self.voices_dir / "kokoro-de-martin.onnx"
            mar_npz = self.voices_dir / "kokoro-de-martin.npz"
            if mar_model.is_file() and mar_npz.is_file():
                try:
                    tables = _load_style_tables_from_npz(mar_npz)
                    if tables:
                        first_tbl = next(iter(tables.values()))
                        self._voices["kokoro:de_martin"] = KokoroVoiceDescriptor(
                            voice_id="kokoro:de_martin",
                            label="[HQ KOKORO DE] Martin (Deutsch · Männlich)",
                            lang="DE",
                            espeak_lang="de",
                            gender="MALE",
                            model_path=mar_model,
                            style_table=first_tbl,
                        )
                except Exception as exc:
                    logger.warning("Failed loading Kokoro DE Martin: %s", exc)

            # 3. English Multi-Voice HQ — Kokoro v1.0 (INT8 or FP32)
            en_model = next(
                (
                    p
                    for p in (
                        self.voices_dir / "kokoro-en-v1.0-int8.onnx",
                        self.voices_dir / "kokoro-v1.0.int8.onnx",
                        self.voices_dir / "kokoro-v1.0.onnx",
                        self.voices_dir / "kokoro-en-v1.0.onnx",
                    )
                    if p.is_file()
                ),
                None,
            )
            en_voices = next(
                (
                    p
                    for p in (
                        self.voices_dir / "kokoro-en-v1.0-voices.bin",
                        self.voices_dir / "voices-v1.0.bin",
                        self.voices_dir / "kokoro-en-v1.0-voices.npz",
                    )
                    if p.is_file()
                ),
                None,
            )
            if en_model is not None and en_voices is not None:
                try:
                    tables = _load_style_tables_from_npz(en_voices)
                    for key, pretty, gender, esp_lang in ENGLISH_CURATED_VOICES:
                        if key in tables:
                            self._voices[f"kokoro:{key}"] = KokoroVoiceDescriptor(
                                voice_id=f"kokoro:{key}",
                                label=f"[HQ KOKORO EN] {pretty}",
                                lang="EN",
                                espeak_lang=esp_lang,
                                gender=gender,
                                model_path=en_model,
                                style_table=tables[key],
                            )
                except Exception as exc:
                    logger.warning("Failed loading Kokoro EN v1.0 voices: %s", exc)

            if self._voices:
                logger.info("Kokoro-82M Native ONNX ready with %d voices.", len(self._voices))

    @property
    def available(self) -> bool:
        return bool(self._voices)

    def list_descriptors(self) -> list[KokoroVoiceDescriptor]:
        with self._lock:
            return list(self._voices.values())

    def has_voice(self, voice_id: str) -> bool:
        with self._lock:
            return voice_id in self._voices

    def get_descriptor(self, voice_id: str) -> KokoroVoiceDescriptor | None:
        with self._lock:
            return self._voices.get(voice_id)

    def _get_session(self, model_path: Path) -> tuple[Any, dict[str, Any]]:
        if model_path not in self._sessions:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            inputs = {inp.name: inp for inp in sess.get_inputs()}
            tok_name = "input_ids" if "input_ids" in inputs else "tokens"
            style_shape = list(inputs.get("style").shape) if "style" in inputs else [1, 256]
            meta = {
                "tok_name": tok_name,
                "style_3d": len(style_shape) == 3,
                "output_name": sess.get_outputs()[0].name,
            }
            self._sessions[model_path] = sess
            self._session_meta[model_path] = meta
        return self._sessions[model_path], self._session_meta[model_path]

    def _phonemize_to_chunks(self, text: str, espeak_lang: str) -> list[list[int]]:
        """Convert normalized text to Kokoro phoneme ID chunks (each <= MAX_PHONEME_TOKENS)."""
        raw_clauses = self._phonemizer.phonemize(espeak_lang, text)
        token_chunks: list[list[int]] = []
        current: list[int] = []

        for clause in raw_clauses:
            clause_str = unicodedata.normalize("NFC", "".join(clause))
            clause_ids: list[int] = []
            for ch in clause_str:
                if ch == "g":
                    ch = "ɡ"
                tid = KOKORO_VOCAB.get(ch)
                if tid is not None:
                    clause_ids.append(tid)
            if not clause_ids:
                continue

            # Split ultra-long clauses cleanly on space tokens
            while len(clause_ids) > MAX_PHONEME_TOKENS:
                cut = MAX_PHONEME_TOKENS
                for i in range(MAX_PHONEME_TOKENS, max(1, MAX_PHONEME_TOKENS - 80), -1):
                    if clause_ids[i] == 16:  # space
                        cut = i
                        break
                if current:
                    token_chunks.append(current)
                    current = []
                token_chunks.append(clause_ids[:cut])
                clause_ids = clause_ids[cut:]

            if current and len(current) + 1 + len(clause_ids) > MAX_PHONEME_TOKENS:
                token_chunks.append(current)
                current = list(clause_ids)
            else:
                if current:
                    current.append(16)  # space separator
                current.extend(clause_ids)

        if current:
            token_chunks.append(current)
        return token_chunks

    def synthesize(
        self,
        text: str,
        voice_id: str,
        speed: float = 1.0,
    ) -> tuple[np.ndarray, int]:
        """Synthesize text with the specified Kokoro-82M ONNX voice (returns float32, 24000 Hz)."""
        with self._lock:
            desc = self._voices.get(voice_id)
            if desc is None:
                raise ValueError(f"Unknown Kokoro voice: {voice_id}")
            norm_text = normalize_text_for_kokoro(text, lang=desc.lang)
            if not norm_text:
                return np.zeros(100, dtype=np.float32), KOKORO_SAMPLE_RATE

            chunks = self._phonemize_to_chunks(norm_text, desc.espeak_lang)
            if not chunks:
                return np.zeros(100, dtype=np.float32), KOKORO_SAMPLE_RATE

            sess, meta = self._get_session(desc.model_path)
            speed_arr = np.array([max(0.75, min(1.35, float(speed)))], dtype=np.float32)
            pause = np.zeros(int(KOKORO_SAMPLE_RATE * 0.07), dtype=np.float32)
            audio_parts: list[np.ndarray] = []

            for c_idx, tok_ids in enumerate(chunks):
                padded = np.array([[0, *tok_ids, 0]], dtype=np.int64)
                style_idx = min(len(tok_ids), desc.style_table.shape[0] - 1)
                style_vec = desc.style_table[style_idx]
                style_arr = (
                    style_vec.reshape(1, 1, 256).astype(np.float32)
                    if meta["style_3d"]
                    else style_vec.reshape(1, 256).astype(np.float32)
                )
                feed = {
                    meta["tok_name"]: padded,
                    "style": style_arr,
                    "speed": speed_arr,
                }
                out = sess.run([meta["output_name"]], feed)[0]
                wav = np.asarray(out, dtype=np.float32).reshape(-1)
                if wav.size > 0:
                    if c_idx > 0 and audio_parts:
                        audio_parts.append(pause)
                    audio_parts.append(wav)

            if not audio_parts:
                return np.zeros(100, dtype=np.float32), KOKORO_SAMPLE_RATE
            merged = np.concatenate(audio_parts)
            rms = float(np.sqrt(np.mean(merged * merged))) if merged.size else 0.0
            if 0.005 < rms < 0.11:
                merged = merged * min(2.4, 0.115 / rms)
            peak = float(np.max(np.abs(merged))) if merged.size else 0.0
            if peak > 0.96:
                merged = merged * (0.94 / peak)
            return merged.astype(np.float32), KOKORO_SAMPLE_RATE
