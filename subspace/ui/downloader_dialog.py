"""SUBSPACE — HuggingFace GGUF, Whisper STT & Kokoro-82M / Piper HQ Voice Downloader Dialog."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.hf_downloader import (
    RECOMMENDED_GGUF_MODELS,
    HFDownloadWorker,
    HFRepoListWorker,
    KokoroVoiceDownloadWorker,
)
from core.llm_client import LLMClient
from core.stt_whisper import WHISPER_MODELS, WhisperDownloadWorker, WhisperSTT
from core.tts_pipeline import TTSPipeline


class _ActivateLLMWorker(QThread):
    """Background worker to restart llama.cpp with a newly downloaded GGUF model."""

    finished_ok = Signal(bool)

    def __init__(self, llm_client: LLMClient, preferred_model: Path | None) -> None:
        super().__init__()
        self.llm_client = llm_client
        self.preferred_model = preferred_model

    def run(self) -> None:
        self.llm_client.shutdown()
        ok = self.llm_client.initialize_backend(preferred_model=self.preferred_model)
        self.finished_ok.emit(ok)


class HFDownloaderDialog(QDialog):
    """Unified Model Configuration & Downloader for HuggingFace GGUF & Whisper STT."""

    model_activated = Signal()
    whisper_model_changed = Signal(str)

    def __init__(
        self,
        llm_client: LLMClient,
        stt_engine: WhisperSTT | None = None,
        tts_pipeline: TTSPipeline | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.llm_client = llm_client
        self.stt_engine = stt_engine
        self.tts_pipeline = tts_pipeline
        self.models_dir = self.llm_client.base_dir / "models"
        self.voices_dir = self.llm_client.base_dir / "voices"
        self._list_worker: HFRepoListWorker | None = None
        self._dl_worker: HFDownloadWorker | None = None
        self._whisper_worker: WhisperDownloadWorker | None = None
        self._kokoro_worker: KokoroVoiceDownloadWorker | None = None
        self._activate_worker: _ActivateLLMWorker | None = None
        self._last_downloaded_path: Path | None = None

        self.setWindowTitle("SUBSPACE // AI & WHISPER MODEL CONFIGURATION & DOWNLOAD")
        self.setMinimumWidth(640)
        self.setModal(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        tabs = QTabWidget()
        root.addWidget(tabs, 1)

        # ---------------- TAB 1: LLM / GGUF DOWNLOADER ----------------
        llm_tab = QWidget()
        llm_layout = QVBoxLayout(llm_tab)
        llm_layout.setSpacing(10)

        hdr = QLabel("HUGGINGFACE AI MODEL DOWNLOADER (./models/)")
        hdr.setObjectName("SectionHeader")
        llm_layout.addWidget(hdr)

        card = QFrame()
        card.setObjectName("PanelCard")
        form = QFormLayout(card)
        form.setContentsMargins(12, 12, 12, 12)
        form.setSpacing(10)

        self.preset_combo = QComboBox()
        for rec in RECOMMENDED_GGUF_MODELS:
            self.preset_combo.addItem(rec.label, (rec.repo_id, rec.filename, rec.note))
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        form.addRow("EMPFOHLENE MODELLE:", self.preset_combo)

        self.note_lbl = QLabel()
        self.note_lbl.setObjectName("MetaMuted")
        self.note_lbl.setWordWrap(True)
        form.addRow("HINWEIS:", self.note_lbl)

        repo_row = QHBoxLayout()
        self.repo_edit = QLineEdit()
        self.fetch_btn = QPushButton("FETCH .GGUF FILES")
        self.fetch_btn.clicked.connect(self._on_fetch_files)
        repo_row.addWidget(self.repo_edit, 1)
        repo_row.addWidget(self.fetch_btn)
        form.addRow("HF REPO ID:", repo_row)

        self.file_combo = QComboBox()
        form.addRow("GGUF DATEI:", self.file_combo)

        llm_layout.addWidget(card)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("READY")
        llm_layout.addWidget(self.progress_bar)

        self.status_lbl = QLabel(f"Zielordner: {self.models_dir}")
        self.status_lbl.setObjectName("MetaMuted")
        self.status_lbl.setWordWrap(True)
        llm_layout.addWidget(self.status_lbl)

        btn_row = QHBoxLayout()
        self.download_btn = QPushButton("DOWNLOAD TO ./models/")
        self.download_btn.setObjectName("PrimaryActionBtn")
        self.download_btn.clicked.connect(self._on_start_download)

        self.cancel_dl_btn = QPushButton("CANCEL")
        self.cancel_dl_btn.setEnabled(False)
        self.cancel_dl_btn.clicked.connect(self._on_cancel_download)

        self.activate_btn = QPushButton("LOAD IN LLAMA.CPP")
        self.activate_btn.clicked.connect(self._on_activate_model)

        btn_row.addWidget(self.download_btn)
        btn_row.addWidget(self.cancel_dl_btn)
        btn_row.addWidget(self.activate_btn)
        btn_row.addStretch(1)
        llm_layout.addLayout(btn_row)

        tabs.addTab(llm_tab, "LLM // GGUF DOWNLOAD")

        # ---------------- TAB 2: WHISPER STT CONFIG & DOWNLOAD ----------------
        if self.stt_engine is not None:
            w_tab = QWidget()
            w_layout = QVBoxLayout(w_tab)
            w_layout.setSpacing(10)

            w_hdr = QLabel("WHISPER SPEECH-TO-TEXT KONFIGURATION & DOWNLOAD")
            w_hdr.setObjectName("SectionHeader")
            w_layout.addWidget(w_hdr)

            w_card = QFrame()
            w_card.setObjectName("PanelCard")
            w_form = QFormLayout(w_card)
            w_form.setContentsMargins(12, 12, 12, 12)
            w_form.setSpacing(10)

            self.w_model_combo = QComboBox()
            for wid, wlabel in WHISPER_MODELS.items():
                self.w_model_combo.addItem(wlabel, wid)
            cur_idx = self.w_model_combo.findData(self.stt_engine.selected_model)
            if cur_idx >= 0:
                self.w_model_combo.setCurrentIndex(cur_idx)
            self.w_model_combo.currentIndexChanged.connect(self._on_whisper_combo_changed)

            self.w_device_lbl = QLabel(self.stt_engine.device_summary())
            self.w_device_lbl.setObjectName("MetaValue")

            self.w_cache_lbl = QLabel()
            self.w_cache_lbl.setObjectName("MetaMuted")

            self.w_dir_lbl = QLabel(str(self.stt_engine.whisper_dir))
            self.w_dir_lbl.setObjectName("MetaMuted")
            self.w_dir_lbl.setWordWrap(True)

            w_form.addRow("WHISPER MODELL:", self.w_model_combo)
            w_form.addRow("COMPUTE DEVICE:", self.w_device_lbl)
            w_form.addRow("CACHE-STATUS:", self.w_cache_lbl)
            w_form.addRow("CACHE-ORDNER:", self.w_dir_lbl)
            w_layout.addWidget(w_card)

            self.w_progress = QProgressBar()
            self.w_progress.setRange(0, 100)
            self.w_progress.setValue(0)
            self.w_progress.setFormat("IDLE")
            w_layout.addWidget(self.w_progress)

            self.w_status_lbl = QLabel("Wähle ein Whisper-Modell und lade es bei Bedarf vorab herunter.")
            self.w_status_lbl.setObjectName("MetaMuted")
            self.w_status_lbl.setWordWrap(True)
            w_layout.addWidget(self.w_status_lbl)

            w_btn_row = QHBoxLayout()
            self.w_download_btn = QPushButton("DOWNLOAD & LOAD WHISPER MODEL")
            self.w_download_btn.setObjectName("PrimaryActionBtn")
            self.w_download_btn.clicked.connect(self._on_download_whisper)
            w_btn_row.addWidget(self.w_download_btn)
            w_btn_row.addStretch(1)
            w_layout.addLayout(w_btn_row)
            w_layout.addStretch(1)

            tabs.addTab(w_tab, "WHISPER // STT CONFIG")
            self._refresh_whisper_cache_status()

        # --- TAB 3: KOKORO-82M HQ VOICES (DE & EN, 0 MB VRAM) ---
        from core.kokoro_engine import KOKORO_VOICE_PACKS, is_pack_installed

        k_tab = QWidget()
        k_layout = QVBoxLayout(k_tab)
        k_layout.setSpacing(8)
        k_hdr = QLabel("KOKORO-82M HQ NEURAL VOICES (DE & EN — 0 MB VRAM, CPU ONNX)")
        k_hdr.setObjectName("SectionHeader")
        k_layout.addWidget(k_hdr)

        k_card = QFrame()
        k_card.setObjectName("PanelCard")
        k_form = QFormLayout(k_card)
        k_form.setContentsMargins(12, 10, 12, 10)
        k_form.setSpacing(8)

        self.k_pack_combo = QComboBox()
        for spec in KOKORO_VOICE_PACKS:
            inst = " [✓ INSTALLED]" if is_pack_installed(self.voices_dir, spec) else ""
            self.k_pack_combo.addItem(f"{spec.title_de}{inst}", spec.pack_id)
        self.k_status_lbl = QLabel(f"Voices folder: {self.voices_dir}")
        self.k_status_lbl.setObjectName("MetaMuted")
        self.k_status_lbl.setWordWrap(True)
        k_form.addRow("VOICE PACK:", self.k_pack_combo)
        k_form.addRow("STATUS:", self.k_status_lbl)
        k_layout.addWidget(k_card)

        self.k_progress = QProgressBar()
        self.k_progress.setRange(0, 100)
        self.k_progress.setValue(0)
        self.k_progress.setFormat("READY")
        k_layout.addWidget(self.k_progress)

        k_btn_row = QHBoxLayout()
        self.k_download_btn = QPushButton("DOWNLOAD KOKORO VOICE PACK")
        self.k_download_btn.setObjectName("PrimaryActionBtn")
        self.k_download_btn.clicked.connect(self._on_download_kokoro_pack)
        k_btn_row.addWidget(self.k_download_btn)
        k_btn_row.addStretch(1)
        k_layout.addLayout(k_btn_row)
        k_layout.addStretch(1)
        tabs.addTab(k_tab, "KOKORO-82M // VOICES")

        footer_row = QHBoxLayout()
        footer_row.addStretch(1)
        self.close_btn = QPushButton("CLOSE")
        self.close_btn.clicked.connect(self.accept)
        footer_row.addWidget(self.close_btn)
        root.addLayout(footer_row)

        self._on_preset_changed()

    def _on_whisper_combo_changed(self) -> None:
        if self.stt_engine is None:
            return
        model_id = str(self.w_model_combo.currentData() or "large-v3-turbo")
        self.stt_engine.set_model(model_id)
        self.whisper_model_changed.emit(model_id)
        self._refresh_whisper_cache_status()

    def _refresh_whisper_cache_status(self) -> None:
        if self.stt_engine is None:
            return
        model_id = str(self.w_model_combo.currentData() or "large-v3-turbo")
        cached = self.stt_engine.is_model_cached(model_id)
        self.w_cache_lbl.setText(
            "BEREIT / CACHED IN ./models/whisper/"
            if cached
            else "NICHT HERUNTERGELADEN (wird beim Download geholt)"
        )

    def _on_download_whisper(self) -> None:
        if self.stt_engine is None:
            return
        model_id = str(self.w_model_combo.currentData() or "large-v3-turbo")
        self.stt_engine.set_model(model_id)
        self.whisper_model_changed.emit(model_id)
        self.w_download_btn.setEnabled(False)
        self.w_progress.setRange(0, 0)  # Indeterminate busy indicator
        self.w_status_lbl.setText(f"Lade Whisper '{model_id}' herunter / initialisiere...")

        self._whisper_worker = WhisperDownloadWorker(self.stt_engine, model_id)
        self._whisper_worker.status_changed.connect(self.w_status_lbl.setText)
        self._whisper_worker.finished_ok.connect(self._on_whisper_dl_ok)
        self._whisper_worker.failed.connect(self._on_whisper_dl_fail)
        self._whisper_worker.start()

    def _on_whisper_dl_ok(self, model_id: str) -> None:
        self.w_download_btn.setEnabled(True)
        self.w_progress.setRange(0, 100)
        self.w_progress.setValue(100)
        self.w_progress.setFormat("READY")
        self.w_status_lbl.setText(f"Whisper '{model_id}' geladen und einsatzbereit!")
        self._refresh_whisper_cache_status()

    def _on_whisper_dl_fail(self, err: str) -> None:
        self.w_download_btn.setEnabled(True)
        self.w_progress.setRange(0, 100)
        self.w_progress.setValue(0)
        self.w_progress.setFormat("ERROR")
        self.w_status_lbl.setText(f"Whisper-Fehler: {err}")

    def _on_preset_changed(self) -> None:
        data = self.preset_combo.currentData()
        if not data:
            return
        repo_id, filename, note = data
        self.repo_edit.setText(repo_id)
        self.note_lbl.setText(note)
        self.file_combo.clear()
        self.file_combo.addItem(filename, filename)

    def _on_fetch_files(self) -> None:
        repo_id = self.repo_edit.text().strip()
        if not repo_id:
            return
        self.fetch_btn.setEnabled(False)
        self.status_lbl.setText(f"Suche .gguf Dateien in {repo_id}...")
        self._list_worker = HFRepoListWorker(repo_id)
        self._list_worker.files_ready.connect(self._on_files_ready)
        self._list_worker.failed.connect(self._on_fetch_failed)
        self._list_worker.start()

    def _on_files_ready(self, files: list) -> None:
        self.fetch_btn.setEnabled(True)
        self.file_combo.clear()
        if not files:
            self.status_lbl.setText("Keine .gguf Dateien in diesem Repository gefunden.")
            return
        for path, size in files:
            gb = size / (1024**3)
            label = f"{path} ({gb:.2f} GB)" if size > 0 else path
            self.file_combo.addItem(label, path)
        self.status_lbl.setText(f"{len(files)} .gguf Dateien gefunden.")

    def _on_fetch_failed(self, err: str) -> None:
        self.fetch_btn.setEnabled(True)
        self.status_lbl.setText(f"Repo-Abfrage fehlgeschlagen: {err}")

    def _on_start_download(self) -> None:
        repo_id = self.repo_edit.text().strip()
        filename = str(self.file_combo.currentData() or "").strip()
        if not repo_id or not filename:
            return
        self.download_btn.setEnabled(False)
        self.cancel_dl_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self.status_lbl.setText(f"Downloading {filename} from {repo_id}...")

        self._dl_worker = HFDownloadWorker(repo_id, filename, self.models_dir)
        self._dl_worker.progress.connect(self._on_dl_progress)
        self._dl_worker.finished_ok.connect(self._on_dl_finished)
        self._dl_worker.failed.connect(self._on_dl_failed)
        self._dl_worker.start()

    def _on_cancel_download(self) -> None:
        if self._dl_worker is not None:
            self._dl_worker.cancel()

    def _on_dl_progress(self, downloaded: int, total: int) -> None:
        dl_mb = downloaded / (1024**2)
        if total > 0:
            pct = int(min(100, (downloaded * 100) // total))
            tot_mb = total / (1024**2)
            self.progress_bar.setValue(pct)
            self.progress_bar.setFormat(f"{pct}%  ({dl_mb:.1f} / {tot_mb:.1f} MB)")
        else:
            self.progress_bar.setFormat(f"{dl_mb:.1f} MB")

    def _on_dl_finished(self, dest_path: str) -> None:
        self.download_btn.setEnabled(True)
        self.cancel_dl_btn.setEnabled(False)
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat("DOWNLOAD COMPLETE")
        self._last_downloaded_path = Path(dest_path)
        self.status_lbl.setText(f"Gespeichert: {dest_path}")

    def _on_dl_failed(self, err: str) -> None:
        self.download_btn.setEnabled(True)
        self.cancel_dl_btn.setEnabled(False)
        self.progress_bar.setFormat("FAILED / CANCELLED")
        self.status_lbl.setText(f"Download-Fehler: {err}")

    def _on_activate_model(self) -> None:
        preferred = self._last_downloaded_path
        if preferred is None or not preferred.exists():
            sel_name = Path(str(self.file_combo.currentData() or "")).name
            if sel_name:
                cand = self.models_dir / sel_name
                if cand.exists():
                    preferred = cand

        self.activate_btn.setEnabled(False)
        self.status_lbl.setText("Starte llama.cpp im Hintergrund mit Modell aus ./models/...")
        self._activate_worker = _ActivateLLMWorker(self.llm_client, preferred)
        self._activate_worker.finished_ok.connect(self._on_activate_finished)
        self._activate_worker.start()

    def _on_activate_finished(self, ok: bool) -> None:
        self.activate_btn.setEnabled(True)
        if ok:
            self.status_lbl.setText(f"Aktiv: {self.llm_client.engine_status_label}")
            self.model_activated.emit()
        else:
            self.status_lbl.setText("Kein .gguf Modell gestartet (Mock-Modus aktiv).")

    def _on_download_kokoro_pack(self) -> None:
        pack_id = str(self.k_pack_combo.currentData() or "")
        if not pack_id:
            return
        if self._kokoro_worker is not None and self._kokoro_worker.isRunning():
            return
        self.k_download_btn.setEnabled(False)
        self.k_progress.setValue(0)
        self.k_progress.setFormat("DOWNLOADING...")
        self.k_status_lbl.setText(f"Downloading {pack_id} into {self.voices_dir}...")
        self._kokoro_worker = KokoroVoiceDownloadWorker(self.voices_dir, pack_id)
        self._kokoro_worker.progress.connect(
            lambda pct, msg: (self.k_progress.setValue(pct), self.k_progress.setFormat(f"{pct}%"), self.k_status_lbl.setText(msg))
        )
        self._kokoro_worker.finished_ok.connect(self._on_kokoro_dl_done)
        self._kokoro_worker.failed.connect(self._on_kokoro_dl_failed)
        self._kokoro_worker.start()

    def _on_kokoro_dl_done(self, pack_id: str) -> None:
        from core.kokoro_engine import KOKORO_VOICE_PACKS, is_pack_installed

        self.k_download_btn.setEnabled(True)
        self.k_progress.setValue(100)
        self.k_progress.setFormat("INSTALLED ✓")
        self.k_status_lbl.setText(f"✓ Installed {pack_id} — Kokoro-82M voices reloaded!")
        for idx, spec in enumerate(KOKORO_VOICE_PACKS):
            inst = " [✓ INSTALLED]" if is_pack_installed(self.voices_dir, spec) else ""
            if idx < self.k_pack_combo.count():
                self.k_pack_combo.setItemText(idx, f"{spec.title_de}{inst}")
        if self.tts_pipeline is not None:
            self.tts_pipeline.reload_voices()
        self.model_activated.emit()

    def _on_kokoro_dl_failed(self, err: str) -> None:
        self.k_download_btn.setEnabled(True)
        self.k_progress.setFormat("ERROR")
        self.k_status_lbl.setText(f"Download error: {err}")

    def _cleanup_workers(self) -> None:
        if self._dl_worker is not None and self._dl_worker.isRunning():
            self._dl_worker.cancel()
            self._dl_worker.wait(1500)
        if self._whisper_worker is not None and self._whisper_worker.isRunning():
            self._whisper_worker.wait(1500)
        if self._kokoro_worker is not None and self._kokoro_worker.isRunning():
            self._kokoro_worker.wait(1500)
        if self._activate_worker is not None and self._activate_worker.isRunning():
            self._activate_worker.wait(2000)

    def done(self, result: int) -> None:
        self._cleanup_workers()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._cleanup_workers()
        super().closeEvent(event)


