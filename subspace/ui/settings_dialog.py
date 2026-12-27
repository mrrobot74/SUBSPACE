"""SUBSPACE — Compact Tabbed Bridge, Audio, Gameplay & AI Sampling Settings Dialog."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from audio.sound_engine import MUSIC_STYLES, SoundEngine
from core.config import ConfigManager


class AudioSettingsDialog(QDialog):
    """Compact tabbed settings dialog for Audio, Gameplay (DE/EN & 18+), and AI Engine & Sampling."""

    settings_changed = Signal()

    def __init__(
        self,
        sound_engine: SoundEngine,
        config: ConfigManager | None = None,
        language: str = "DE",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.sound_engine = sound_engine
        self.config = config
        up_l = str(language or "DE").upper()
        self._lang = "PL" if up_l.startswith("PL") else ("EN" if up_l.startswith("EN") else "DE")
        de = self._lang == "DE"
        pl = self._lang == "PL"
        self.setWindowTitle(
            "SUBSPACE // EINSTELLUNGEN"
            if de
            else ("SUBSPACE // USTAWIENIA MOSTKA I AI" if pl else "SUBSPACE // BRIDGE & AI SETTINGS")
        )
        self.setMinimumWidth(520)
        self.setMaximumHeight(470)
        self.setModal(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        hdr = QLabel(
            "BRÜCKEN-, AUDIO- & KI-EINSTELLUNGEN"
            if de
            else ("USTAWIENIA MOSTKA, AUDIO I AI" if pl else "BRIDGE, AUDIO & AI SETTINGS")
        )
        hdr.setObjectName("SectionHeader")
        root.addWidget(hdr)

        tabs = QTabWidget()

        # --- TAB 1: AUDIO ---
        audio_tab = QWidget()
        form = QFormLayout(audio_tab)
        form.setContentsMargins(10, 10, 10, 10)
        form.setSpacing(8)

        def _make_slider_row(initial_pct: int, on_change) -> tuple[QSlider, QLabel, QHBoxLayout]:
            row = QHBoxLayout()
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(initial_pct)
            val_lbl = QLabel(f"{initial_pct}%")
            val_lbl.setMinimumWidth(38)
            slider.valueChanged.connect(lambda v: (val_lbl.setText(f"{v}%"), on_change(v / 100.0)))
            row.addWidget(slider, 1)
            row.addWidget(val_lbl)
            return slider, val_lbl, row

        self.sfx_slider, _, sfx_row = _make_slider_row(
            int(round(self.sound_engine._sfx_volume * 100)),
            self._on_sfx,
        )
        self.music_slider, _, music_row = _make_slider_row(
            int(round(self.sound_engine._music_volume * 100)),
            self._on_music,
        )
        self.reactor_slider, _, reactor_row = _make_slider_row(
            int(round(self.sound_engine._reactor_volume * 100)),
            self._on_reactor,
        )
        self.voice_slider, _, voice_row = _make_slider_row(
            int(round(self.sound_engine._voice_volume * 100)),
            self._on_voice,
        )

        style_row = QHBoxLayout()
        self.style_combo = QComboBox()
        for mkey, mlabel in MUSIC_STYLES.items():
            self.style_combo.addItem(mlabel, mkey)
        idx = self.style_combo.findData(self.sound_engine._music_style)
        if idx >= 0:
            self.style_combo.setCurrentIndex(idx)
        self.style_combo.currentIndexChanged.connect(self._on_style)
        new_track_btn = QPushButton("NEUER TRACK" if de else "NEW TRACK")
        new_track_btn.clicked.connect(self._on_style)
        style_row.addWidget(self.style_combo, 1)
        style_row.addWidget(new_track_btn)

        form.addRow("AUDIOFX (SFX):", sfx_row)
        form.addRow("SCI-FI MUSIC:", music_row)
        form.addRow("MUSIC STYLE:", style_row)
        form.addRow("REACTOR HUM:", reactor_row)
        form.addRow("CREW VOICE:", voice_row)
        tabs.addTab(audio_tab, "🔊 AUDIO")

        # --- TAB 2: GAMEPLAY & LANGUAGE ---
        story_tab = QWidget()
        story_form = QFormLayout(story_tab)
        story_form.setContentsMargins(10, 10, 10, 10)
        story_form.setSpacing(8)

        gcfg = self.config.section("gameplay") if self.config is not None else {}
        scfg = self.config.section("stt") if self.config is not None else {}

        self.lang_combo = QComboBox()
        self.lang_combo.addItem("Deutsch (DE — Kokoro DE Stimmen + DE UI)", "DE")
        self.lang_combo.addItem("English (EN — Kokoro EN Voices + EN UI)", "EN")
        self.lang_combo.addItem("Polski (PL — Piper PL HQ + PL UI)", "PL")
        cur_lang = str(gcfg.get("last_language", self._lang)).upper()
        cur_code = "PL" if cur_lang.startswith("PL") else ("EN" if cur_lang.startswith("EN") else "DE")
        l_idx = self.lang_combo.findData(cur_code)
        if l_idx >= 0:
            self.lang_combo.setCurrentIndex(l_idx)
        self.lang_combo.setToolTip(
            "Schaltet Spielsprache, Brücken-UI, KI-Antworten und HQ-Stimmen automatisch zwischen DE, EN und PL um."
            if de
            else (
                "Automatycznie przełącza język gry, interfejs mostka, dialogi AI oraz głosy HQ między DE, EN i PL."
                if pl
                else "Automatically switches game language, bridge UI, AI dialog, and HQ neural voices between DE, EN, and PL."
            )
        )

        self.auto_story_chk = QCheckBox(
            "Automatischer Szenen-Fortschritt (Hörspiel-Modus)"
            if de
            else ("Automatyczny postęp scen (tryb słuchowiska)" if pl else "Automatic scene progression (Audio Drama mode)")
        )
        self.auto_story_chk.setChecked(bool(gcfg.get("auto_story", True)))

        self.auto_delay_spin = QSpinBox()
        self.auto_delay_spin.setRange(2, 60)
        self.auto_delay_spin.setSuffix(" s")
        self.auto_delay_spin.setValue(int(gcfg.get("auto_story_seconds", 6)))

        self.barge_in_chk = QCheckBox(
            "Barge-In (Sprachausgabe unterbrechen, wenn Captain spricht)"
            if de
            else ("Barge-In (przerwij mowę załogi, gdy mówi Kapitan)" if pl else "Barge-In (interrupt crew speech when Captain speaks)")
        )
        self.barge_in_chk.setChecked(bool(scfg.get("barge_in", False)))

        self.mature_mode_chk = QCheckBox(
            "Grimdark / 18+ — Standard: AN (Ungehemmte KI, Horror, Meuterei && Schwarzmarkt)"
            if de
            else (
                "Grimdark / 18+ — Domyślnie: WŁ. (Bez filtra AI, Horror, Bunt && Czarny Rynek)"
                if pl
                else "Grimdark / 18+ — Default: ON (Unfiltered AI, Horror, Mutiny && Black Market)"
            )
        )
        self.mature_mode_chk.setStyleSheet("color: #FF8FA3;")
        self.mature_mode_chk.setChecked(bool(gcfg.get("mature_mode", True)))

        story_form.addRow("SPRACHE / LANG:" if de else ("JĘZYK / LANG:" if pl else "LANGUAGE:"), self.lang_combo)
        story_form.addRow("AUTO-STORY:", self.auto_story_chk)
        story_form.addRow("PAUSENZEIT:" if de else ("OPÓŹNIENIE:" if pl else "PAUSE DELAY:"), self.auto_delay_spin)
        story_form.addRow("HANDS-FREE:", self.barge_in_chk)
        story_form.addRow("GRIMDARK (18+):", self.mature_mode_chk)
        tabs.addTab(story_tab, "🎮 GAMEPLAY")

        # --- TAB 3: AI ENGINE & SAMPLING ---
        llm_tab = QWidget()
        llm_form = QFormLayout(llm_tab)
        llm_form.setContentsMargins(10, 8, 10, 8)
        llm_form.setSpacing(6)

        lcfg = self.config.section("llm") if self.config is not None else {}
        self.server_url_edit = QLineEdit(str(lcfg.get("server_url", "http://127.0.0.1:8080")))
        self.server_url_edit.setPlaceholderText("http://127.0.0.1:8080")
        self.server_url_edit.setToolTip(
            "Adresse des lokalen oder externen llama.cpp-Servers (Standard: http://127.0.0.1:8080)"
            if de
            else (
                "Adres lokalnego lub zdalnego serwera llama.cpp (domyślnie: http://127.0.0.1:8080)"
                if pl
                else "Address of local or remote llama.cpp server (default: http://127.0.0.1:8080)"
            )
        )
        llm_form.addRow("SERVER URL:", self.server_url_edit)

        self.thinking_combo = QComboBox()
        if de:
            self.thinking_combo.addItem("OFF (Schnellste Reaktion, ~3s/Zug)", "OFF")
            self.thinking_combo.addItem("HYBRID (Thinking für Episoden-Plot, Empfohlen)", "HYBRID")
            self.thinking_combo.addItem("FULL (Thinking pro Zug — tiefer, langsamer)", "FULL")
        else:
            self.thinking_combo.addItem("OFF (Fastest response, ~3s/turn)", "OFF")
            self.thinking_combo.addItem("HYBRID (Thinking for episode plot, Recommended)", "HYBRID")
            self.thinking_combo.addItem("FULL (Thinking every turn — deeper, slower)", "FULL")
        self.thinking_combo.setToolTip(
            "Steuert internes Chain-of-Thought-Nachdenken (z. B. bei Gemma-4 / DeepSeek / Qwen3).\n"
            "• OFF: Sofortige Antwort (~3s)\n"
            "• HYBRID: Nur für Episoden-Plot (empfohlen)\n"
            "• FULL: Nachdenken bei jedem Zug & Computer-Chat"
            if de
            else "Controls internal chain-of-thought reasoning (Gemma-4 / DeepSeek / Qwen3).\n"
            "• OFF: Fastest response (~3s)\n"
            "• HYBRID: Episode plot only (recommended)\n"
            "• FULL: Reasoning on every turn & ship computer chat"
        )
        t_idx = self.thinking_combo.findData(str(lcfg.get("thinking_mode", "HYBRID")).upper())
        if t_idx >= 0:
            self.thinking_combo.setCurrentIndex(t_idx)

        self.thinking_budget_combo = QComboBox()
        if de:
            self.thinking_budget_combo.addItem("LOW — 256 Tokens (Schnell, ideal für FULL)", 256)
            self.thinking_budget_combo.addItem("MEDIUM — 512 Tokens (Empfohlen)", 512)
            self.thinking_budget_combo.addItem("HIGH — 1024 Tokens (Tiefe Planung)", 1024)
            self.thinking_budget_combo.addItem("MAX — Unbegrenzt (-1, langsam)", -1)
        else:
            self.thinking_budget_combo.addItem("LOW — 256 Tokens (Fast, ideal for FULL)", 256)
            self.thinking_budget_combo.addItem("MEDIUM — 512 Tokens (Recommended)", 512)
            self.thinking_budget_combo.addItem("HIGH — 1024 Tokens (Deep planning)", 1024)
            self.thinking_budget_combo.addItem("MAX — Unlimited (-1, slow)", -1)
        self.thinking_budget_combo.setToolTip(
            "Maximale Denk-Tokens pro Zug (--reasoning-budget).\n• 256–512: Schnell & fokussiert\n• 1024 / MAX: Tiefere Planung, längere Antwortzeit"
            if de
            else "Maximum reasoning tokens per turn (--reasoning-budget).\n• 256–512: Fast & focused\n• 1024 / MAX: Deeper planning, slower replies"
        )
        b_idx = self.thinking_budget_combo.findData(int(lcfg.get("thinking_budget", 512)))
        if b_idx >= 0:
            self.thinking_budget_combo.setCurrentIndex(b_idx)

        ctx_hist_row = QHBoxLayout()
        ctx_hist_row.setSpacing(8)
        self.ctx_combo = QComboBox()
        self.ctx_combo.addItem("8K (8192)", 8192)
        self.ctx_combo.addItem("16K (16384)", 16384)
        self.ctx_combo.addItem("32K (32768)", 32768)
        self.ctx_combo.setToolTip(
            "Kontextfenster des lokalen llama-server (-c). Größer = längeres Gedächtnis, mehr VRAM (startet Server neu)."
            if de
            else "Local llama-server context window (-c). Larger = longer memory, more VRAM (restarts local server)."
        )
        c_idx = self.ctx_combo.findData(int(lcfg.get("context_size", 16384)))
        if c_idx >= 0:
            self.ctx_combo.setCurrentIndex(c_idx)

        self.history_spin = QSpinBox()
        self.history_spin.setRange(2, 16)
        self.history_spin.setSuffix(" Züge" if de else (" tur" if pl else " turns"))
        self.history_spin.setToolTip(
            "Anzahl vergangener Züge im Episoden-Gedächtnis (KV-Cache-optimiert)."
            if de
            else "Number of past turns kept in episode memory (KV-cache optimized)."
        )
        self.history_spin.setValue(int(lcfg.get("history_turns", 7)))
        ctx_hist_row.addWidget(self.ctx_combo, 1)
        ctx_hist_row.addWidget(QLabel("HISTORY:"))
        ctx_hist_row.addWidget(self.history_spin)

        llm_form.addRow("AI THINKING:", self.thinking_combo)
        llm_form.addRow("THINKING DEPTH:", self.thinking_budget_combo)
        llm_form.addRow("CONTEXT / HIST:", ctx_hist_row)

        samp_hdr = QLabel(
            "KI-SAMPLING & ANTI-REPEAT (LIVE — HOVER FÜR TOOLTIP)"
            if de
            else "AI SAMPLING & ANTI-REPEAT (LIVE — HOVER FOR TOOLTIP)"
        )
        samp_hdr.setStyleSheet("color: #6EE7FF; font-size: 10px; font-weight: bold; padding-top: 2px;")
        llm_form.addRow(samp_hdr)

        samp_grid = QGridLayout()
        samp_grid.setSpacing(5)

        def _make_dspin(
            lo: float, hi: float, step: float, val: float, tip: str
        ) -> QDoubleSpinBox:
            sp = QDoubleSpinBox()
            sp.setDecimals(2)
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            sp.setValue(val)
            sp.setToolTip(tip)
            return sp

        tip_temp = (
            "Temperature (Kreativität / Zufälligkeit)\n"
            "• Empfohlen: 0.65 – 0.85 (Standard: 0.75)\n"
            "• Niedrig (0.3–0.5): sachlich, wiederholt sich aber schneller.\n"
            "• Zu hoch (> 1.0): sehr wild — 9B-Modelle können bei JSON abschmieren!"
            if de
            else "Temperature (Creativity / Randomness)\n"
            "• Recommended: 0.65 – 0.85 (Default: 0.75)\n"
            "• Low (0.3–0.5): factual, but repeats sooner.\n"
            "• Too high (> 1.0): chaotic — 9B models may break JSON!"
        )
        tip_top_p = (
            "Top-P (Nucleus Sampling)\n"
            "• Empfohlen: 0.88 – 0.95 (Standard: 0.92)\n"
            "• Schneidet extrem unwahrscheinliche Quatsch-Tokens ab, behält aber kreativen Wortschatz."
            if de
            else "Top-P (Nucleus Sampling)\n"
            "• Recommended: 0.88 – 0.95 (Default: 0.92)\n"
            "• Trims ultra-low-probability junk tokens while preserving rich vocabulary."
        )
        tip_rep_pen = (
            "Repeat Penalty (Multiplikative Wiederholungs-Bremse)\n"
            "• Empfohlen: 1.05 – 1.12 (Standard: 1.08)\n"
            "• 1.00 = aus. Verhindert wörtliche Text-Schleifen.\n"
            "• ACHTUNG: Werte > 1.15 mit großem repeat_last_n können JSON-Zeichen wie \" oder } kaputtmachen!"
            if de
            else "Repeat Penalty (Multiplicative repetition damper)\n"
            "• Recommended: 1.05 – 1.12 (Default: 1.08)\n"
            "• 1.00 = off. Prevents verbatim loops.\n"
            "• WARNING: Values > 1.15 with large repeat_last_n can break JSON tokens like \" or }!"
        )
        tip_rep_n = (
            "Repeat Last N (Rückblick-Fenster in Tokens für Repeat Penalty)\n"
            "• Empfohlen: 128 – 384 (Standard: 256)\n"
            "• 0 = aus. Bestimmt, wie weit zurück Wiederholungen bestraft werden.\n"
            "• ACHTUNG: Sehr große Werte (z. B. 1024) bestrafen auch JSON-Keys aus dem System-Prompt -> Token-Kollaps!"
            if de
            else "Repeat Last N (Lookback window in tokens for Repeat Penalty)\n"
            "• Recommended: 128 – 384 (Default: 256)\n"
            "• 0 = off. Controls how far back repetitions are penalized.\n"
            "• WARNING: Huge values (e.g. 1024) also penalize JSON keys from the system prompt -> token collapse!"
        )
        tip_pres = (
            "Presence Penalty (Neue Themen & frische Formulierungen)\n"
            "• Empfohlen: 0.10 – 0.35 (Standard: 0.15)\n"
            "• Bestraft jedes schon verwendete Token pauschal einmal — super für neue Witze & Ideen.\n"
            "• Zu hoch (> 0.60): Modell weicht auf Code-Müll oder wirres Englisch aus."
            if de
            else "Presence Penalty (Fresh topics & varied phrasing)\n"
            "• Recommended: 0.10 – 0.35 (Default: 0.15)\n"
            "• Penalizes any previously used token once — great for fresh jokes & ideas.\n"
            "• Too high (> 0.60): model drifts into code garbage or broken prose."
        )
        tip_freq = (
            "Frequency Penalty (Strafe je nach Häufigkeit eines Tokens)\n"
            "• Empfohlen: 0.00 – 0.15 (Standard: 0.05)\n"
            "• Bestraft häufige Wörter/Zeichen immer stärker.\n"
            "• ACHTUNG: Niemals hoch (> 0.25) mit Repeat Penalty kombinieren — löscht Punkte, Kommas & JSON!"
            if de
            else "Frequency Penalty (Scales penalty by token frequency)\n"
            "• Recommended: 0.00 – 0.15 (Default: 0.05)\n"
            "• Penalizes repeated tokens progressively harder.\n"
            "• WARNING: Never stack high (> 0.25) with Repeat Penalty — kills commas, periods & JSON!"
        )

        self.temp_spin = _make_dspin(0.00, 1.50, 0.05, float(lcfg.get("temperature", 0.75)), tip_temp)
        self.top_p_spin = _make_dspin(0.10, 1.00, 0.02, float(lcfg.get("top_p", 0.92)), tip_top_p)
        self.rep_pen_spin = _make_dspin(1.00, 1.40, 0.02, float(lcfg.get("repeat_penalty", 1.08)), tip_rep_pen)

        self.rep_last_n_spin = QSpinBox()
        self.rep_last_n_spin.setRange(0, 1024)
        self.rep_last_n_spin.setSingleStep(32)
        self.rep_last_n_spin.setSuffix(" tok")
        self.rep_last_n_spin.setValue(int(lcfg.get("repeat_last_n", 256)))
        self.rep_last_n_spin.setToolTip(tip_rep_n)

        self.pres_pen_spin = _make_dspin(0.00, 1.50, 0.05, float(lcfg.get("presence_penalty", 0.15)), tip_pres)
        self.freq_pen_spin = _make_dspin(0.00, 1.50, 0.05, float(lcfg.get("frequency_penalty", 0.05)), tip_freq)

        def _s_lbl(txt: str, tip: str) -> QLabel:
            lbl = QLabel(txt)
            lbl.setToolTip(tip)
            lbl.setStyleSheet("color: #9FB6CC; font-size: 11px;")
            return lbl

        samp_grid.addWidget(_s_lbl("TEMPERATURE:", tip_temp), 0, 0)
        samp_grid.addWidget(self.temp_spin, 0, 1)
        samp_grid.addWidget(_s_lbl("TOP-P:", tip_top_p), 0, 2)
        samp_grid.addWidget(self.top_p_spin, 0, 3)

        samp_grid.addWidget(_s_lbl("REPEAT PENALTY:", tip_rep_pen), 1, 0)
        samp_grid.addWidget(self.rep_pen_spin, 1, 1)
        samp_grid.addWidget(_s_lbl("REPEAT LAST N:", tip_rep_n), 1, 2)
        samp_grid.addWidget(self.rep_last_n_spin, 1, 3)

        samp_grid.addWidget(_s_lbl("PRESENCE PEN.:", tip_pres), 2, 0)
        samp_grid.addWidget(self.pres_pen_spin, 2, 1)
        samp_grid.addWidget(_s_lbl("FREQUENCY PEN.:", tip_freq), 2, 2)
        samp_grid.addWidget(self.freq_pen_spin, 2, 3)

        llm_form.addRow(samp_grid)
        tabs.addTab(llm_tab, "🧠 AI ENGINE")

        root.addWidget(tabs, 1)

        btn_row = QHBoxLayout()
        test_sfx_btn = QPushButton("TEST SFX")
        test_sfx_btn.clicked.connect(lambda: self.sound_engine.play_sfx("confirm_beep", 0.65))
        reset_btn = QPushButton("STANDARD" if de else ("DOMYŚLNE" if pl else "RESET DEFAULTS"))
        reset_btn.clicked.connect(self._on_reset_defaults)
        save_btn = QPushButton("SPEICHERN" if de else ("ZAPISZ" if pl else "SAVE & CLOSE"))
        save_btn.setObjectName("PrimaryActionBtn")
        save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(test_sfx_btn)
        btn_row.addWidget(reset_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(save_btn)
        root.addLayout(btn_row)

    def _on_sfx(self, val: float) -> None:
        self.sound_engine.set_sfx_volume(val)
        self.settings_changed.emit()

    def _on_music(self, val: float) -> None:
        self.sound_engine.set_music_volume(val)
        self.settings_changed.emit()

    def _on_reactor(self, val: float) -> None:
        self.sound_engine.set_reactor_volume(val)
        self.settings_changed.emit()

    def _on_voice(self, val: float) -> None:
        self.sound_engine.set_voice_volume(val)
        self.settings_changed.emit()

    def _on_style(self) -> None:
        style = str(self.style_combo.currentData() or "AUTO")
        self.sound_engine.regenerate_music(style=style)
        self.settings_changed.emit()

    def _on_reset_defaults(self) -> None:
        self.sfx_slider.setValue(50)
        self.music_slider.setValue(45)
        self.reactor_slider.setValue(33)
        self.voice_slider.setValue(95)
        self.auto_story_chk.setChecked(True)
        self.auto_delay_spin.setValue(6)
        self.mature_mode_chk.setChecked(True)
        self.server_url_edit.setText("http://127.0.0.1:8080")
        t_idx = self.thinking_combo.findData("HYBRID")
        if t_idx >= 0:
            self.thinking_combo.setCurrentIndex(t_idx)
        b_idx = self.thinking_budget_combo.findData(512)
        if b_idx >= 0:
            self.thinking_budget_combo.setCurrentIndex(b_idx)
        c_idx = self.ctx_combo.findData(16384)
        if c_idx >= 0:
            self.ctx_combo.setCurrentIndex(c_idx)
        self.history_spin.setValue(7)
        self.temp_spin.setValue(0.75)
        self.top_p_spin.setValue(0.92)
        self.rep_pen_spin.setValue(1.08)
        self.rep_last_n_spin.setValue(256)
        self.pres_pen_spin.setValue(0.15)
        self.freq_pen_spin.setValue(0.05)

    def _on_save(self) -> None:
        self.sound_engine.save_settings()
        if self.config is not None:
            acfg = self.config.section("audio")
            acfg["reactor_volume"] = round(self.sound_engine._reactor_volume, 3)
            acfg["music_volume"] = round(self.sound_engine._music_volume, 3)
            acfg["sfx_volume"] = round(self.sound_engine._sfx_volume, 3)
            acfg["voice_volume"] = round(self.sound_engine._voice_volume, 3)
            acfg["music_style"] = self.sound_engine._music_style
            gcfg = self.config.section("gameplay")
            gcfg["last_language"] = str(self.lang_combo.currentData() or "DE")
            gcfg["auto_story"] = self.auto_story_chk.isChecked()
            gcfg["auto_story_seconds"] = int(self.auto_delay_spin.value())
            gcfg["mature_mode"] = self.mature_mode_chk.isChecked()
            scfg = self.config.section("stt")
            scfg["barge_in"] = self.barge_in_chk.isChecked()
            lcfg = self.config.section("llm")
            url_txt = self.server_url_edit.text().strip()
            if url_txt:
                lcfg["server_url"] = url_txt
            lcfg["thinking_mode"] = str(self.thinking_combo.currentData() or "HYBRID")
            raw_budget = self.thinking_budget_combo.currentData()
            lcfg["thinking_budget"] = 512 if raw_budget is None else int(raw_budget)
            lcfg["context_size"] = int(self.ctx_combo.currentData() or 16384)
            lcfg["history_turns"] = int(self.history_spin.value())
            lcfg["temperature"] = round(float(self.temp_spin.value()), 2)
            lcfg["top_p"] = round(float(self.top_p_spin.value()), 2)
            lcfg["repeat_penalty"] = round(float(self.rep_pen_spin.value()), 2)
            lcfg["repeat_last_n"] = int(self.rep_last_n_spin.value())
            lcfg["presence_penalty"] = round(float(self.pres_pen_spin.value()), 2)
            lcfg["frequency_penalty"] = round(float(self.freq_pen_spin.value()), 2)
            self.config.save()
        self.settings_changed.emit()
        self.accept()


