"""SUBSPACE — Voice Configuration & Pre-Flight Mission Briefing Dialogs."""

from __future__ import annotations

import html
import json
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.config import ConfigManager
from core.llm_client import LLMClient
from core.ship_state import (
    MISSION_SECTORS,
    SHIP_CLASSES,
    LanguageCode,
    ShipState,
    generate_random_crew_profiles,
    mood_display_label,
    sector_display_brief,
    sector_display_name,
)
from core.stt_whisper import WhisperSTT
from core.tts_pipeline import CREW_ROLES, TTSPipeline
from ui.downloader_dialog import HFDownloaderDialog


class VoiceConfigDialog(QDialog):
    """Dialog to assign and preview German/English voices for AI, ENGINEERING, and NAV."""

    def __init__(
        self,
        tts_pipeline: TTSPipeline,
        language: str = "DE",
        config: ConfigManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.tts_pipeline = tts_pipeline
        self.language = language
        self.config = config
        lang_u = str(self.language or "DE").upper()
        de = lang_u == "DE"
        pl = lang_u == "PL"
        self.setWindowTitle(
            "SUBSPACE // STIMMEN-AUSWAHL (TTS)"
            if de
            else ("SUBSPACE // WYBÓR GŁOSÓW ZAŁOGI (TTS)" if pl else "SUBSPACE // CREW VOICE SELECTION (TTS)")
        )
        self.setMinimumWidth(540)
        self.setModal(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        title = QLabel(
            "CREW-STIMMEN & DSP-PROFILE (DE/EN/PL AUTO-SWITCH AKTIV)"
            if de
            else (
                "GŁOSY ZAŁOGI I PROFILE DSP (AUTO-PRZEŁĄCZANIE DE/EN/PL)"
                if pl
                else "CREW VOICE ASSIGNMENT & DSP PROFILES (AUTO DE/EN/PL SWITCH)"
            )
        )
        title.setObjectName("SectionHeader")
        root.addWidget(title)

        card = QFrame()
        card.setObjectName("PanelCard")
        form = QFormLayout(card)
        form.setContentsMargins(12, 12, 12, 12)
        form.setSpacing(10)

        options = self.tts_pipeline.list_available_voices()
        current = self.tts_pipeline.get_role_voices()
        dsp_profiles = self.tts_pipeline.list_dsp_profiles()
        current_dsp = self.tts_pipeline.get_role_dsp_profiles()
        self._combos: dict[str, QComboBox] = {}
        self._dsp_combos: dict[str, QComboBox] = {}

        role_labels = (
            {
                "AI": "AI (Schiffs-KI):",
                "ENGINEERING": "ENGINEERING (Technik):",
                "NAV": "NAV (Navigation):",
                "COMMS": "COMMS (Fremdfunk / Hails):",
            }
            if de
            else (
                {
                    "AI": "AI (Komputer pokładowy):",
                    "ENGINEERING": "ENGINEERING (Maszynownia):",
                    "NAV": "NAV (Nawigacja):",
                    "COMMS": "COMMS (Łączność zewnętrzna):",
                }
                if pl
                else {
                    "AI": "AI (Ship Computer):",
                    "ENGINEERING": "ENGINEERING (Chief):",
                    "NAV": "NAV (Navigation):",
                    "COMMS": "COMMS (External Hails):",
                }
            )
        )

        for role in CREW_ROLES:
            row = QHBoxLayout()
            combo = QComboBox()
            for opt in options:
                combo.addItem(opt.label, opt.voice_id)
            cur_id = current.get(role, "")
            idx = combo.findData(cur_id)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            combo.currentIndexChanged.connect(
                lambda _=0, r=role, c=combo: self.tts_pipeline.set_role_voice(
                    r, str(c.currentData() or "")
                )
            )

            dsp_combo = QComboBox()
            for pid, plabel in dsp_profiles.items():
                dsp_combo.addItem(f"[{pid}] {plabel}", pid)
            cur_pid = current_dsp.get(role, "AUTO")
            p_idx = dsp_combo.findData(cur_pid)
            if p_idx >= 0:
                dsp_combo.setCurrentIndex(p_idx)
            dsp_combo.currentIndexChanged.connect(
                lambda _=0, r=role, dc=dsp_combo: self.tts_pipeline.set_role_dsp_profile(
                    r, str(dc.currentData() or "AUTO")
                )
            )

            test_btn = QPushButton("TEST")
            test_btn.clicked.connect(
                lambda _=False, r=role, c=combo, dc=dsp_combo: self._on_test(
                    r, str(c.currentData() or ""), str(dc.currentData() or "AUTO")
                )
            )
            row.addWidget(combo, 2)
            row.addWidget(dsp_combo, 2)
            row.addWidget(test_btn)
            self._combos[role] = combo
            self._dsp_combos[role] = dsp_combo
            form.addRow(role_labels[role], row)

        root.addWidget(card)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton("OK // SAVE VOICES")
        close_btn.setObjectName("PrimaryActionBtn")
        close_btn.clicked.connect(self._on_save_voices)
        btn_row.addWidget(close_btn)
        root.addLayout(btn_row)

    def _on_save_voices(self) -> None:
        if self.config is not None:
            vcfg = self.config.section("voices")
            vcfg["assignments"] = self.tts_pipeline.get_role_voices()
            vcfg["dsp_profiles"] = self.tts_pipeline.get_role_dsp_profiles()
            self.config.save()
        self.accept()

    def _on_test(self, role: str, voice_id: str, dsp_profile: str) -> None:
        if voice_id:
            self.tts_pipeline.set_role_voice(role, voice_id)
        if dsp_profile:
            self.tts_pipeline.set_role_dsp_profile(role, dsp_profile)
        self.tts_pipeline.preview_role_voice(role, self.language)


class _CrewGenWorker(QThread):
    """Background worker to generate a unique AI bridge crew roster for PreFlightDialog."""

    crew_ready = Signal(dict)

    def __init__(
        self,
        llm_client: LLMClient,
        language: str,
        ship_class_label: str,
        custom_story: str,
    ) -> None:
        super().__init__()
        self.llm_client = llm_client
        self.language = language
        self.ship_class_label = ship_class_label
        self.custom_story = custom_story

    def run(self) -> None:
        profiles = self.llm_client.generate_ai_crew_profiles(
            language=self.language,
            ship_class_label=self.ship_class_label,
            custom_story=self.custom_story,
        )
        self.crew_ready.emit(profiles)


class PreFlightDialog(QDialog):
    """Pre-Flight mission configuration screen (ship class, sector, language)."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        tts_pipeline: TTSPipeline | None = None,
        stt_engine: WhisperSTT | None = None,
        config: ConfigManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.llm_client = llm_client
        self.tts_pipeline = tts_pipeline
        self.stt_engine = stt_engine
        self.config = config
        self.setWindowTitle("SUBSPACE // PRE-FLIGHT BRIEFING")
        self.setMinimumWidth(560)
        self.setModal(True)

        root = QVBoxLayout(self)
        root.setSpacing(12)
        root.setContentsMargins(18, 18, 18, 18)

        title = QLabel("SUBSPACE // PRE-FLIGHT CONFIGURATION")
        title.setObjectName("BrandTitle")
        root.addWidget(title)

        subtitle = QLabel(
            "Configure starship hull, mission sector, and crew communications language."
        )
        subtitle.setObjectName("MetaMuted")
        root.addWidget(subtitle)

        form_card = QFrame()
        form_card.setObjectName("PanelCard")
        form_layout = QFormLayout(form_card)
        form_layout.setContentsMargins(14, 14, 14, 14)
        form_layout.setSpacing(10)

        self.lang_combo = QComboBox()
        self.lang_combo.addItem("Deutsch (DE)", "DE")
        self.lang_combo.addItem("English (EN)", "EN")
        self.lang_combo.addItem("Polski (PL)", "PL")

        self.ship_combo = QComboBox()
        for cid in ("horizon", "ishimura", "valkyrie"):
            self.ship_combo.addItem(SHIP_CLASSES[cid].name_de, cid)

        self.ship_name_edit = QLineEdit()
        self.ship_name_edit.setPlaceholderText("ISS HORIZON")

        self.sector_combo = QComboBox()
        for sec in MISSION_SECTORS:
            self.sector_combo.addItem(sec["de"], sec["id"])

        self.llm_url_edit = QLineEdit(
            self.llm_client.base_url if self.llm_client else "http://127.0.0.1:8080"
        )
        self.llm_url_edit.setPlaceholderText("http://127.0.0.1:8080")

        self.free_play_chk = QCheckBox("Freies Spiel / Eigene Story (ohne Akt-5-Ende)")
        self.custom_story_edit = QLineEdit()
        self.custom_story_edit.setPlaceholderText(
            "z. B.: Wir eskortieren ein mysteriöses Artefakt durch ein Trümmerfeld..."
        )
        self.custom_story_edit.setEnabled(False)
        self.free_play_chk.toggled.connect(self.custom_story_edit.setEnabled)

        self.mature_chk = QCheckBox(
            "Grimdark / FSK-18 — Standard: AN (Ungehemmte KI, Rauer Ton, Horror, Meuterei && Schwarzmarkt)"
        )
        self.mature_chk.setStyleSheet("color: #FF8FA3; font-weight: bold;")
        self.mature_chk.setChecked(
            bool(self.config.section("gameplay").get("mature_mode", True))
            if self.config is not None
            else True
        )

        self._lbl_mode = QLabel("SPIELMODUS:")
        self._lbl_story = QLabel("EIGENE STORY:")
        self._lbl_rating = QLabel("ALTERSFREIGABE:")
        form_layout.addRow("CREW LANGUAGE:", self.lang_combo)
        form_layout.addRow("SHIP CLASS:", self.ship_combo)
        form_layout.addRow("SHIP CALLSIGN:", self.ship_name_edit)
        form_layout.addRow("MISSION SECTOR:", self.sector_combo)
        form_layout.addRow(self._lbl_mode, self.free_play_chk)
        form_layout.addRow(self._lbl_story, self.custom_story_edit)
        form_layout.addRow(self._lbl_rating, self.mature_chk)
        form_layout.addRow("LLAMA.CPP URL:", self.llm_url_edit)
        root.addWidget(form_card)

        self.spec_card = QFrame()
        self.spec_card.setObjectName("PanelCard")
        spec_layout = QVBoxLayout(self.spec_card)
        spec_layout.setContentsMargins(14, 12, 14, 12)
        spec_hdr = QLabel("SHIP TELEMETRY & TACTICAL PROFILE")
        spec_hdr.setObjectName("SectionHeader")
        self.spec_label = QLabel()
        self.spec_label.setWordWrap(True)
        self.sector_brief_label = QLabel()
        self.sector_brief_label.setObjectName("MetaMuted")
        self.sector_brief_label.setWordWrap(True)
        spec_layout.addWidget(spec_hdr)
        spec_layout.addWidget(self.spec_label)
        spec_layout.addWidget(self.sector_brief_label)
        root.addWidget(self.spec_card)

        # --- BRIDGE CREW ROSTER CARD (Random / AI-Generated Gender, Droid, Character & Mood) ---
        self._crew_gen_worker: _CrewGenWorker | None = None
        self._crew_profiles: dict[str, dict] = generate_random_crew_profiles("DE")

        crew_card = QFrame()
        crew_card.setObjectName("PanelCard")
        crew_lay = QVBoxLayout(crew_card)
        crew_lay.setContentsMargins(14, 10, 14, 10)
        crew_lay.setSpacing(6)

        crew_hdr_row = QHBoxLayout()
        self.crew_hdr_lbl = QLabel("BRIDGE CREW ROSTER (CHARAKTER & STIMMUNG)")
        self.crew_hdr_lbl.setObjectName("SectionHeader")
        self.reroll_crew_btn = QPushButton("🎲 ZUFÄLLIGE CREW")
        self.reroll_crew_btn.setStyleSheet("padding: 3px 8px; font-size: 11px;")
        self.reroll_crew_btn.clicked.connect(self._on_reroll_crew)
        self.ai_crew_btn = QPushButton("✨ KI-CREW")
        self.ai_crew_btn.setStyleSheet(
            "padding: 3px 8px; font-size: 11px; border-color: #00E5FF; color: #00E5FF;"
        )
        self.ai_crew_btn.setToolTip("Erzeugt eine einzigartige Crew (inkl. düsterer/skrupelloser & Droiden-Charaktere) per lokaler KI")
        self.ai_crew_btn.clicked.connect(self._on_ai_generate_crew)
        self.ai_crew_btn.setEnabled(self.llm_client is not None)
        crew_hdr_row.addWidget(self.crew_hdr_lbl, 1)
        crew_hdr_row.addWidget(self.reroll_crew_btn)
        crew_hdr_row.addWidget(self.ai_crew_btn)
        crew_lay.addLayout(crew_hdr_row)

        self.crew_roster_lbl = QLabel()
        self.crew_roster_lbl.setWordWrap(True)
        self.crew_roster_lbl.setStyleSheet("font-size: 11px; line-height: 1.35;")
        crew_lay.addWidget(self.crew_roster_lbl)

        self.auto_voice_chk = QCheckBox(
            "Stimmen && DSP automatisch an Crew anpassen (Weiblich / Männlich / Droide -> ROBOT-DSP)"
        )
        auto_v_default = (
            bool(self.config.section("gameplay").get("auto_crew_voices", True))
            if self.config is not None
            else True
        )
        self.auto_voice_chk.setChecked(auto_v_default)
        crew_lay.addWidget(self.auto_voice_chk)
        root.addWidget(crew_card)

        self.loaded_autosave: dict | None = None
        autosave_data = self._probe_autosave()
        if autosave_data is not None:
            st_d = autosave_data.get("ship_state") or {}
            a_ship = str(st_d.get("ship_name", "VESSEL"))
            a_ep = int(st_d.get("episode", 1))
            a_sec = str(st_d.get("sector", "")).split("(")[0].strip()
            a_hull = int(st_d.get("hull", 100))
            a_max = int(st_d.get("max_hull", 100))
            self.continue_btn = QPushButton(
                f"▶ CONTINUE LAST MISSION: {a_ship} (EP{a_ep:02d} · {a_sec} · HULL {a_hull}/{a_max})"
            )
            self.continue_btn.setStyleSheet(
                "background-color: #0D2E22; border: 1px solid #39FF88; color: #39FF88; "
                "font-weight: bold; padding: 8px 12px;"
            )
            self.continue_btn.clicked.connect(lambda: self._on_continue_autosave(autosave_data))
            root.addWidget(self.continue_btn)

        btn_row = QHBoxLayout()
        if self.tts_pipeline is not None:
            self.voices_btn = QPushButton("STIMMEN / VOICES...")
            self.voices_btn.clicked.connect(self._open_voices)
            btn_row.addWidget(self.voices_btn)
        if self.llm_client is not None:
            self.hf_btn = QPushButton("MODELS & WHISPER...")
            self.hf_btn.clicked.connect(self._open_hf_downloader)
            btn_row.addWidget(self.hf_btn)
        btn_row.addStretch(1)
        self.launch_btn = QPushButton("LAUNCH MISSION // INITIALIZE BRIDGE")
        self.launch_btn.setObjectName("PrimaryActionBtn")
        self.launch_btn.clicked.connect(self.accept)
        btn_row.addWidget(self.launch_btn)
        root.addLayout(btn_row)

        self.lang_combo.currentIndexChanged.connect(self._on_lang_changed)
        self.ship_combo.currentIndexChanged.connect(self._on_ship_changed)
        self.sector_combo.currentIndexChanged.connect(self._refresh_labels)

        self._on_ship_changed()

        if self.config is not None:
            gcfg = self.config.section("gameplay")
            l_idx = self.lang_combo.findData(gcfg.get("last_language", "DE"))
            if l_idx >= 0:
                self.lang_combo.setCurrentIndex(l_idx)
            s_idx = self.ship_combo.findData(gcfg.get("last_ship_class", "horizon"))
            if s_idx >= 0:
                self.ship_combo.setCurrentIndex(s_idx)
            sec_idx = self.sector_combo.findData(gcfg.get("last_sector", "kepler_nebula"))
            if sec_idx >= 0:
                self.sector_combo.setCurrentIndex(sec_idx)
            saved_name = str(gcfg.get("last_ship_name", "")).strip()
            if saved_name:
                self.ship_name_edit.setText(saved_name)

        self._crew_profiles = generate_random_crew_profiles(
            str(self.lang_combo.currentData() or "DE")  # type: ignore[arg-type]
        )
        self._refresh_crew_preview()

    def _refresh_crew_preview(self) -> None:
        from core.ship_state import MOOD_LABELS_DE

        lang_u = str(self.lang_combo.currentData() or "DE").upper()
        de = lang_u == "DE"
        pl = lang_u == "PL"
        role_cols = {"AI": "#00E5FF", "ENGINEERING": "#FF9F1C", "NAV": "#39FF88"}
        lines = []
        for role in ("AI", "ENGINEERING", "NAV"):
            p = self._crew_profiles.get(role) or {}
            nm = html.escape(str(p.get("name", role)))
            g = str(p.get("gender", "FEMALE")).upper()
            g_icon = "♀" if g == "FEMALE" else ("♂" if g == "MALE" else "🤖")
            if g == "FEMALE":
                g_txt = "Frau" if de else ("Kobieta" if pl else "Female")
            elif g == "MALE":
                g_txt = "Mann" if de else ("Mężczyzna" if pl else "Male")
            else:
                g_txt = "Droide" if de else "Droid"
            char_lbl = html.escape(str(p.get("character", "")))
            trait_lbl = html.escape(str(p.get("trait", "")))
            al = str(p.get("alignment", "PRAGMATIC")).upper()
            al_badge = (
                "<span style='color:#FF3B5C; font-weight:bold;'>[DARK]</span> "
                if al == "DARK"
                else ("<span style='color:#39FF88;'>[HEROIC]</span> " if al == "HEROIC" else "")
            )
            mood_raw = str(p.get("mood", "FOCUSED")).upper()
            mood_disp = html.escape(mood_display_label(mood_raw, lang_u))
            rcol = role_cols[role]
            lines.append(
                f"<div><b style='color:{rcol};'>[{role[:3]}]</b> <b>{g_icon} {nm}</b> "
                f"<span style='color:#8FAAC4;'>({g_txt})</span> — {al_badge}"
                f"<span style='color:#DCE7F2;'>{char_lbl}</span> "
                f"<span style='color:#00E5FF;'>[{mood_disp}]</span><br>"
                f"<span style='color:#7FA0BD; font-size:10px;'>&nbsp;&nbsp;&nbsp;&nbsp;{trait_lbl}</span></div>"
            )
        self.crew_roster_lbl.setText("".join(lines))

    def _on_reroll_crew(self) -> None:
        lang = str(self.lang_combo.currentData() or "DE")
        self._crew_profiles = generate_random_crew_profiles(lang)  # type: ignore[arg-type]
        self._refresh_crew_preview()

    def _on_ai_generate_crew(self) -> None:
        if self.llm_client is None:
            self._on_reroll_crew()
            return
        if self._crew_gen_worker is not None and self._crew_gen_worker.isRunning():
            return
        lang = str(self.lang_combo.currentData() or "DE")
        cid = str(self.ship_combo.currentData() or "horizon")
        ship_lbl = SHIP_CLASSES.get(cid, SHIP_CLASSES["horizon"]).display_name(lang)  # type: ignore[arg-type]
        self.ai_crew_btn.setEnabled(False)
        self.ai_crew_btn.setText("✨ GENERIERE...")
        self._crew_gen_worker = _CrewGenWorker(
            self.llm_client, lang, ship_lbl, self.custom_story_edit.text()
        )
        self._crew_gen_worker.crew_ready.connect(self._on_ai_crew_ready)
        self._crew_gen_worker.start()

    def _on_ai_crew_ready(self, profiles: dict) -> None:
        self.ai_crew_btn.setEnabled(True)
        self.ai_crew_btn.setText("✨ KI-CREW")
        if isinstance(profiles, dict) and profiles:
            self._crew_profiles = profiles
            self._refresh_crew_preview()

    def done(self, result: int) -> None:
        if self._crew_gen_worker is not None and self._crew_gen_worker.isRunning():
            self._crew_gen_worker.blockSignals(True)
            self._crew_gen_worker.wait(1500)
        super().done(result)

    def _on_lang_changed(self) -> None:
        lang = str(self.lang_combo.currentData() or "DE")
        # Translate crew archetype character/trait descriptions when switching DE <-> EN
        from core.ship_state import CREW_ARCHETYPES
        de = lang == "DE"
        arch_by_id = {str(a["id"]): a for a in CREW_ARCHETYPES}
        for prof in self._crew_profiles.values():
            arch = arch_by_id.get(str(prof.get("archetype_id", "")))
            if arch:
                prof["character"] = str(arch["label_de"] if de else arch["label_en"])
                prof["trait"] = str(arch["trait_de"] if de else arch["trait_en"])
        self._refresh_labels()

    def _on_ship_changed(self) -> None:
        cid = self.ship_combo.currentData()
        spec = SHIP_CLASSES.get(cid, SHIP_CLASSES["horizon"])
        self.ship_name_edit.setText(spec.default_ship_name)
        self._refresh_labels()

    def _refresh_labels(self) -> None:
        lang: LanguageCode = self.lang_combo.currentData()
        de = lang == "DE"
        pl = lang == "PL"
        cid = self.ship_combo.currentData()
        sec_id = self.sector_combo.currentData()

        # Localize Pre-Flight UI controls dynamically (DE / EN / PL)
        self._lbl_mode.setText("SPIELMODUS:" if de else ("TRYB GRY:" if pl else "GAME MODE:"))
        self._lbl_story.setText("EIGENE STORY:" if de else ("WŁASNA HISTORIA:" if pl else "CUSTOM STORY:"))
        self._lbl_rating.setText("ALTERSFREIGABE:" if de else ("KATEGORIA WIEKOWA:" if pl else "CONTENT RATING:"))
        self.free_play_chk.setText(
            "Freies Spiel / Eigene Story (ohne Akt-5-Ende)"
            if de
            else (
                "Gra swobodna / Własna historia (bez limitu 5 aktów)"
                if pl
                else "Free Play / Custom Story (open sandbox, no Act-5 end)"
            )
        )
        self.custom_story_edit.setPlaceholderText(
            "z. B.: Wir eskortieren ein mysteriöses Artefakt durch ein Trümmerfeld..."
            if de
            else (
                "np.: Eskortujemy tajemniczy artefakt przez wrogie pole szczątków..."
                if pl
                else "e.g.: We are escorting a mysterious relic through a hostile debris field..."
            )
        )
        self.mature_chk.setText(
            "Grimdark / FSK-18 — Standard: AN (Ungehemmte KI, Rauer Ton, Horror, Meuterei && Schwarzmarkt)"
            if de
            else (
                "Grimdark / 18+ — Domyślnie: WŁ. (Bez filtra AI, Brutalny ton, Horror, Bunt && Czarny Rynek)"
                if pl
                else "Grimdark / 18+ — Default: ON (Unfiltered AI, Raw Tone, Horror, Mutiny && Black Market)"
            )
        )
        self.crew_hdr_lbl.setText(
            "BRIDGE CREW ROSTER (CHARAKTER & STIMMUNG)"
            if de
            else (
                "ZAŁOGA MOSTKA (CHARAKTER I NASTRÓJ)"
                if pl
                else "BRIDGE CREW ROSTER (CHARACTER & MOOD)"
            )
        )
        self.reroll_crew_btn.setText("🎲 ZUFÄLLIGE CREW" if de else ("🎲 LOSOWA ZAŁOGA" if pl else "🎲 RANDOM CREW"))
        self.ai_crew_btn.setText("✨ KI-CREW" if de else ("✨ ZAŁOGA AI" if pl else "✨ AI CREW"))
        self.ai_crew_btn.setToolTip(
            "Erzeugt eine einzigartige Crew (inkl. düsterer/skrupelloser & Droiden-Charaktere) per lokaler KI"
            if de
            else (
                "Generuje unikalną załogę (w tym mroczne, bezwzględne i androidalne charaktery) lokalnym AI"
                if pl
                else "Generate a unique crew roster (including dark/ruthless & droid personalities) via local AI"
            )
        )
        self.auto_voice_chk.setText(
            "Stimmen && DSP automatisch an Crew & Sprache anpassen (Kokoro DE/EN · Piper PL + ROBOT-DSP)"
            if de
            else (
                "Automatycznie dopasuj głosy && DSP do załogi i języka (Kokoro DE/EN · Piper PL + ROBOT)"
                if pl
                else "Auto-match voices && DSP to crew & language (Kokoro DE/EN · Piper PL + ROBOT DSP)"
            )
        )
        if hasattr(self, "voices_btn"):
            self.voices_btn.setText("STIMMEN / VOICES..." if de else ("GŁOSY / VOICES..." if pl else "VOICES & DSP..."))

        # Update ship & sector dropdown labels in chosen language
        for idx in range(self.ship_combo.count()):
            item_cid = self.ship_combo.itemData(idx)
            self.ship_combo.setItemText(idx, SHIP_CLASSES[item_cid].display_name(lang))

        for idx in range(self.sector_combo.count()):
            item_sid = self.sector_combo.itemData(idx)
            sec = next(s for s in MISSION_SECTORS if s["id"] == item_sid)
            self.sector_combo.setItemText(idx, sector_display_name(sec, lang))

        spec = SHIP_CLASSES[cid]
        sec_obj = next(s for s in MISSION_SECTORS if s["id"] == sec_id)
        brief = sector_display_brief(sec_obj, lang)

        self.spec_label.setText(
            f"{spec.description(lang)}\n"
            f"HULL: {spec.max_hull}  |  SENSOR: x{spec.sensor_range:.2f}  |  "
            f"PWR DRAW: x{spec.energy_cost_mult:.2f}  |  ANOMALY: x{spec.anomaly_bonus:.2f}"
        )
        self.sector_brief_label.setText(f"SECTOR BRIEF: {brief}")
        if hasattr(self, "crew_roster_lbl"):
            self._refresh_crew_preview()

    def _open_voices(self) -> None:
        if self.tts_pipeline is not None:
            lang = str(self.lang_combo.currentData() or "DE")
            dlg = VoiceConfigDialog(
                self.tts_pipeline, language=lang, config=self.config, parent=self
            )
            dlg.exec()

    def _open_hf_downloader(self) -> None:
        if self.llm_client is not None:
            dlg = HFDownloaderDialog(
                self.llm_client,
                stt_engine=self.stt_engine,
                tts_pipeline=self.tts_pipeline,
                parent=self,
            )
            dlg.exec()
            if self.config is not None and self.stt_engine is not None:
                self.config.section("stt")["whisper_model"] = self.stt_engine.selected_model
                self.config.save()

    def _probe_autosave(self) -> dict | None:
        if self.llm_client is None:
            return None
        path = self.llm_client.base_dir / "saves" / "autosave.subspace.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("ship_state"), dict):
                return data
        except Exception:
            pass
        return None

    def _on_continue_autosave(self, data: dict) -> None:
        self.loaded_autosave = data
        self.accept()

    def build_ship_state(self) -> ShipState:
        if self.loaded_autosave is not None:
            return ShipState.from_dict(self.loaded_autosave["ship_state"])
        if self.llm_client is not None:
            url = self.llm_url_edit.text().strip()
            if url and url != self.llm_client.base_url:
                self.llm_client.set_base_url(url)
        lang_code = str(self.lang_combo.currentData() or "DE")
        if self.tts_pipeline is not None and self.auto_voice_chk.isChecked():
            self.tts_pipeline.auto_assign_voices_for_crew(self._crew_profiles, language=lang_code)
            if self.config is not None:
                vcfg = self.config.section("voices")
                vcfg["assignments"] = self.tts_pipeline.get_role_voices()
                vcfg["dsp_profiles"] = self.tts_pipeline.get_role_dsp_profiles()
        if self.config is not None:
            gcfg = self.config.section("gameplay")
            gcfg["last_language"] = lang_code
            gcfg["last_ship_class"] = str(self.ship_combo.currentData() or "horizon")
            gcfg["last_sector"] = str(self.sector_combo.currentData() or "kepler_nebula")
            gcfg["last_ship_name"] = self.ship_name_edit.text().strip()
            gcfg["auto_crew_voices"] = self.auto_voice_chk.isChecked()
            gcfg["mature_mode"] = self.mature_chk.isChecked()
            if self.llm_client is not None:
                self.config.section("llm")["server_url"] = self.llm_client.base_url
            self.config.save()
        return ShipState.from_preflight(
            ship_class_id=self.ship_combo.currentData(),
            sector_id=self.sector_combo.currentData(),
            language=self.lang_combo.currentData(),
            ship_name=self.ship_name_edit.text(),
            free_play=self.free_play_chk.isChecked(),
            custom_story=self.custom_story_edit.text(),
            crew_profiles=self._crew_profiles,
            mature_mode=self.mature_chk.isChecked(),
        )


