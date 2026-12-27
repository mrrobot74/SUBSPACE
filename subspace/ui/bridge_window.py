"""
SUBSPACE — Main Tactical Bridge Terminal & Pre-Flight Configuration UI.

Author: mr.robot (mr.robotic@googlemail.com)
"""

from __future__ import annotations

import html
import json
import logging
from pathlib import Path

from PySide6.QtCore import QEvent, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from audio.sound_engine import MUSIC_STYLES, SoundEngine
from core.config import ConfigManager
from core.hf_downloader import (
    RECOMMENDED_GGUF_MODELS,
    HFDownloadWorker,
    HFRepoListWorker,
    KokoroVoiceDownloadWorker,
)
from core.llm_client import LLMClient
from core.ship_state import (
    ARTIFACT_SPECS,
    MISSION_SECTORS,
    SHIP_CLASSES,
    SUBSYSTEM_KEYS,
    LanguageCode,
    ShipState,
    generate_random_crew_profiles,
    mood_display_label,
    sector_display_brief,
    sector_display_name,
)
from core.stt_whisper import WHISPER_MODELS, WhisperDownloadWorker, WhisperSTT
from core.tts_pipeline import CREW_ROLES, TTSPipeline
from ui.hud_widgets import CrewAvatarWidget, MissionTrackerBar
from ui.radar_widget import RadarOscilloscopeWidget
from ui.schematic_widget import ShipSchematicWidget
from ui.tactical_dialogs import (
    BlackboxReportDialog,
    EpisodeDebriefDialog,
    HackTargetDialog,
    SignalTuningDialog,
    StarMapDialog,
)
from ui.viewscreen_widget import MainViewscreenWidget

logger = logging.getLogger("subspace.ui")


class _WrappedChoiceButton(QPushButton):
    """Multi-line word-wrapping tactical choice button with highlighted hotkey keycap badge."""

    def __init__(self, text: str = "", hotkey: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TacticalChoiceBtn")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 6, 9, 6)
        layout.setSpacing(8)

        self._hotkey = hotkey
        self._badge = QLabel(hotkey, self)
        self._badge.setFixedSize(22, 22)
        self._badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._badge.setStyleSheet(
            "background-color: #0D2436; border: 1px solid #1E5470; border-radius: 3px; "
            "color: #00E5FF; font-family: Consolas, monospace; font-size: 11px; font-weight: bold;"
        )
        layout.addWidget(self._badge, 0, Qt.AlignmentFlag.AlignTop)

        self._label = QLabel("", self)
        self._label.setWordWrap(True)
        self._label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._label.setStyleSheet(
            "background: transparent; border: none; color: #DCE7F2; font-weight: bold;"
        )
        layout.addWidget(self._label, 1)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.setMinimumHeight(38)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802
        s = (text or "").strip()
        if len(s) >= 3 and s[0] == "[" and s[2] == "]" and s[1].isdigit():
            self._hotkey = s[1]
            self._badge.setText(self._hotkey)
            s = s[3:].strip()
        elif self._hotkey:
            self._badge.setText(self._hotkey)
        self._badge.setVisible(bool(self._badge.text()))
        self._label.setText(s)
        self.setToolTip(f"[{self._hotkey}] {s}" if self._hotkey else s)
        self.updateGeometry()

    def text(self) -> str:
        body = self._label.text()
        return f"[{self._hotkey}] {body}" if self._hotkey else body

    def sizeHint(self) -> QSize:
        w = max(240, self.width() or 320)
        h = self._label.heightForWidth(max(170, w - 52)) + 14
        return QSize(w, max(38, h))

    def changeEvent(self, event) -> None:  # noqa: N802
        if event.type() == QEvent.Type.EnabledChange and hasattr(self, "_label"):
            en = self.isEnabled()
            col = "#DCE7F2" if en else "#4D6278"
            self._label.setStyleSheet(
                f"background: transparent; border: none; color: {col}; font-weight: bold;"
            )
            if hasattr(self, "_badge"):
                b_col = "#00E5FF" if en else "#3D556B"
                b_bdr = "#1E5470" if en else "#1A2B3C"
                self._badge.setStyleSheet(
                    f"background-color: #0D2436; border: 1px solid {b_bdr}; border-radius: 3px; "
                    f"color: {b_col}; font-family: Consolas, monospace; font-size: 11px; font-weight: bold;"
                )
        super().changeEvent(event)


class _LLMWorker(QThread):
    """Background worker QThread for non-blocking LLM/Mock turn generation."""

    turn_ready = Signal(dict)
    turn_failed = Signal(str)
    stream_line_ready = Signal(str, str)
    thinking_active = Signal()

    def __init__(self, llm_client: LLMClient, state: ShipState, order: str) -> None:
        super().__init__()
        self.llm_client = llm_client
        self.state = state
        self.order = order

    def run(self) -> None:
        try:
            result = self.llm_client.generate_turn(
                self.state,
                self.order,
                on_dialog_line=lambda spk, txt: self.stream_line_ready.emit(spk, txt),
                on_thinking_status=lambda: self.thinking_active.emit(),
            )
            self.turn_ready.emit(result)
        except Exception as exc:
            self.turn_failed.emit(str(exc))


class _AIComWorker(QThread):
    """Background worker QThread for direct Ship Computer (AI) & private Officer Intercom chats."""

    sentence_ready = Signal(str, str)  # speaker, sentence_text
    answer_ready = Signal(dict)
    answer_failed = Signal(str)

    def __init__(
        self,
        llm_client: LLMClient,
        state: ShipState,
        question: str,
        target_role: str = "AI",
    ) -> None:
        super().__init__()
        self.llm_client = llm_client
        self.state = state
        self.question = question
        self.target_role = str(target_role or "AI").upper().strip()

    def run(self) -> None:
        try:
            res = self.llm_client.talk_to_officer(
                self.state,
                self.target_role,
                self.question,
                on_sentence=lambda spk, txt: self.sentence_ready.emit(spk, txt),
            )
            self.answer_ready.emit(res)
        except Exception as exc:
            self.answer_failed.emit(str(exc))


class _EpisodeWorker(QThread):
    """Background worker QThread to generate a new AI 5-act episode blueprint for the next sector."""

    episode_ready = Signal(str, dict)  # sector_id, blueprint

    def __init__(self, llm_client: LLMClient, state: ShipState) -> None:
        super().__init__()
        self.llm_client = llm_client
        self.state = state

    def run(self) -> None:
        candidates = [
            s for s in MISSION_SECTORS
            if s["id"] != self.state.sector_id
        ] or MISSION_SECTORS
        uncompleted = [
            s for s in candidates
            if s["id"] not in self.state.sectors_completed
        ]
        pool = uncompleted or candidates
        import random
        chosen = random.choice(pool)
        next_name = chosen["de"] if self.state.language == "DE" else chosen["en"]
        blueprint = self.llm_client.generate_episode_blueprint(
            self.state, next_name, next_sector_id=str(chosen["id"])
        )
        self.episode_ready.emit(str(chosen["id"]), blueprint)


from ui.downloader_dialog import HFDownloaderDialog, _ActivateLLMWorker
from ui.preflight_dialog import PreFlightDialog, VoiceConfigDialog
from ui.settings_dialog import AudioSettingsDialog


class BridgeWindow(QMainWindow):
    """Main SUBSPACE Tactical Bridge Terminal window."""

    def __init__(
        self,
        ship_state: ShipState,
        llm_client: LLMClient,
        sound_engine: SoundEngine,
        tts_pipeline: TTSPipeline,
        stt_engine: WhisperSTT | None = None,
        config: ConfigManager | None = None,
        resume_payload: dict | None = None,
    ) -> None:
        super().__init__()
        self.state = ship_state
        self.llm_client = llm_client
        self.sound_engine = sound_engine
        self.tts_pipeline = tts_pipeline
        self.stt_engine = stt_engine or WhisperSTT(base_dir=llm_client.base_dir)
        self.config = config or ConfigManager(base_dir=llm_client.base_dir)

        self._llm_worker: _LLMWorker | None = None
        self._ai_com_worker: _AIComWorker | None = None
        self._episode_worker: _EpisodeWorker | None = None
        self._reconnect_worker: _ActivateLLMWorker | None = None
        self._stt_target = "CREW"
        self._is_decoding = False
        self._is_speaking = False
        self._closing = False
        self._finale_announced = False
        self._blackbox_shown = False
        self._pending_debrief_rewards: dict | None = None
        self._crit_warned: set[str] = set()
        self._intercom_streamed_count = 0
        self._last_intercom_role = "AI"
        self._base_hull_lbl = "HULL INTEGRITY"
        self._base_energy_lbl = "REACTOR ENERGY"
        self._base_fuel_lbl = "DEUTERIUM FUEL"
        self._transcript_entries: list[tuple[str, str]] = []
        self._transcript_filter: str = "ALL"
        self._transcript_font_px = 13
        self._current_choices: list[str] = ["", "", ""]

        self._auto_story_enabled = bool(self.config.section("gameplay").get("auto_story", True))
        self._auto_story_seconds = max(2, int(self.config.section("gameplay").get("auto_story_seconds", 6)))
        self._barge_in_enabled = bool(self.config.section("stt").get("barge_in", False))
        self._auto_countdown = 0
        self._auto_timer = QTimer(self)
        self._auto_timer.setInterval(1000)
        self._auto_timer.timeout.connect(self._on_auto_story_tick)

        self._crisis_seconds = 0
        self._crisis_timer = QTimer(self)
        self._crisis_timer.setInterval(1000)
        self._crisis_timer.timeout.connect(self._on_crisis_tick)

        self.setWindowTitle("SUBSPACE // TACTICAL BRIDGE TERMINAL")
        self.resize(1280, 780)
        self.setMinimumSize(1040, 660)

        self._build_ui()
        self._connect_signals()
        if self._hud_theme != "CYAN":
            self._apply_hud_theme(self._hud_theme)
        if resume_payload is not None:
            self._restore_mission_payload(resume_payload)
        else:
            self._refresh_telemetry_ui()
            self._start_mission_opening()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(12, 12, 12, 8)
        main_layout.setSpacing(10)

        # ---------------- HEADER BAR ----------------
        header = QFrame()
        header.setObjectName("HeaderBar")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(10, 6, 10, 6)
        header_layout.setSpacing(6)

        brand = QLabel("SUBSPACE //")
        brand.setObjectName("BrandTitle")
        brand.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        header_layout.addWidget(brand)

        self.ship_title_lbl = QLabel()
        self.ship_title_lbl.setObjectName("MetaValue")
        self.ship_title_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        header_layout.addWidget(self.ship_title_lbl)

        self.sector_lbl = QLabel()
        self.sector_lbl.setObjectName("MetaMuted")
        header_layout.addWidget(self.sector_lbl)

        self.chapter_lbl = QLabel()
        self.chapter_lbl.setObjectName("MetaMuted")
        header_layout.addWidget(self.chapter_lbl)

        header_layout.addStretch(1)

        self.alert_badge = QLabel("ALERT: GREEN")
        self.alert_badge.setObjectName("AlertBadge")
        self.alert_badge.setProperty("alert", "GREEN")
        self.alert_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        header_layout.addWidget(self.alert_badge)

        hdr_btn_qss = "padding: 4px 7px; font-size: 11px;"

        self.new_mission_btn = QPushButton("NEW")
        self.new_mission_btn.setStyleSheet(hdr_btn_qss)
        self.new_mission_btn.setToolTip("Neue Mission starten")
        self.new_mission_btn.clicked.connect(self._on_new_mission)
        header_layout.addWidget(self.new_mission_btn)

        self.starmap_btn = QPushButton("STAR MAP")
        self.starmap_btn.setStyleSheet(hdr_btn_qss)
        self.starmap_btn.setToolTip("Sektor-Sternenkarte & Warp-Sprung")
        self.starmap_btn.clicked.connect(self._on_open_starmap)
        header_layout.addWidget(self.starmap_btn)

        self.save_btn = QPushButton("SAVE")
        self.save_btn.setStyleSheet(hdr_btn_qss)
        self.save_btn.setToolTip("Mission speichern")
        self.save_btn.clicked.connect(self._on_save_mission)
        header_layout.addWidget(self.save_btn)

        self.load_btn = QPushButton("LOAD")
        self.load_btn.setStyleSheet(hdr_btn_qss)
        self.load_btn.setToolTip("Mission laden")
        self.load_btn.clicked.connect(self._on_load_mission)
        header_layout.addWidget(self.load_btn)

        self.export_btn = QPushButton("EXPORT")
        self.export_btn.setStyleSheet(hdr_btn_qss)
        self.export_btn.setToolTip("Logbuch als Markdown/Text exportieren")
        self.export_btn.clicked.connect(self._on_export_logbook)
        header_layout.addWidget(self.export_btn)

        self.captains_log_btn = QPushButton("LOG")
        self.captains_log_btn.setStyleSheet(hdr_btn_qss)
        self.captains_log_btn.setToolTip("Vertontes Computerlogbuch abspielen")
        self.captains_log_btn.clicked.connect(self._on_play_captains_log)
        header_layout.addWidget(self.captains_log_btn)

        self.blackbox_btn = QPushButton("REPORT")
        self.blackbox_btn.setStyleSheet(hdr_btn_qss)
        self.blackbox_btn.setToolTip("Blackbox-Protokoll & Missionsstatistik anzeigen")
        self.blackbox_btn.clicked.connect(self._on_open_blackbox_report)
        header_layout.addWidget(self.blackbox_btn)

        self._hud_theme = str(self.config.section("gameplay").get("hud_theme", "CYAN") or "CYAN").upper()
        self.theme_btn = QPushButton(f"HUD: {self._hud_theme}")
        self.theme_btn.setStyleSheet(hdr_btn_qss)
        self.theme_btn.setToolTip("HUD-Farbschema wechseln (LCARS CYAN / NOSTROMO AMBER / TACTICAL RED)")
        self.theme_btn.clicked.connect(self._on_cycle_hud_theme)
        header_layout.addWidget(self.theme_btn)

        self.about_btn = QPushButton("?")
        self.about_btn.setStyleSheet(hdr_btn_qss)
        self.about_btn.setToolTip("About SUBSPACE")
        self.about_btn.clicked.connect(self._show_about_dialog)
        header_layout.addWidget(self.about_btn)

        main_layout.addWidget(header)

        # ---------------- 3-COLUMN SPLITTER ----------------
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)

        # --- LEFT COLUMN: Telemetry & Radar ---
        left_panel = QFrame()
        left_panel.setObjectName("PanelCard")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(6)

        self.telem_hdr_lbl = QLabel("SYSTEM TELEMETRY")
        self.telem_hdr_lbl.setObjectName("SectionHeader")
        left_layout.addWidget(self.telem_hdr_lbl)

        self.hull_lbl = QLabel("HULL INTEGRITY")
        self.hull_bar = QProgressBar()
        self.hull_bar.setObjectName("HullBar")
        left_layout.addWidget(self.hull_lbl)
        left_layout.addWidget(self.hull_bar)

        self.energy_lbl = QLabel("REACTOR ENERGY")
        self.energy_bar = QProgressBar()
        self.energy_bar.setObjectName("EnergyBar")
        self.energy_bar.setRange(0, 100)
        left_layout.addWidget(self.energy_lbl)
        left_layout.addWidget(self.energy_bar)

        self.fuel_lbl = QLabel("DEUTERIUM FUEL")
        self.fuel_bar = QProgressBar()
        self.fuel_bar.setObjectName("FuelBar")
        self.fuel_bar.setRange(0, 100)
        left_layout.addWidget(self.fuel_lbl)
        left_layout.addWidget(self.fuel_bar)

        stress_row = QHBoxLayout()
        self.stress_lbl = QLabel("CREW STRESS:")
        self.stress_lbl.setObjectName("MetaMuted")
        self.stress_bar = QProgressBar()
        self.stress_bar.setRange(0, 100)
        self.stress_bar.setFixedHeight(14)
        self.salvage_badge_lbl = QLabel("SALVAGE: 15")
        self.salvage_badge_lbl.setStyleSheet(
            "color: #FF9F1C; font-weight: bold; font-size: 11px; padding: 1px 6px; "
            "border: 1px solid #FF9F1C; border-radius: 3px; background-color: #2B1F0B;"
        )
        stress_row.addWidget(self.stress_lbl)
        stress_row.addWidget(self.stress_bar, 1)
        stress_row.addWidget(self.salvage_badge_lbl)
        left_layout.addLayout(stress_row)

        self.spec_summary_lbl = QLabel()
        self.spec_summary_lbl.setObjectName("MetaMuted")
        left_layout.addWidget(self.spec_summary_lbl)

        self.pwr_hdr_lbl = QLabel("POWER ROUTING & SUBSYSTEMS")
        self.pwr_hdr_lbl.setObjectName("SectionHeader")
        left_layout.addWidget(self.pwr_hdr_lbl)

        self.power_lbl = QLabel("SHD 34% | SNS 33% | ENG 33%")
        self.power_lbl.setObjectName("MetaMuted")
        left_layout.addWidget(self.power_lbl)

        pwr_btn_row = QHBoxLayout()
        self._pwr_buttons: dict[tuple[int, int, int], QPushButton] = {}
        for plabel, vals in (
            ("BAL", (34, 33, 33)),
            ("SHD+", (60, 20, 20)),
            ("SNS+", (20, 60, 20)),
            ("ENG+", (20, 20, 60)),
        ):
            pbtn = QPushButton(plabel)
            pbtn.setToolTip(f"Energieverteilung: {vals[0]}% Schilde / {vals[1]}% Sensoren / {vals[2]}% Antrieb")
            pbtn.clicked.connect(lambda _=False, v=vals: self._on_set_power_routing(*v))
            self._pwr_buttons[vals] = pbtn
            pwr_btn_row.addWidget(pbtn)
        left_layout.addLayout(pwr_btn_row)

        subsys_row = QHBoxLayout()
        subsys_row.setSpacing(4)
        self.subsystem_btns: dict[str, QPushButton] = {}
        for skey in SUBSYSTEM_KEYS:
            sbtn = QPushButton(f"{skey[:4]}:NOM")
            sbtn.setToolTip("Bei Schaden/Ausfall klicken für Notfall-Feldreparatur (-8 Salvage oder -12 Energie)")
            sbtn.clicked.connect(lambda _=False, k=skey: self._on_repair_subsystem(k))
            self.subsystem_btns[skey] = sbtn
            subsys_row.addWidget(sbtn)
        left_layout.addLayout(subsys_row)

        self.schematic_widget = ShipSchematicWidget()
        self.schematic_widget.subsystem_clicked.connect(self._on_repair_subsystem)
        left_layout.addWidget(self.schematic_widget)

        self.radar_hdr_lbl = QLabel("TACTICAL RADAR & SUBSPACE SCOPE")
        self.radar_hdr_lbl.setObjectName("SectionHeader")
        left_layout.addWidget(self.radar_hdr_lbl)

        self.radar_widget = RadarOscilloscopeWidget()
        self.radar_widget.set_voice_amplitude_provider(self.sound_engine.get_voice_amplitude)
        self.radar_widget.contact_clicked.connect(self._on_radar_contact_clicked)
        left_layout.addWidget(self.radar_widget, 1)

        radar_act_row = QHBoxLayout()
        radar_act_row.setSpacing(4)
        self.tune_freq_btn = QPushButton("TUNE FREQ")
        self.tune_freq_btn.setStyleSheet("padding: 4px 4px; font-size: 10px;")
        self.tune_freq_btn.setToolTip("Subraum-Frequenzabgleich starten (+Salvage, +Fortschritt & Hinweise)")
        self.tune_freq_btn.clicked.connect(self._on_open_signal_tuner)
        self.hack_target_btn = QPushButton("HACK TARGET")
        self.hack_target_btn.setStyleSheet("padding: 4px 4px; font-size: 10px;")
        self.hack_target_btn.setToolTip("Cyber-Breach Minigame: Schaltet Ziel-Schilde ab (+Salvage & SCIENCE/SYNDICATE-Ruf)")
        self.hack_target_btn.clicked.connect(self._on_hack_target)
        self.away_team_btn = QPushButton("AWAY TEAM")
        self.away_team_btn.setStyleSheet("padding: 4px 4px; font-size: 10px;")
        self.away_team_btn.setToolTip("Außenteam (EVA-Team) entsenden (Artefakt, Datenkern oder Hinterhalt)")
        self.away_team_btn.clicked.connect(self._on_send_away_team)
        radar_act_row.addWidget(self.tune_freq_btn, 1)
        radar_act_row.addWidget(self.hack_target_btn, 1)
        radar_act_row.addWidget(self.away_team_btn, 1)
        left_layout.addLayout(radar_act_row)

        radar_act_row2 = QHBoxLayout()
        radar_act_row2.setSpacing(4)
        self.hail_target_btn = QPushButton("HAIL TARGET")
        self.hail_target_btn.setStyleSheet("padding: 4px 4px; font-size: 10px;")
        self.hail_target_btn.setToolTip("Markiertes Radarziel anfunken (öffnet COMMS-Kanal)")
        self.hail_target_btn.clicked.connect(self._on_hail_target)
        self.torpedo_btn = QPushButton("TORPEDO (3)")
        self.torpedo_btn.setStyleSheet("padding: 4px 4px; font-size: 10px; border-color: #FF9F1C; color: #FF9F1C;")
        self.torpedo_btn.setToolTip("Quantentorpedo auf Ziel abfeuern (doppelter Schaden bei ausgeschalteten Ziel-Schilden)")
        self.torpedo_btn.clicked.connect(self._on_fire_torpedo)
        self.stealth_btn = QPushButton("STEALTH: OFF")
        self.stealth_btn.setCheckable(True)
        self.stealth_btn.setStyleSheet("padding: 4px 4px; font-size: 10px;")
        self.stealth_btn.setToolTip("Silent Running: -50% Energieverbrauch & beruhigt RED-Alert (sperrt Waffen & Scans)")
        self.stealth_btn.clicked.connect(self._on_toggle_silent_running)
        radar_act_row2.addWidget(self.hail_target_btn, 1)
        radar_act_row2.addWidget(self.torpedo_btn, 1)
        radar_act_row2.addWidget(self.stealth_btn, 1)
        left_layout.addLayout(radar_act_row2)

        # --- MIDDLE COLUMN: Live Transcript & Logbook ---
        mid_panel = QFrame()
        mid_panel.setObjectName("PanelCard")
        mid_layout = QVBoxLayout(mid_panel)
        mid_layout.setContentsMargins(12, 12, 12, 12)
        mid_layout.setSpacing(8)

        mid_hdr_row = QHBoxLayout()
        self.view_hdr_lbl = QLabel("MAIN VIEWSCREEN & LIVE TRANSCRIPT")
        self.view_hdr_lbl.setObjectName("SectionHeader")
        self.viewscreen_toggle_btn = QPushButton("SCREEN: ON")
        self.viewscreen_toggle_btn.setCheckable(True)
        self.viewscreen_toggle_btn.setChecked(True)
        self.viewscreen_toggle_btn.setToolTip("Animierten Brücken-Viewscreen ein-/ausblenden")
        self.viewscreen_toggle_btn.clicked.connect(self._on_toggle_viewscreen)
        mid_hdr_row.addWidget(self.view_hdr_lbl, 1)
        mid_hdr_row.addWidget(self.viewscreen_toggle_btn)
        mid_layout.addLayout(mid_hdr_row)

        self.mission_tracker = MissionTrackerBar()
        mid_layout.addWidget(self.mission_tracker)

        self.viewscreen_widget = MainViewscreenWidget()
        self.viewscreen_widget.setToolTip(
            "Linksklick auf Objekt: Ziel aufschalten & Scan | Rechts-/Doppelklick: Phaser / Traktorstrahl abfeuern"
        )
        self.viewscreen_widget.contact_clicked.connect(self._on_radar_contact_clicked)
        self.viewscreen_widget.contact_action_triggered.connect(self._on_viewscreen_contact_action)
        mid_layout.addWidget(self.viewscreen_widget)

        trans_hdr_row = QHBoxLayout()
        trans_hdr_row.setSpacing(4)
        self.crew_avatar = CrewAvatarWidget()
        self.crew_avatar.set_voice_amplitude_provider(self.sound_engine.get_voice_amplitude)
        self.trans_hdr_lbl = QLabel("TRANSCRIPT")
        self.trans_hdr_lbl.setObjectName("SectionHeader")
        self.trans_hdr_lbl.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred)
        self.speaker_pill_lbl = QLabel("STANDBY")
        self.speaker_pill_lbl.setStyleSheet(
            "color: #8FAAC4; font-size: 10px; font-weight: bold; padding: 2px 6px; "
            "border: 1px solid #1F3246; border-radius: 3px; background-color: #091017;"
        )
        font_minus_btn = QPushButton("A-")
        font_minus_btn.setFixedSize(30, 22)
        font_minus_btn.setStyleSheet("padding: 1px 3px; font-size: 10px;")
        font_minus_btn.setToolTip("Transkript-Schrift verkleinern")
        font_minus_btn.clicked.connect(lambda: self._adjust_transcript_font(-1))
        font_plus_btn = QPushButton("A+")
        font_plus_btn.setFixedSize(30, 22)
        font_plus_btn.setStyleSheet("padding: 1px 3px; font-size: 10px;")
        font_plus_btn.setToolTip("Transkript-Schrift vergrößern")
        font_plus_btn.clicked.connect(lambda: self._adjust_transcript_font(1))
        trans_hdr_row.addWidget(self.crew_avatar)
        trans_hdr_row.addWidget(self.trans_hdr_lbl)
        self._filter_btns: dict[str, QPushButton] = {}
        for fkey, flbl in (("ALL", "ALL"), ("DIALOG", "CREW"), ("LOG", "LOG"), ("SYS", "SYS")):
            fbtn = QPushButton(flbl)
            fbtn.setFixedHeight(22)
            fbtn.setStyleSheet("padding: 1px 5px; font-size: 9px;")
            fbtn.clicked.connect(lambda _=False, k=fkey: self._set_transcript_filter(k))
            self._filter_btns[fkey] = fbtn
            trans_hdr_row.addWidget(fbtn)
        trans_hdr_row.addStretch(1)
        trans_hdr_row.addWidget(self.speaker_pill_lbl)
        trans_hdr_row.addWidget(font_minus_btn)
        trans_hdr_row.addWidget(font_plus_btn)
        mid_layout.addLayout(trans_hdr_row)
        self._style_transcript_filter_btns()

        self.decoding_banner = QLabel("SUBSPACE DECODING... // RECEIVING SIGNAL")
        self.decoding_banner.setObjectName("DecodingBanner")
        self.decoding_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.decoding_banner.setWordWrap(True)
        self.decoding_banner.hide()
        mid_layout.addWidget(self.decoding_banner)

        self.crisis_banner = QLabel()
        self.crisis_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.crisis_banner.setStyleSheet(
            "background-color: #4A101B; color: #FF3B5C; border: 1px solid #FF3B5C; "
            "border-radius: 4px; padding: 6px; font-weight: bold; letter-spacing: 1px;"
        )
        self.crisis_banner.hide()
        mid_layout.addWidget(self.crisis_banner)

        self.transcript_view = QTextBrowser()
        self.transcript_view.setObjectName("TranscriptView")
        self.transcript_view.setOpenExternalLinks(False)
        mid_layout.addWidget(self.transcript_view, 1)

        # --- RIGHT COLUMN: Tactical Command Console & Audio ---
        right_panel = QFrame()
        right_panel.setObjectName("PanelCard")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(6)

        cmd_hdr_row = QHBoxLayout()
        cmd_hdr_row.setSpacing(6)
        self.cmd_hdr_lbl = QLabel("TACTICAL COMMAND CONSOLE")
        self.cmd_hdr_lbl.setObjectName("SectionHeader")
        self.auto_story_btn = QPushButton("AUTO-STORY")
        self.auto_story_btn.setCheckable(True)
        self.auto_story_btn.setChecked(self._auto_story_enabled)
        self.auto_story_btn.setFixedHeight(22)
        self.auto_story_btn.clicked.connect(self._on_toggle_auto_story)
        cmd_hdr_row.addWidget(self.cmd_hdr_lbl, 1)
        cmd_hdr_row.addWidget(self.auto_story_btn)
        right_layout.addLayout(cmd_hdr_row)

        self.choice_buttons: list[QPushButton] = []
        for idx in range(3):
            btn = _WrappedChoiceButton(f"[{idx + 1}] Standing by...", hotkey=str(idx + 1))
            btn.clicked.connect(lambda _=False, i=idx: self._on_choice_clicked(i))
            self.choice_buttons.append(btn)
            right_layout.addWidget(btn)

        self.order_lbl = QLabel("CAPTAIN'S DIRECT ORDER:")
        self.order_lbl.setObjectName("MetaMuted")
        right_layout.addWidget(self.order_lbl)

        self.order_input = QLineEdit()
        self.order_input.setPlaceholderText("Captain's Direct Order / Frage an Schiffscomputer...")
        self.order_input.textChanged.connect(self._on_order_typing)
        self.order_input.returnPressed.connect(self._on_direct_order)
        right_layout.addWidget(self.order_input)

        order_btn_row = QHBoxLayout()
        order_btn_row.setSpacing(6)
        self.send_order_btn = QPushButton("TRANSMIT (CREW)")
        self.send_order_btn.setObjectName("PrimaryActionBtn")
        self.send_order_btn.clicked.connect(self._on_direct_order)

        # Visually cohesive 1-on-1 Officer Intercom Pill Group (accent-colored per role)
        self.intercom_group_frame = QFrame()
        self.intercom_group_frame.setObjectName("IntercomGroup")
        ic_lay = QHBoxLayout(self.intercom_group_frame)
        ic_lay.setContentsMargins(2, 2, 2, 2)
        ic_lay.setSpacing(2)
        self.intercom_target_combo = QComboBox()
        self.intercom_target_combo.setFixedWidth(60)
        self.intercom_target_combo.addItem("AI", "AI")
        self.intercom_target_combo.addItem("ENG", "ENGINEERING")
        self.intercom_target_combo.addItem("NAV", "NAV")
        self.intercom_target_combo.currentIndexChanged.connect(self._sync_intercom_tooltip)
        self.ask_ai_text_btn = QPushButton("INTERCOM")
        self.ask_ai_text_btn.clicked.connect(self._on_ask_ai_text)
        ic_lay.addWidget(self.intercom_target_combo)
        ic_lay.addWidget(self.ask_ai_text_btn, 1)

        order_btn_row.addWidget(self.send_order_btn, 5)
        order_btn_row.addWidget(self.intercom_group_frame, 5)
        right_layout.addLayout(order_btn_row)

        # Compact 1-Row Voice / Radio Bar (PTT Crew, Dynamic Intercom F2, Hands-Free VAD)
        stt_row = QHBoxLayout()
        stt_row.setSpacing(4)
        self.mic_btn = QPushButton("🎙 CREW (F1)")
        self.mic_btn.setFixedHeight(26)
        self.mic_btn.pressed.connect(lambda: self._on_ptt_pressed("CREW"))
        self.mic_btn.released.connect(self._on_ptt_released)

        self.com_ai_btn = QPushButton("🎙 AI (F2)")
        self.com_ai_btn.setFixedHeight(26)
        self.com_ai_btn.pressed.connect(lambda: self._on_ptt_pressed("AI_COM"))
        self.com_ai_btn.released.connect(self._on_ptt_released)

        self.handsfree_btn = QPushButton("VAD: OFF")
        self.handsfree_btn.setCheckable(True)
        self.handsfree_btn.setFixedHeight(26)
        self.handsfree_btn.clicked.connect(self._on_toggle_handsfree)

        stt_row.addWidget(self.mic_btn, 1)
        stt_row.addWidget(self.com_ai_btn, 1)
        stt_row.addWidget(self.handsfree_btn, 1)
        right_layout.addLayout(stt_row)

        # Crew Officer Tactical Abilities (Station-color-accented cooldown commands)
        ab_row = QHBoxLayout()
        ab_row.setSpacing(4)
        self.ability_btns: dict[str, QPushButton] = {}
        ab_defs = (
            ("OVERDRIVE", "ENG: OVERDRIVE", "Engineering: +25% Energie & Schild-Boost (+12% Stress, Cooldown 4 Züge)"),
            ("EVASIVE", "NAV: EVASIVE", "Navigation: Bricht aktive Krise sofort ab & weicht nächstem Hüllentreffer aus (-10% Fuel, Cooldown 4 Züge)"),
            ("TACHYON", "AI: TACHYON", "Schiffs-KI: Enttarnt Schwachstellen (+10 Salvage, +12% Fortschritt, +1 SCIENCE, -6% Energie)"),
        )
        for aid, alabel, atip in ab_defs:
            abtn = QPushButton(alabel)
            abtn.setFixedHeight(24)
            abtn.setToolTip(atip)
            abtn.clicked.connect(lambda _=False, k=aid: self._on_use_crew_ability(k))
            self.ability_btns[aid] = abtn
            ab_row.addWidget(abtn, 1)
        right_layout.addLayout(ab_row)

        # Spacious Tactical Intel & Persistent Memory Tabs (shows full crew + artifacts + upgrades + rep + objective)
        self.intel_tabs = QTabWidget()
        self.intel_tabs.setMinimumHeight(140)
        intel_tab = QWidget()
        intel_lay = QVBoxLayout(intel_tab)
        intel_lay.setContentsMargins(4, 4, 4, 4)
        intel_lay.setSpacing(3)
        self.intel_summary_view = QTextBrowser()
        self.intel_summary_view.setObjectName("TranscriptView")
        self.intel_summary_view.setStyleSheet("font-size: 11px; padding: 4px;")
        self.intel_summary_view.setOpenLinks(False)
        self.intel_summary_view.setOpenExternalLinks(False)
        self.intel_summary_view.anchorClicked.connect(self._on_intel_link_clicked)
        self.use_artifact_btn = QPushButton("USE ARTIFACT (0)")
        self.use_artifact_btn.setFixedHeight(23)
        self.use_artifact_btn.setStyleSheet(
            "padding: 1px 8px; font-size: 10px; font-weight: bold; "
            "border-color: #39FF88; color: #39FF88; background-color: #0D2920;"
        )
        self.use_artifact_btn.setToolTip("Geborgenes Alien-Artefakt auf der Brücke aktivieren")
        self.use_artifact_btn.setVisible(False)
        self.use_artifact_btn.clicked.connect(self._on_activate_artifact)
        intel_lay.addWidget(self.intel_summary_view, 1)
        intel_lay.addWidget(self.use_artifact_btn)

        mem_tab = QWidget()
        mem_lay = QVBoxLayout(mem_tab)
        mem_lay.setContentsMargins(4, 4, 4, 4)
        self.memory_list_view = QTextBrowser()
        self.memory_list_view.setObjectName("TranscriptView")
        self.memory_list_view.setStyleSheet("font-size: 11px; padding: 4px;")
        mem_lay.addWidget(self.memory_list_view)

        self.intel_tabs.addTab(intel_tab, "TACTICAL INTEL")
        self.intel_tabs.addTab(mem_tab, "MEMORY (0)")
        right_layout.addWidget(self.intel_tabs, 1)

        # Ultra-Compact 2-Row Bottom Audio & Engine Bar (Server URL moved to Settings -> AI Engine)
        self.audio_hdr_lbl = QLabel("AUDIO & ENGINE CONTROL")
        self.audio_hdr_lbl.setObjectName("SectionHeader")
        right_layout.addWidget(self.audio_hdr_lbl)

        voice_ctrl_row = QHBoxLayout()
        voice_ctrl_row.setSpacing(4)
        compact_btn_qss = "padding: 4px 5px; font-size: 10px;"
        self.skip_voice_btn = QPushButton("SKIP")
        self.skip_voice_btn.setStyleSheet(compact_btn_qss)
        self.skip_voice_btn.clicked.connect(self._on_skip_voice)
        self.voices_cfg_btn = QPushButton("VOICES")
        self.voices_cfg_btn.setStyleSheet(compact_btn_qss)
        self.voices_cfg_btn.clicked.connect(self._on_configure_voices)
        self.hf_dl_btn = QPushButton("MODELS")
        self.hf_dl_btn.setStyleSheet(compact_btn_qss)
        self.hf_dl_btn.clicked.connect(self._on_open_hf_downloader)
        self.audio_cfg_btn = QPushButton("SETTINGS")
        self.audio_cfg_btn.setStyleSheet(compact_btn_qss)
        self.audio_cfg_btn.clicked.connect(self._on_open_audio_settings)
        voice_ctrl_row.addWidget(self.skip_voice_btn, 1)
        voice_ctrl_row.addWidget(self.voices_cfg_btn, 1)
        voice_ctrl_row.addWidget(self.hf_dl_btn, 1)
        voice_ctrl_row.addWidget(self.audio_cfg_btn, 1)
        right_layout.addLayout(voice_ctrl_row)

        engine_row = QHBoxLayout()
        engine_row.setSpacing(5)
        self.engine_status_lbl = QLabel()
        self.engine_status_lbl.setObjectName("MetaMuted")
        self.engine_status_lbl.setStyleSheet("font-size: 10px; color: #8FAAC4;")
        self.llm_connect_btn = QPushButton("↻")
        self.llm_connect_btn.setFixedSize(28, 26)
        self.llm_connect_btn.setStyleSheet("padding: 1px; font-size: 13px; font-weight: bold;")
        self.llm_connect_btn.clicked.connect(self._on_reconnect_llm)
        engine_row.addWidget(self.engine_status_lbl, 1)
        engine_row.addWidget(self.llm_connect_btn)
        right_layout.addLayout(engine_row)
        self._refresh_engine_status()

        splitter.addWidget(left_panel)
        splitter.addWidget(mid_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([290, 680, 350])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 2)
        splitter.setStretchFactor(2, 1)
        main_layout.addWidget(splitter, 1)

        # ---------------- FOOTER / STATUS BAR ----------------
        self.status_lbl = QLabel("BRIDGE READY // AWAITING ORDERS")
        self.author_lbl = QLabel("SUBSPACE by mr.robot (mr.robotic@googlemail.com)")
        self.statusBar().setContentsMargins(6, 0, 6, 0)
        self.statusBar().addWidget(self.status_lbl, 1)
        self.statusBar().addPermanentWidget(self.author_lbl)
        self._apply_bridge_language()

    def _intercom_role_short(self, role_k: str) -> str:
        return "ENG" if role_k == "ENGINEERING" else ("NAV" if role_k == "NAV" else "AI")

    def _voice_crew_label(self) -> str:
        pl = self.state.language == "PL"
        return "🎙 ZAŁOGA (F1)" if pl else "🎙 CREW (F1)"

    def _voice_intercom_label(self) -> str:
        role_k = str(self.intercom_target_combo.currentData() or "AI").upper() if hasattr(self, "intercom_target_combo") else "AI"
        return f"🎙 {self._intercom_role_short(role_k)} (F2)"

    def _handsfree_label(self, active: bool) -> str:
        de = self.state.language == "DE"
        pl = self.state.language == "PL"
        if active:
            return "FREISPR.: ●" if de else ("BEZ RĄK: ●" if pl else "VAD: ON ●")
        return "FREISPR.: AUS" if de else ("BEZ RĄK: WYŁ" if pl else "VAD: OFF")

    def _auto_story_label(self, enabled: bool) -> str:
        de = self.state.language == "DE"
        pl = self.state.language == "PL"
        if enabled:
            return f"AUTO: AN ({self._auto_story_seconds}s)" if de else (f"AUTO: WŁ ({self._auto_story_seconds}s)" if pl else f"AUTO: ON ({self._auto_story_seconds}s)")
        return "AUTO: AUS" if de else ("AUTO: WYŁ" if pl else "AUTO: OFF")

    def _sync_intercom_tooltip(self) -> None:
        if not hasattr(self, "intercom_target_combo") or not hasattr(self, "ask_ai_text_btn"):
            return
        role_k = str(self.intercom_target_combo.currentData() or "AI").upper()
        short_r = self._intercom_role_short(role_k)
        off_name = self.state.crew_names.get(role_k, role_k)
        de = self.state.language == "DE"
        pl = self.state.language == "PL"
        accent = {"AI": "#00E5FF", "ENGINEERING": "#FF9F1C", "NAV": "#39FF88"}.get(role_k, "#00E5FF")
        bg_tint = {"AI": "#0A1E2B", "ENGINEERING": "#24190A", "NAV": "#0B2419"}.get(role_k, "#0A1E2B")

        self.ask_ai_text_btn.setText("INTERKOM" if pl else "INTERCOM")
        if hasattr(self, "intercom_group_frame"):
            self.intercom_group_frame.setStyleSheet(
                f"QFrame#IntercomGroup {{ border: 1px solid {accent}; border-radius: 4px; background-color: {bg_tint}; }}"
            )
            self.intercom_target_combo.setStyleSheet(
                f"border: none; background: transparent; color: {accent}; font-weight: bold; padding: 2px 4px;"
            )
            self.ask_ai_text_btn.setStyleSheet(
                f"border: none; border-left: 1px solid #1F3246; border-radius: 0px; "
                f"background: transparent; color: {accent}; font-weight: bold; padding: 4px 6px;"
            )

        self.ask_ai_text_btn.setToolTip(
            f"1-zu-1 Privat-Intercom an {off_name} ({role_k}) — kein Zug-Verbrauch (oder @eng / @nav / @ai tippen)"
            if de
            else (
                f"Prywatny Interkom 1-na-1 do {off_name} ({role_k}) — bez zużycia tury (lub wpisz @eng / @nav / @ai)"
                if pl
                else f"Private 1-on-1 Intercom to {off_name} ({role_k}) — no turn consumed (or type @eng / @nav / @ai)"
            )
        )
        if hasattr(self, "com_ai_btn") and not self.stt_engine.is_recording:
            self.com_ai_btn.setText(self._voice_intercom_label())
            self.com_ai_btn.setStyleSheet(
                f"padding: 2px 4px; font-size: 10px; border-left: 3px solid {accent};"
            )
            self.com_ai_btn.setToolTip(
                f"Gedrückt halten (F2): Per Stimme direkt mit {off_name} ({short_r}) sprechen"
                if de
                else (
                    f"Przytrzymaj (F2): Rozmowa głosowa bezpośrednio z {off_name} ({short_r})"
                    if pl
                    else f"Hold (F2): Speak directly to {off_name} ({short_r}) via Intercom"
                )
            )

    def _on_intel_link_clicked(self, url) -> None:
        """Clicking an officer name inside TACTICAL INTEL selects them for 1-on-1 Intercom."""
        raw = url.toString() if hasattr(url, "toString") else str(url)
        if not raw.startswith("intercom:"):
            return
        role_k = raw.split(":", 1)[1].upper().strip()
        if role_k not in ("AI", "ENGINEERING", "NAV"):
            return
        idx = self.intercom_target_combo.findData(role_k)
        if idx >= 0:
            self.intercom_target_combo.setCurrentIndex(idx)
        self.sound_engine.play_sfx("radio_click", 0.38)
        self.order_input.setFocus()
        off_name = self.state.crew_names.get(role_k, role_k)
        de = self.state.language == "DE"
        pl = self.state.language == "PL"
        self.status_lbl.setText(
            f"INTERCOM BEREIT -> {off_name} ({self._intercom_role_short(role_k)}) — Nachricht eingeben & INTERCOM klicken (oder F2)"
            if de
            else (
                f"INTERKOM GOTOWY -> {off_name} ({self._intercom_role_short(role_k)}) — wpisz wiadomość i kliknij INTERKOM (lub F2)"
                if pl
                else f"INTERCOM READY -> {off_name} ({self._intercom_role_short(role_k)}) — type message & click INTERCOM (or hold F2)"
            )
        )

    def _apply_bridge_language(self) -> None:
        """Apply DE / EN / PL labels & tooltips dynamically across the entire Tactical Bridge UI."""
        de = self.state.language == "DE"
        pl = self.state.language == "PL"

        # Left & Middle HUD Section Headers (100% localized DE / EN / PL)
        self.telem_hdr_lbl.setText(
            "SYSTEM-TELEMETRIE"
            if de
            else ("TELEMETRIA SYSTEMU" if pl else "SYSTEM TELEMETRY")
        )
        self._base_hull_lbl = (
            "HÜLLENINTEGRITÄT"
            if de
            else ("INTEGRALNOŚĆ KADŁUBA" if pl else "HULL INTEGRITY")
        )
        self._base_energy_lbl = (
            "REAKTORENERGIE"
            if de
            else ("ENERGIA REAKTORA" if pl else "REACTOR ENERGY")
        )
        self._base_fuel_lbl = (
            "DEUTERIUM-TREIBSTOFF"
            if de
            else ("PALIWO DEUTEROWE" if pl else "DEUTERIUM FUEL")
        )
        self.hull_lbl.setText(self._base_hull_lbl)
        self.energy_lbl.setText(self._base_energy_lbl)
        self.fuel_lbl.setText(self._base_fuel_lbl)
        self.stress_lbl.setText(
            "CREW-STRESS:" if de else ("STRES ZAŁOGI:" if pl else "CREW STRESS:")
        )
        self.pwr_hdr_lbl.setText(
            "ENERGIEVERTEILUNG & SUBSYSTEME"
            if de
            else ("DYSTRYBUCJA MOCY I PODSYSTEMY" if pl else "POWER ROUTING & SUBSYSTEMS")
        )
        self.radar_hdr_lbl.setText(
            "TAKTIK-RADAR & SUBRAUM-SCOPE"
            if de
            else ("RADAR TAKTYCZNY I SUBPRZESTRZEŃ" if pl else "TACTICAL RADAR & SUBSPACE SCOPE")
        )
        self.view_hdr_lbl.setText(
            "HAUPTSCHIRM & LIVE-TRANSKRIPT"
            if de
            else ("EKRAN GŁÓWNY I TRANSKRYPT" if pl else "MAIN VIEWSCREEN & LIVE TRANSCRIPT")
        )
        self.trans_hdr_lbl.setText(
            "TRANSKRIPT" if de else ("TRANSKRYPT" if pl else "TRANSCRIPT")
        )

        self.cmd_hdr_lbl.setText(
            "TAKTISCHE KOMMANDOKONSOLE"
            if de
            else ("TAKTYCZNA KONSOLA" if pl else "TACTICAL COMMAND CONSOLE")
        )
        self.auto_story_btn.setText(self._auto_story_label(self._auto_story_enabled))
        self._style_auto_story_btn()
        self.auto_story_btn.setToolTip(
            "Auto-Story (Hörspiel-Modus): Führt die Mission automatisch weiter, wenn kein Befehl folgt"
            if de
            else (
                "Auto-Story (tryb słuchowiska): Automatycznie kontynuuje fabułę po pauzie"
                if pl
                else "Auto-Story (Audio Drama mode): Automatically advances scene after pause"
            )
        )
        self.order_lbl.setText(
            "DIREKTER BEFEHL DES CAPTAINS:"
            if de
            else ("BEZPOŚREDNI ROZKAZ KAPITANA:" if pl else "CAPTAIN'S DIRECT ORDER:")
        )
        self.send_order_btn.setText(
            "SENDEN (CREW)" if de else ("WYŚLIJ (ZAŁOGA)" if pl else "TRANSMIT (CREW)")
        )
        self.audio_hdr_lbl.setText(
            "AUDIO & ENGINE"
            if de
            else ("AUDIO I SILNIK" if pl else "AUDIO & ENGINE")
        )
        self.skip_voice_btn.setText("SKIP" if not pl else "POMIŃ")
        self.voices_cfg_btn.setText("STIMMEN" if de else ("GŁOSY" if pl else "VOICES"))
        self.hf_dl_btn.setText("MODELLE" if de else ("MODELE" if pl else "MODELS"))
        self.hf_dl_btn.setToolTip(
            "GGUF-Modelle, Whisper-STT & Kokoro/Piper-Stimmen verwalten"
            if de
            else (
                "Zarządzaj modelami GGUF, Whisper-STT oraz głosami Kokoro/Piper"
                if pl
                else "Manage GGUF models, Whisper STT & Kokoro/Piper voices"
            )
        )
        self.audio_cfg_btn.setText("OPTIONEN" if de else ("OPCJE" if pl else "SETTINGS"))
        self.audio_cfg_btn.setToolTip(
            "Audio, 8 Musikstile, Sprache (DE/EN/PL), KI-Server-URL & Sampling-Regler"
            if de
            else (
                "Audio, 8 stylów muzyki, Język (DE/EN/PL), URL serwera AI i Sampling"
                if pl
                else "Audio, 8 music styles, Language (DE/EN/PL), LLM Server URL & Sampling"
            )
        )
        self.intel_tabs.setTabText(
            0, "TAKTIK-INTEL" if de else ("DANE TAKTYCZNE" if pl else "TACTICAL INTEL")
        )
        self.intel_tabs.setTabText(
            1,
            f"{'GEDÄCHTNIS' if de else ('PAMIĘĆ' if pl else 'MEMORY')} ({len(self.state.memory_facts)})",
        )
        self.starmap_btn.setToolTip(
            "Sektor-Sternenkarte, Hangar & Warp-Sprung"
            if de
            else ("Mapa gwiezdna sektora, Hangar i Skok Warp" if pl else "Sector Star Map, Hangar & Warp Jump")
        )
        self.viewscreen_toggle_btn.setToolTip(
            "Animierten Brücken-Viewscreen ein-/ausblenden"
            if de
            else ("Pokaż/ukryj animowany ekran mostka" if pl else "Toggle animated bridge viewscreen")
        )
        self.stealth_btn.setToolTip(
            "Silent Running: -50% Energieverbrauch & beruhigt RED-Alert (sperrt Waffen & Scans)"
            if de
            else (
                "Cichy Lot: -50% zużycia energii i uspokaja alarm CZERWONY (blokuje broń i skany)"
                if pl
                else "Silent Running: -50% energy draw & calms RED alert (locks weapons & scans)"
            )
        )
        self.order_input.setPlaceholderText(
            "Befehl an Crew oder @eng / @nav / @ai für 1-zu-1 Intercom..."
            if de
            else (
                "Rozkaz dla załogi lub @eng / @nav / @ai (Interkom 1-na-1)..."
                if pl
                else "Order to Crew or @eng / @nav / @ai for 1-on-1 Intercom..."
            )
        )
        self.intercom_target_combo.setToolTip(
            "Intercom-Ziel wählen (AI / ENG / NAV) — oder @eng / @nav / @ai direkt eintippen!"
            if de
            else (
                "Wybierz cel Interkomu (AI / ENG / NAV) — lub wpisz @eng / @nav / @ai!"
                if pl
                else "Select Intercom target (AI / ENG / NAV) — or type @eng / @nav / @ai directly!"
            )
        )
        if not self.stt_engine.is_recording:
            self.mic_btn.setText(self._voice_crew_label())
            self.mic_btn.setStyleSheet("padding: 2px 4px; font-size: 10px;")
        self.handsfree_btn.setText(self._handsfree_label(self.stt_engine.is_handsfree))
        if not self.stt_engine.is_handsfree:
            self.handsfree_btn.setStyleSheet("padding: 2px 4px; font-size: 10px;")
        self._sync_intercom_tooltip()
        self.mic_btn.setToolTip(
            "Gedrückt halten (F1 / Leertaste): Crew-Befehl per Mikrofon sprechen"
            if de
            else (
                "Przytrzymaj (F1 / Spacja): Rozkaz głosowy dla załogi"
                if pl
                else "Hold (F1 / Space): Speak a bridge order to the crew"
            )
        )
        self.handsfree_btn.setToolTip(
            "Dauer-Spracherkennung (VAD). Mit 'Computer, ...' wird der Schiffscomputer direkt angesprochen."
            if de
            else (
                "Ciągłe rozpoznawanie mowy (VAD). Zacznij od 'Komputer, ...', aby mówić bezpośrednio do AI."
                if pl
                else "Continuous microphone voice detection (VAD). Say 'Computer, ...' to address the Ship Computer directly."
            )
        )
        self.skip_voice_btn.setToolTip(
            "Aktuelle Sprachausgabe überspringen (Esc)"
            if de
            else ("Pomiń aktualną kwestię głosową (Esc)" if pl else "Skip current crew voice line (Esc)")
        )
        self.voices_cfg_btn.setToolTip(
            "Stimmen & DSP-Effekte wählen (Kokoro DE/EN · Piper PL Auto-Switch)"
            if de
            else (
                "Wybierz głosy i efekty DSP (Auto-przełączanie DE/EN/PL)"
                if pl
                else "Select crew voices & DSP effects (Kokoro DE/EN · Piper PL auto-switch)"
            )
        )
        self._refresh_engine_status()
        if hasattr(self, "ability_btns"):
            tips = (
                {
                    "OVERDRIVE": "Engineering: +25% Energie & Schild-Boost (+12% Stress, Cooldown 4 Züge)",
                    "EVASIVE": "Navigation: Bricht aktive Krise sofort ab & weicht nächstem Hüllentreffer aus (-10% Fuel, Cooldown 4 Züge)",
                    "TACHYON": "Schiffs-KI: Enttarnt Schwachstellen (+10 Salvage, +12% Fortschritt, +1 SCIENCE, -6% Energie)",
                }
                if de
                else (
                    {
                        "OVERDRIVE": "Maszynownia: +25% Energii i Tarcz (+12% Stresu, odnowienie 4 tury)",
                        "EVASIVE": "Nawigacja: Przerywa kryzys i unika kolejnego trafienia (-10% Paliwa, odnowienie 4 tury)",
                        "TACHYON": "AI: Odsłania słabe punkty (+10 Złomu, +12% Postępu, +1 SCIENCE, -6% Energii)",
                    }
                    if pl
                    else {
                        "OVERDRIVE": "Engineering: +25% Energy & Shield boost (+12% Stress, 4-turn cooldown)",
                        "EVASIVE": "Navigation: Aborts active crisis & dodges next hull impact (-10% Fuel, 4-turn cooldown)",
                        "TACHYON": "Ship AI: Exposes target weakness (+10 Salvage, +12% Progress, +1 SCIENCE, -6% Energy)",
                    }
                )
            )
            for aid, abtn in self.ability_btns.items():
                if aid in tips:
                    abtn.setToolTip(tips[aid])
        if hasattr(self, "subsystem_btns"):
            sub_tip = (
                "Bei Schaden/Ausfall klicken für Notfall-Feldreparatur (-8 Salvage oder -12 Energie)"
                if de
                else (
                    "Kliknij przy uszkodzeniu, aby wykonać awaryjną naprawę (-8 Złomu lub -12 Energii)"
                    if pl
                    else "Click when damaged/offline for emergency field repair (-8 Salvage or -12 Energy)"
                )
            )
            for sbtn in self.subsystem_btns.values():
                sbtn.setToolTip(sub_tip)

    def _connect_signals(self) -> None:
        self.tts_pipeline.line_started.connect(self._on_tts_line_started)
        self.tts_pipeline.sequence_finished.connect(self._on_tts_sequence_finished)
        self.stt_engine.status_changed.connect(self._on_stt_status)
        self.stt_engine.transcription_ready.connect(self._on_stt_ready)
        self.stt_engine.transcription_failed.connect(self._on_stt_failed)
        self.stt_engine.barge_in_detected.connect(self._on_barge_in)

    # ------------------------------------------------------------------
    # Mission & Turn Execution
    # ------------------------------------------------------------------

    def _start_mission_opening(self) -> None:
        self._transcript_entries.clear()
        self._transcript_filter = "ALL"
        self._style_transcript_filter_btns()
        self.transcript_view.clear()
        self._append_system_line(
            f"INITIALIZING BRIDGE // {self.state.ship_name} ({self.state.ship_class_label}) — {self.state.sector}"
        )
        self._dispatch_order("__INIT__", echo_captain=False)

    def _on_choice_clicked(self, index: int) -> None:
        if 0 <= index < len(self._current_choices):
            order = self._current_choices[index].strip()
            if order:
                self.sound_engine.play_sfx("confirm_beep", 0.55)
                self._dispatch_order(order, echo_captain=True)

    def _parse_intercom_mention(self, text: str) -> tuple[str | None, str]:
        """Parse leading @eng / @nav / @ai / @<officer_name> shorthand for private 1-on-1 Intercom."""
        s = text.strip()
        if not s.startswith("@"):
            return None, s
        parts = s[1:].split(None, 1)
        if not parts:
            return None, s
        token = parts[0].strip(",:;!?").lower()
        rest = parts[1].strip() if len(parts) > 1 else ""
        if token in ("eng", "engineering", "tech", "chief", "chef", "ing", "inz", "inż"):
            return "ENGINEERING", rest
        if token in ("nav", "navigation", "helm", "pilot", "naw", "nawigacja"):
            return "NAV", rest
        if token in ("ai", "ki", "comp", "computer", "komputer", "core"):
            return "AI", rest
        # Match actual officer names dynamically (e.g. @vance, @nadia, @sorel, @zara, @athena)
        for role_k in ("AI", "ENGINEERING", "NAV"):
            nm = str(self.state.crew_names.get(role_k, "")).lower()
            words = [w.strip(".'\"-()") for w in nm.split() if len(w.strip(".'\"-()")) >= 3]
            if token in words or (len(token) >= 3 and nm.startswith(token)):
                return role_k, rest
        return None, s

    def _on_direct_order(self) -> None:
        order = self.order_input.text().strip()
        if not order or self._is_decoding:
            return
        self.order_input.clear()
        self.sound_engine.play_sfx("confirm_beep", 0.55)
        mention_role, clean_msg = self._parse_intercom_mention(order)
        if mention_role is not None and clean_msg:
            idx = self.intercom_target_combo.findData(mention_role)
            if idx >= 0:
                self.intercom_target_combo.setCurrentIndex(idx)
            self._dispatch_ai_query(clean_msg, target_role=mention_role)
            return
        self._dispatch_order(order, echo_captain=True)

    def _dispatch_order(self, order: str, echo_captain: bool) -> None:
        if self._is_decoding:
            return

        self._stop_auto_countdown()
        self._cancel_crisis(averted=True)
        if echo_captain:
            self._append_dialog_html("CAPTAIN", order)

        self._is_decoding = True
        self._set_controls_enabled(False)
        de = self.state.language == "DE"
        pl = self.state.language == "PL"
        self.decoding_banner.setText(
            "SUBRAUM-DEKODIERUNG... // EMPFANG"
            if de
            else ("DEKODOWANIE SUBPRZESTRZENI..." if pl else "SUBSPACE DECODING... // RECEIVING")
        )
        self.decoding_banner.show()
        self.status_lbl.setText("SUBSPACE-DECODING... // QUERYING TACTICAL NARRATIVE CORE")
        self.sound_engine.play_sfx("subspace_decode", 0.50)
        self.radar_widget.set_telemetry(
            self.state.alert_level,
            self.state.effective_sensor_range(),
            is_decoding=True,
            is_speaking=self._is_speaking,
        )
        self._sync_viewscreen()

        self._streamed_lines_count = 0
        self._last_dispatched_order = order
        self._llm_worker = _LLMWorker(self.llm_client, self.state, order)
        self._llm_worker.thinking_active.connect(self._on_llm_thinking_active)
        self._llm_worker.stream_line_ready.connect(self._on_stream_line_ready)
        self._llm_worker.turn_ready.connect(self._on_turn_ready)
        self._llm_worker.turn_failed.connect(self._on_turn_failed)
        self._llm_worker.start()

    def _on_llm_thinking_active(self) -> None:
        if self._closing or not self._is_decoding:
            return
        de = self.state.language == "DE"
        pl = self.state.language == "PL"
        self.decoding_banner.setText(
            "KI DENKT... // ANALYSIERE LAGE"
            if de
            else ("AI ANALIZUJE... // OBLICZENIA" if pl else "AI REASONING... // ANALYZING")
        )
        self.status_lbl.setText("AI THINKING ACTIVE... // COMPUTING MULTI-ACT RESPONSE")

    def _on_stream_line_ready(self, speaker: str, text: str) -> None:
        if self._closing:
            return
        if self._streamed_lines_count == 0:
            self._streamed_lines_count = 1
            self.decoding_banner.hide()
            self._is_speaking = True
            self.stt_engine.set_tts_active(True)
            self.status_lbl.setText("CREW TRANSMITTING (LIVE STREAM)... // AUDIO PIPELINE ACTIVE")
            self.tts_pipeline.start_streaming_session()
        else:
            self._streamed_lines_count += 1
        self.tts_pipeline.enqueue_stream_line(speaker, text, self.state.language)

    def _on_turn_ready(self, payload: dict) -> None:
        if self._closing:
            return
        self._is_decoding = False
        self.decoding_banner.hide()

        prev_alert = self.state.alert_level
        prev_act = self.state.story_act
        bp = payload.get("episode_blueprint")
        if isinstance(bp, dict) and bp:
            self.state.apply_episode_blueprint(bp)
            ep_title = self.state.episode_title or f"EPISODE {self.state.episode:02d}"
            self._append_system_line(
                f"EPISODE {self.state.episode:02d} // {ep_title} — {self.state.custom_story}"
            )
            act1_beat = self.state.current_act_beat()
            if act1_beat:
                self._append_log_entry(f"{self.state.current_act_title()} — {act1_beat}")

        delta = payload.get("state_delta", {})
        self.state.apply_delta(
            delta,
            payload.get("log_summary", ""),
            mission_progress=payload.get("mission_progress"),
            episode_status=str(payload.get("episode_status", "")),
        )
        act_rewritten = self.state.update_current_act(
            str(payload.get("act_title", "")),
            str(payload.get("act_objective", "")),
        )
        if act_rewritten:
            act_beat = self.state.current_act_beat()
            prefix = (
                "STORY-KURS DURCH CAPTAIN ANGEPASST -> "
                if self.state.language == "DE"
                else "STORY ARC ADAPTED TO CAPTAIN -> "
            )
            self._append_system_line(
                f"{prefix}{self.state.current_act_title()}"
                + (f" — {act_beat}" if act_beat else "")
            )
        elif not self.state.free_play and self.state.story_act != prev_act:
            act_beat = self.state.current_act_beat()
            act_announce = (
                f"{self.state.current_act_title()} — {act_beat}"
                if act_beat
                else self.state.current_act_title()
            )
            self._append_system_line(act_announce)
        mem_fact = str(payload.get("memory_fact", "")).strip()
        if mem_fact:
            self.state.add_memory_fact(mem_fact)
        dialog = payload.get("dialog", [])
        scene_blob = (
            str(payload.get("log_summary", ""))
            + " "
            + " ".join(str(d.get("text", "")) for d in dialog)
        )
        self.state.update_radar_from_scene(scene_blob, self.state.alert_level)
        grim_alerts = self.state.process_grimdark_turn_events(
            getattr(self, "_last_dispatched_order", "")
        )
        for gmsg in grim_alerts:
            self._append_system_line(gmsg)
            self.state.add_memory_fact(gmsg)
            if "MEUTEREI" in gmsg or "MUTINY" in gmsg:
                self.sound_engine.play_sfx("alert_klaxon", 0.65)

        # Reputation-driven Faction Consequence Events (Fleet / Syndicate / Science)
        fev = self.state.process_faction_events()
        if fev is not None:
            fsum = str(fev.get("summary", ""))
            if fsum:
                self._append_system_line(fsum)
                self.state.add_memory_fact(fsum)
            self.sound_engine.play_sfx(
                "alert_klaxon" if fev.get("hostile") else "faction_chime",
                0.62,
            )

        self._refresh_telemetry_ui()
        self._refresh_engine_status()

        if int(delta.get("hull", 0) or 0) < 0:
            self.radar_widget.trigger_hit_flash()
            self.viewscreen_widget.trigger_hit()
        elif (
            self.state.alert_level == "RED"
            and not self.state.is_destroyed_or_stranded()
            and self.state.turn_count >= 2
        ):
            # Active hostile return fire under RED alert (mitigated by SHD+ / ENG+ / EVASIVE)
            self._trigger_enemy_return_fire_if_any()

        self.sound_engine.adapt_music_to_alert(self.state.alert_level)
        self._trigger_contextual_sfx(delta, payload, prev_alert)

        # Dynamic Bridge Ambience Cues (creaking hull < 40%, heartbeat pulse >= 75% stress)
        hull_pct_now = int(round((self.state.hull / max(1, self.state.max_hull)) * 100))
        if 0 < hull_pct_now < 40:
            QTimer.singleShot(900, lambda: (not self._closing) and self.sound_engine.play_sfx("hull_creak", 0.48))
        if self.state.crew_stress >= 75 and not self.state.is_destroyed_or_stranded():
            QTimer.singleShot(1600, lambda: (not self._closing) and self.sound_engine.play_sfx("heartbeat_pulse", 0.50))

        # Trigger Red-Alert Time-Pressure Crisis on heavy hull/red-alert escalation
        if (
            self.state.alert_level == "RED"
            and int(delta.get("hull", 0) or 0) < 0
            and not self.state.is_destroyed_or_stranded()
        ):
            self._start_crisis(15)

        log_summary = str(payload.get("log_summary", "")).strip()
        if log_summary:
            self._append_log_entry(f"[T+{self.state.turn_count:02d}] {log_summary}")

        choices = payload.get("choices", [])
        self._current_choices = list(choices[:3])
        for idx, btn in enumerate(self.choice_buttons):
            label = self._current_choices[idx] if idx < len(self._current_choices) else "---"
            btn.setText(f"[{idx + 1}] {label}")

        if self.state.is_destroyed_or_stranded():
            self._append_system_line(
                "CRITICAL FAILURE: VESSEL UNRESPONSIVE. START A NEW MISSION TO RELAUNCH."
            )
            self._set_controls_enabled(False)
            self.status_lbl.setText("CRITICAL: VESSEL LOST OR STRANDED")
            if not self._blackbox_shown:
                self._blackbox_shown = True
                QTimer.singleShot(1400, self._on_open_blackbox_report)
        else:
            self._set_controls_enabled(True)
            if self.state.is_episode_complete():
                self.starmap_btn.setText("STAR MAP (JUMP READY)")
                self.starmap_btn.setStyleSheet(
                    "padding: 4px 7px; font-size: 11px; border-color: #39FF88; color: #39FF88;"
                )
                if not self._finale_announced:
                    self._finale_announced = True
                    rewards = self.state.complete_current_episode()
                    self._pending_debrief_rewards = rewards
                    self.state.add_memory_fact(
                        f"{self.state.sector}: Episode {self.state.episode} abgeschlossen (+{rewards.get('salvage_bonus', 15)} Salvage)."
                    )
                    self._append_system_line(
                        "★ EPISODE ABGESCHLOSSEN — BELOHNUNGEN GUTGESCHRIEBEN! ÖFFNE 'STAR MAP' FÜR DEN NÄCHSTEN SEKTOR."
                        if self.state.language == "DE"
                        else "★ EPISODE COMPLETE — REWARDS CREDITED! OPEN 'STAR MAP' FOR THE NEXT SECTOR."
                    )
                    self._refresh_telemetry_ui()
            self.status_lbl.setText("CREW TRANSMITTING... // AUDIO PIPELINE ACTIVE")

        self._save_autosave()

        self._is_speaking = True
        self.stt_engine.set_tts_active(True)
        if getattr(self, "_streamed_lines_count", 0) > 0:
            for item in dialog[self._streamed_lines_count :]:
                self.tts_pipeline.enqueue_stream_line(
                    str(item.get("speaker", "AI")),
                    str(item.get("text", "")),
                    self.state.language,
                )
            self.tts_pipeline.finish_streaming_session()
            self._streamed_lines_count = 0
        else:
            self.tts_pipeline.play_dialog(dialog, self.state.language)

    def _trigger_contextual_sfx(self, delta: dict, payload: dict, prev_alert: str) -> None:
        """Play procedural Sci-Fi SFX matching hull damage, weapons, or maneuvers."""
        hull_delta = int(delta.get("hull", 0) or 0)
        fuel_delta = int(delta.get("fuel", 0) or 0)
        combined_text = (
            str(payload.get("log_summary", ""))
            + " "
            + " ".join(str(d.get("text", "")) for d in payload.get("dialog", []))
        ).lower()

        if any(k in combined_text for k in ("bruch", "breach", "leck", "riss", "hüllenbruch", "fracture")):
            self.sound_engine.play_sfx("hull_breach", 0.72)
        elif any(k in combined_text for k in ("explos", "deton", "knall", "schockwelle", "shockwave")):
            self.sound_engine.play_sfx("explosion", 0.72)
        elif any(k in combined_text for k in ("laser", "phaser", "feuer", "waffe", "weapon", "fire", "beam")):
            self.sound_engine.play_sfx("laser", 0.68)
        elif hull_delta <= -7:
            self.sound_engine.play_sfx("hull_breach", 0.70)
        elif hull_delta < 0:
            self.sound_engine.play_sfx("shield_hit", 0.65)
        elif any(k in combined_text for k in ("warp", "sprung", "jump")):
            self.sound_engine.play_sfx("warp_jump", 0.62)
        elif fuel_delta <= -5 or any(k in combined_text for k in ("schub", "ausweich", "thruster", "burn")):
            self.sound_engine.play_sfx("thruster_burn", 0.58)
        elif self.state.alert_level == "RED" and prev_alert != "RED":
            self.sound_engine.play_sfx("alert_klaxon", 0.55)
        else:
            self.sound_engine.play_sfx("sonar_ping", 0.40)

    def _on_turn_failed(self, err: str) -> None:
        if getattr(self, "_streamed_lines_count", 0) > 0:
            self.tts_pipeline.finish_streaming_session()
            self._streamed_lines_count = 0
        self._is_decoding = False
        self.decoding_banner.hide()
        self._set_controls_enabled(True)
        self._append_system_line(f"SUBSPACE LINK ERROR: {err}")
        self.status_lbl.setText("READY // LINK RECOVERED")

    def _on_tts_line_started(self, speaker: str, text: str) -> None:
        if self._closing:
            return
        self._is_speaking = True
        self.stt_engine.set_tts_active(True)
        spk_up = speaker.upper()
        if spk_up == "COMMS":
            self.sound_engine.play_sfx("radio_click", 0.52)
        spk_cols = {
            "AI": "#00E5FF",
            "ENGINEERING": "#FF9F1C",
            "NAV": "#39FF88",
            "COMMS": "#FF6B9D",
        }
        scol = spk_cols.get(spk_up, "#DCE7F2")
        sname = self.state.crew_names.get(spk_up, "INCOMING COMMS" if spk_up == "COMMS" else spk_up).upper()
        prof = self.state.crew_profiles.get(spk_up) or {}
        entity_g = str(prof.get("gender", "")).upper()
        align_s = str(prof.get("alignment", "")).upper()
        mood_tag = f" · {self.state.crew_mood_label(spk_up).upper()}" if prof else ""
        self.speaker_pill_lbl.setText(f"● {sname}{mood_tag}")
        self.speaker_pill_lbl.setStyleSheet(
            f"color: {scol}; font-size: 10px; font-weight: bold; padding: 2px 7px; "
            f"border: 1px solid {scol}; border-radius: 3px; background-color: #0E1722;"
        )
        if hasattr(self, "crew_avatar"):
            self.crew_avatar.set_speaker(spk_up, True, entity_type=entity_g, alignment=align_s)
        self._append_dialog_html(speaker, text)
        self._trigger_line_sfx(text)
        self.radar_widget.set_telemetry(
            self.state.alert_level,
            self.state.effective_sensor_range(),
            is_decoding=self._is_decoding,
            is_speaking=True,
        )
        self._sync_viewscreen()

    def _trigger_line_sfx(self, text: str) -> None:
        """Trigger matching procedural SFX when a spoken dialog line depicts an action."""
        low = text.lower()
        if any(k in low for k in ("hüllenbruch", "breach", "leck", "riss", "fracture", "panzerung")):
            self.sound_engine.play_sfx("hull_breach", 0.68)
            self.viewscreen_widget.trigger_hit()
        elif any(k in low for k in ("explos", "deton", "schockwelle", "shockwave", "einschlag", "impact")):
            self.sound_engine.play_sfx("explosion", 0.68)
            self.viewscreen_widget.trigger_hit()
        elif any(k in low for k in ("laser", "phaser", "feuer", "waffen", "weapon", "beam", "salve")):
            self.sound_engine.play_sfx("laser", 0.64)
            self.viewscreen_widget.trigger_weapons_flash()
        elif any(k in low for k in ("schild", "shield", "deflektor", "deflector", "treffer", "struck")):
            self.sound_engine.play_sfx("shield_hit", 0.62)
        elif any(k in low for k in ("warp", "sprung", "jump")):
            self.sound_engine.play_sfx("warp_jump", 0.58)
        elif any(k in low for k in ("schub", "düsen", "thruster", "burn", "ausweich")):
            self.sound_engine.play_sfx("thruster_burn", 0.55)

    def _on_tts_sequence_finished(self) -> None:
        self._is_speaking = False
        self.stt_engine.set_tts_active(False)
        if self._closing:
            return
        self.speaker_pill_lbl.setText("STANDBY")
        self.speaker_pill_lbl.setStyleSheet(
            "color: #8FAAC4; font-size: 10px; font-weight: bold; padding: 2px 7px; "
            "border: 1px solid #1F3246; border-radius: 3px; background-color: #091017;"
        )
        if hasattr(self, "crew_avatar"):
            self.crew_avatar.set_speaker("STANDBY", False)
        self._refresh_engine_status()
        if not self._is_decoding and not self.state.is_destroyed_or_stranded():
            sector_done = self.state.is_episode_complete()
            if self._pending_debrief_rewards is not None:
                rewards = self._pending_debrief_rewards
                self._pending_debrief_rewards = None
                if self._auto_story_enabled:
                    # Seamless endless AUTO-STORY: log rewards inline without blocking modal dialog
                    salv = int(rewards.get("salvage_bonus", 15))
                    relief = int(rewards.get("stress_relief", 15))
                    camp_note = (
                        " ★ KAMPAGNEN-ZIEL ERREICHT — ENDLOS-MODUS AKTIV!"
                        if (rewards.get("campaign_victory") and self.state.language == "DE")
                        else (" ★ CAMPAIGN GOAL COMPLETE — ENDLESS MODE ACTIVE!" if rewards.get("campaign_victory") else "")
                    )
                    self._append_system_line(
                        f"AUTO-STORY: BELOHNUNG (+{salv} SALVAGE, -{relief}% STRESS, ARCHON {self.state.campaign_fragments}/{self.state.campaign_target_fragments}){camp_note}"
                        if self.state.language == "DE"
                        else f"AUTO-STORY: REWARD (+{salv} SALVAGE, -{relief}% STRESS, ARCHON {self.state.campaign_fragments}/{self.state.campaign_target_fragments}){camp_note}"
                    )
                else:
                    QTimer.singleShot(350, lambda r=rewards: self._show_episode_debrief(r))
            if sector_done and not self._auto_story_enabled:
                self._stop_auto_countdown()
                self.status_lbl.setText(
                    "★ EPISODE ABGESCHLOSSEN — STAR MAP ÖFFNEN ODER BEFEHL GEBEN"
                    if self.state.language == "DE"
                    else "★ EPISODE COMPLETE — OPEN STAR MAP OR ISSUE AN ORDER"
                )
            elif sector_done and self._auto_story_enabled:
                self._auto_countdown = self._auto_story_seconds
                self._auto_timer.start()
                self.status_lbl.setText(
                    f"EPISODE {self.state.episode} BEENDET — AUTOMATISCHER WARP-SPRUNG IN {self._auto_countdown}s"
                    if self.state.language == "DE"
                    else f"EPISODE {self.state.episode} COMPLETE — AUTO WARP JUMP IN {self._auto_countdown}s"
                )
            elif self._auto_story_enabled:
                self._auto_countdown = self._auto_story_seconds
                self._auto_timer.start()
                self.status_lbl.setText(
                    f"AUTO-STORY: NEXT SCENE IN {self._auto_countdown}s — CHOOSE [1-3] OR TYPE ORDER"
                )
            else:
                self.status_lbl.setText("BRIDGE READY // AWAITING ORDERS")
        self.radar_widget.set_telemetry(
            self.state.alert_level,
            self.state.effective_sensor_range(),
            is_decoding=self._is_decoding,
            is_speaking=False,
        )
        self._sync_viewscreen()

    def _show_episode_debrief(self, rewards: dict) -> None:
        if self._closing:
            return
        self._stop_auto_countdown()
        self.sound_engine.play_sfx("confirm_beep", 0.65)
        dlg = EpisodeDebriefDialog(self.state, rewards, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.action_choice == "STARMAP":
            self._on_open_starmap()

    def _stop_auto_countdown(self) -> None:
        if self._auto_timer.isActive():
            self._auto_timer.stop()
        self._auto_countdown = 0

    def _on_order_typing(self, text: str) -> None:
        if text.strip() and self._auto_timer.isActive():
            self._stop_auto_countdown()
            self.status_lbl.setText("AUTO-STORY PAUSED // TYPING CAPTAIN'S ORDER...")

    def _on_toggle_auto_story(self, checked: bool) -> None:
        self._auto_story_enabled = checked
        self.auto_story_btn.setText(self._auto_story_label(checked))
        self._style_auto_story_btn()
        if not checked:
            self._stop_auto_countdown()
            if not self._is_decoding and not self._is_speaking:
                self.status_lbl.setText("BRIDGE READY // MANUAL COMMAND MODE")
        elif not self._is_decoding and not self._is_speaking and not self.state.is_destroyed_or_stranded():
            self._auto_countdown = self._auto_story_seconds
            self._auto_timer.start()
            self.status_lbl.setText(
                f"AUTO-STORY: NEXT SCENE IN {self._auto_countdown}s — CHOOSE [1-3] OR TYPE ORDER"
            )

    def _on_auto_story_tick(self) -> None:
        if self._is_decoding or self._is_speaking or self.state.is_destroyed_or_stranded():
            self._stop_auto_countdown()
            return
        sector_done = self.state.is_episode_complete()
        self._auto_countdown -= 1
        if self._auto_countdown <= 0:
            self._stop_auto_countdown()
            if sector_done:
                self._start_next_ai_episode()
            else:
                self._dispatch_order("__AUTO_CONTINUE__", echo_captain=False)
        else:
            if sector_done:
                self.status_lbl.setText(
                    f"EPISODE {self.state.episode} BEENDET — NEUE KI-STORY IN {self._auto_countdown}s"
                    if self.state.language == "DE"
                    else f"EPISODE {self.state.episode} COMPLETE — NEXT AI STORY IN {self._auto_countdown}s"
                )
            else:
                self.status_lbl.setText(
                    f"AUTO-STORY: NEXT SCENE IN {self._auto_countdown}s — CHOOSE [1-3] OR TYPE ORDER"
                )

    def _start_next_ai_episode(self) -> None:
        if self._is_decoding:
            return
        self._is_decoding = True
        self._set_controls_enabled(False)
        self.decoding_banner.show()
        self.status_lbl.setText("GENERATING NEW AI EPISODE PREMISE...")
        self._episode_worker = _EpisodeWorker(self.llm_client, self.state)
        self._episode_worker.episode_ready.connect(self._on_next_episode_ready)
        self._episode_worker.start()

    def _on_next_episode_ready(self, sector_id: str, blueprint: dict) -> None:
        if self._closing:
            return
        self._is_decoding = False
        self.decoding_banner.hide()
        self._finale_announced = False
        self._pending_debrief_rewards = None
        self.starmap_btn.setText("STAR MAP")
        self.starmap_btn.setStyleSheet("padding: 4px 7px; font-size: 11px;")
        self.sound_engine.play_sfx("warp_jump", 0.65)
        self.viewscreen_widget.trigger_warp_jump()

        # Auto-Hangar maintenance in endless AUTO-STORY mode
        if self._auto_story_enabled:
            maint = self.state.auto_hangar_maintenance()
            if maint:
                self._append_system_line(
                    ("AUTO-HANGAR (ENGINEERING): " if self.state.language == "DE" else "AUTO-HANGAR (ENGINEERING): ")
                    + ", ".join(maint)
                )

        self.state.jump_to_sector(sector_id, resupply=True, blueprint=blueprint)
        self.sound_engine.adapt_music_to_alert(self.state.alert_level)
        self.llm_client.reset_conversation()
        self._refresh_telemetry_ui()
        self._save_autosave()
        ep_title = self.state.episode_title or f"EPISODE {self.state.episode:02d}"
        self._append_system_line(
            f"EPISODE {self.state.episode:02d} // {ep_title} ({self.state.sector}): {self.state.custom_story}"
        )
        recap_txt = self._build_episode_recap_text()
        if recap_txt:
            self._append_log_entry(recap_txt)
        act1_beat = self.state.current_act_beat()
        if act1_beat:
            self._append_log_entry(f"{self.state.current_act_title()} — {act1_beat}")
        self._dispatch_order("__INIT__", echo_captain=False)

    def _build_episode_recap_text(self) -> str:
        """Build a concise 'Previously on SUBSPACE...' recap from persistent MEMORY facts."""
        if not self.state.memory_facts:
            return ""
        de = self.state.language == "DE"
        highlights = "; ".join(self.state.memory_facts[-2:])
        if self.state.language == "DE":
            return f"Bisher bei SUBSPACE: {highlights}"
        if self.state.language == "PL":
            return f"Poprzednio w SUBSPACE: {highlights}"
        return f"Previously on SUBSPACE: {highlights}"

    def _play_episode_recap(self) -> None:
        """Have CORE-7 speak a short sci-fi series recap when resuming a saved mission."""
        recap = self._build_episode_recap_text()
        if not recap or self._is_decoding or self._is_speaking:
            return
        self._append_log_entry(recap)
        self._is_speaking = True
        self.stt_engine.set_tts_active(True)
        self.tts_pipeline.play_dialog([{"speaker": "AI", "text": recap}], self.state.language)

    def _on_skip_voice(self) -> None:
        self.tts_pipeline.skip_current()

    def _on_configure_voices(self) -> None:
        dlg = VoiceConfigDialog(
            self.tts_pipeline,
            language=self.state.language,
            config=self.config,
            parent=self,
        )
        dlg.exec()

    def _on_open_audio_settings(self) -> None:
        prev_ctx = self.llm_client.context_size
        prev_budget = self.llm_client.thinking_budget
        prev_lang = self.state.language
        dlg = AudioSettingsDialog(
            self.sound_engine,
            config=self.config,
            language=self.state.language,
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            gcfg = self.config.section("gameplay")
            scfg = self.config.section("stt")
            lcfg = self.config.section("llm")
            self._barge_in_enabled = bool(scfg.get("barge_in", False))
            self.stt_engine.set_barge_in(self._barge_in_enabled)
            self._auto_story_seconds = max(2, int(gcfg.get("auto_story_seconds", 6)))
            self.state.mature_mode = bool(gcfg.get("mature_mode", True))

            up_nl = str(gcfg.get("last_language", prev_lang)).upper()
            new_lang = "PL" if up_nl.startswith("PL") else ("EN" if up_nl.startswith("EN") else "DE")
            if new_lang != prev_lang:
                self.state.language = new_lang  # type: ignore[assignment]
                # Translate current sector label & crew archetype labels cleanly
                sec_entry = next((s for s in MISSION_SECTORS if s["id"] == self.state.sector_id), None)
                if sec_entry:
                    self.state.sector = sector_display_name(sec_entry, new_lang)
                from core.ship_state import CREW_ARCHETYPES
                arch_map = {str(a["id"]): a for a in CREW_ARCHETYPES}
                for prof in self.state.crew_profiles.values():
                    arch = arch_map.get(str(prof.get("archetype_id", "")))
                    if arch:
                        prof["character"] = str(arch["label_de"] if new_lang == "DE" else arch["label_en"])
                        prof["trait"] = str(arch["trait_de"] if new_lang == "DE" else arch["trait_en"])
                self.tts_pipeline.auto_assign_voices_for_crew(self.state.crew_profiles, language=new_lang)
                vcfg = self.config.section("voices")
                vcfg["assignments"] = self.tts_pipeline.get_role_voices()
                vcfg["dsp_profiles"] = self.tts_pipeline.get_role_dsp_profiles()
                self.config.save()
                self._apply_bridge_language()
                self._refresh_telemetry_ui()
                self._append_system_line(
                    "SPRACHE -> DEUTSCH (Kokoro-82M DE Stimmen & UI aktiv)"
                    if new_lang == "DE"
                    else (
                        "JĘZYK -> POLSKI (Głosy Piper PL HQ i interfejs PL aktywne)"
                        if new_lang == "PL"
                        else "LANGUAGE -> ENGLISH (Kokoro-82M EN voices & UI active)"
                    )
                )
            enabled = bool(gcfg.get("auto_story", True))
            self.auto_story_btn.blockSignals(True)
            self.auto_story_btn.setChecked(enabled)
            self.auto_story_btn.blockSignals(False)
            self._on_toggle_auto_story(enabled)

            new_url = str(lcfg.get("server_url", self.llm_client.base_url)).strip()
            url_changed = bool(new_url) and new_url.rstrip("/") != self.llm_client.base_url.rstrip("/")
            new_ctx = int(lcfg.get("context_size", 16384))
            new_budget = int(lcfg.get("thinking_budget", 512))
            self.llm_client.set_thinking_mode(str(lcfg.get("thinking_mode", "HYBRID")))
            self.llm_client.set_thinking_budget(new_budget)
            self.llm_client.set_history_turns(int(lcfg.get("history_turns", 7)))
            self.llm_client.set_context_size(new_ctx)
            self.llm_client.set_sampling_params(
                temperature=float(lcfg.get("temperature", 0.75)),
                top_p=float(lcfg.get("top_p", 0.92)),
                repeat_penalty=float(lcfg.get("repeat_penalty", 1.08)),
                repeat_last_n=int(lcfg.get("repeat_last_n", 256)),
                presence_penalty=float(lcfg.get("presence_penalty", 0.15)),
                frequency_penalty=float(lcfg.get("frequency_penalty", 0.05)),
            )
            if url_changed:
                self.llm_client.set_base_url(new_url)
            self._refresh_engine_status()

            if new_ctx != prev_ctx or new_budget != prev_budget:
                b_lbl = "MAX" if new_budget < 0 else f"{new_budget} tok"
                if self.llm_client._process is not None:
                    preferred = self.llm_client.resolve_model_path(lcfg.get("model_path"))
                    self._append_system_line(
                        f"AI ENGINE -> {new_ctx // 1024}K / Depth {b_lbl}: Starte lokalen llama-server neu..."
                        if self.state.language == "DE"
                        else f"AI ENGINE -> {new_ctx // 1024}K / Depth {b_lbl}: Restarting local llama-server..."
                    )
                    self._reconnect_worker = _ActivateLLMWorker(self.llm_client, preferred)
                    self._reconnect_worker.finished_ok.connect(self._on_reconnect_worker_done)
                    self._reconnect_worker.start()
                else:
                    self._append_system_line(
                        f"AI SETTINGS AKTUALISIERT: {new_ctx // 1024}K Context · Thinking: {self.llm_client.thinking_mode} ({b_lbl}) · History: {self.llm_client.history_turns} Züge"
                        if self.state.language == "DE"
                        else f"AI SETTINGS UPDATED: {new_ctx // 1024}K Context · Thinking: {self.llm_client.thinking_mode} ({b_lbl}) · History: {self.llm_client.history_turns} turns"
                    )

    def _on_open_hf_downloader(self) -> None:
        dlg = HFDownloaderDialog(
            self.llm_client,
            stt_engine=self.stt_engine,
            tts_pipeline=self.tts_pipeline,
            parent=self,
        )
        dlg.model_activated.connect(self._on_model_activated_from_dialog)
        dlg.exec()

    def _on_model_activated_from_dialog(self) -> None:
        if self.llm_client._active_model_path is not None:
            self.config.section("llm")["model_path"] = self.llm_client._active_model_path.name
            self.config.save()
        self._refresh_engine_status()
        self.config.section("stt")["whisper_model"] = self.stt_engine.selected_model
        self.config.save()
        self._refresh_engine_status()

    def _on_ptt_pressed(self, target: str = "CREW") -> None:
        if (
            self._is_decoding
            or self.stt_engine.is_recording
            or self.stt_engine.is_transcribing
        ):
            return
        if self.stt_engine.is_handsfree:
            self.handsfree_btn.setChecked(False)
            self._on_toggle_handsfree(False)
        self._stt_target = target
        self._stop_auto_countdown()
        self.sound_engine.play_sfx("radio_click", 0.55)
        if self.stt_engine.start_recording():
            active_btn = self.com_ai_btn if target == "AI_COM" else self.mic_btn
            active_btn.setText("● REC...")
            active_btn.setStyleSheet(
                "padding: 2px 4px; font-size: 10px; background-color: #4A101B; border-color: #FF3B5C; color: #FF3B5C;"
                if target == "CREW"
                else "padding: 2px 4px; font-size: 10px; background-color: #0E3342; border-color: #00E5FF; color: #00E5FF;"
            )

    def _on_ptt_released(self) -> None:
        if not self.stt_engine.is_recording:
            return
        self.sound_engine.play_sfx("radio_click", 0.55)
        self.mic_btn.setText("DECODING..." if self._stt_target == "CREW" else self._voice_crew_label())
        self.com_ai_btn.setText(
            "DECODING..." if self._stt_target == "AI_COM" else self._voice_intercom_label()
        )
        self.mic_btn.setStyleSheet("padding: 2px 4px; font-size: 10px;")
        self.com_ai_btn.setStyleSheet("padding: 2px 4px; font-size: 10px;")
        self.mic_btn.setEnabled(False)
        self.com_ai_btn.setEnabled(False)
        self.stt_engine.stop_and_transcribe(self.state.language)

    def _on_stt_status(self, msg: str) -> None:
        self.status_lbl.setText(msg)

    def _on_stt_ready(self, text: str) -> None:
        self.mic_btn.setEnabled(not self._is_decoding)
        self.com_ai_btn.setEnabled(not self._is_decoding)
        self.mic_btn.setText(self._voice_crew_label())
        self.mic_btn.setStyleSheet("padding: 2px 4px; font-size: 10px;")
        self._sync_intercom_tooltip()
        if text:
            self.sound_engine.play_sfx("confirm_beep", 0.55)
            low = text.strip().lower()
            wake_ai = self.stt_engine.is_handsfree and any(
                low.startswith(p) for p in ("computer", "schiffscomputer", "komputer", "ki ", "ai ")
            )
            if self._stt_target == "AI_COM":
                sel_role = str(self.intercom_target_combo.currentData() or "AI")
                self._dispatch_ai_query(text, target_role=sel_role)
            elif wake_ai:
                self._dispatch_ai_query(text, target_role="AI")
            else:
                self._dispatch_order(text, echo_captain=True)
        else:
            self.status_lbl.setText("WHISPER: NO SPEECH DETECTED")

    def _on_stt_failed(self, err: str) -> None:
        self.mic_btn.setEnabled(not self._is_decoding)
        self.com_ai_btn.setEnabled(not self._is_decoding)
        self.mic_btn.setText(self._voice_crew_label())
        self.mic_btn.setStyleSheet("padding: 2px 4px; font-size: 10px;")
        self._sync_intercom_tooltip()
        self.status_lbl.setText(f"WHISPER ERROR: {err}")

    def _on_ask_ai_text(self) -> None:
        question = self.order_input.text().strip()
        if not question or self._is_decoding:
            return
        self.order_input.clear()
        self.sound_engine.play_sfx("confirm_beep", 0.50)
        mention_role, clean_msg = self._parse_intercom_mention(question)
        if mention_role is not None and clean_msg:
            idx = self.intercom_target_combo.findData(mention_role)
            if idx >= 0:
                self.intercom_target_combo.setCurrentIndex(idx)
            self._dispatch_ai_query(clean_msg, target_role=mention_role)
        else:
            sel_role = str(self.intercom_target_combo.currentData() or "AI")
            self._dispatch_ai_query(question, target_role=sel_role)

    def _try_execute_bridge_command(self, question: str) -> str | None:
        """Intercept direct voice/text bridge UI commands for instant local execution by CORE-7."""
        q = question.lower().strip()
        de = self.state.language == "DE"
        # Power routing
        if any(k in q for k in ("energie auf schilde", "schilde auf max", "shields max", "power to shields", "voller schild")):
            self._on_set_power_routing(60, 20, 20)
            return "Bestätigt. Reaktorleistung auf Schilde umgeleitet (60%)." if de else "Confirmed. Reactor power diverted to Shields (60%)."
        if any(k in q for k in ("energie auf sensoren", "sensoren auf max", "sensors max", "power to sensors")):
            self._on_set_power_routing(20, 60, 20)
            return "Bestätigt. Energie auf Langstrecken-Sensoren umgeleitet (60%)." if de else "Confirmed. Power diverted to Long-Range Sensors (60%)."
        if any(k in q for k in ("energie auf antrieb", "antrieb auf max", "engines max", "power to engines", "voller schub")):
            self._on_set_power_routing(20, 20, 60)
            return "Bestätigt. Energie auf Impuls- und Warp-Antrieb umgeleitet (60%)." if de else "Confirmed. Power diverted to Engines (60%)."
        if any(k in q for k in ("energie ausbalanc", "standard energie", "balance power", "balanced power")):
            self._on_set_power_routing(34, 33, 33)
            return "Bestätigt. Energieverteilung wieder ausbalanciert." if de else "Confirmed. Power distribution balanced."
        # Crew tactical abilities
        if "overdrive" in q or "reaktorschub" in q:
            self._on_use_crew_ability("OVERDRIVE")
            return "Bestätigt. Engineering-Overdrive eingeleitet." if de else "Confirmed. Engineering Overdrive engaged."
        if any(k in q for k in ("ausweichmanöver", "evasive", "ausweichkurs")):
            self._on_use_crew_ability("EVASIVE")
            return "Bestätigt. Sofortiges Ausweichmanöver eingeleitet." if de else "Confirmed. Evasive burn maneuver initiated."
        if "tachyon" in q and any(k in q for k in ("sweep", "scan", "impuls", "aktiv", "start")):
            self._on_use_crew_ability("TACHYON")
            return "Bestätigt. Tachyon-Sweep abgeschlossen." if de else "Confirmed. Tachyon Sweep complete."
        # Silent running / Stealth
        if any(k in q for k in ("tarnmodus", "schleichfahrt", "silent running", "stealth")):
            turn_off = any(k in q for k in ("aus", "deaktiv", "beend", "off", "disengage", "stop"))
            turn_on = any(k in q for k in ("ein", "an", "aktiv", "start", "on", "engage"))
            force = False if turn_off else (True if turn_on else None)
            _, msg = self.state.toggle_silent_running(force_state=force)
            self._sync_stealth_ui(msg)
            return msg
        # Torpedo launch
        if "torpedo" in q and any(k in q for k in ("feuer", "abschieß", "abfeuer", "fire", "launch", "start")):
            self._on_fire_torpedo()
            return "Quantentorpedo gestartet!" if de else "Quantum torpedo launched!"
        # HUD Theme switch
        if "hud" in q or "theme" in q or "farbschema" in q:
            if any(k in q for k in ("rot", "red")):
                self._apply_hud_theme("RED")
                return "Bestätigt. Brücken-HUD auf Tactical Red umgeschaltet." if de else "Confirmed. Bridge HUD switched to Tactical Red."
            if any(k in q for k in ("amber", "gelb", "orange", "nostromo")):
                self._apply_hud_theme("AMBER")
                return "Bestätigt. Brücken-HUD auf Nostromo Amber umgeschaltet." if de else "Confirmed. Bridge HUD switched to Nostromo Amber."
            if any(k in q for k in ("cyan", "blau", "blue", "standard", "lcars")):
                self._apply_hud_theme("CYAN")
                return "Bestätigt. Brücken-HUD auf LCARS Cyan umgeschaltet." if de else "Confirmed. Bridge HUD switched to LCARS Cyan."
        return None

    def _dispatch_ai_query(self, question: str, target_role: str | None = None) -> None:
        if self._is_decoding:
            return
        if self._ai_com_worker is not None and self._ai_com_worker.isRunning():
            return
        self._stop_auto_countdown()
        de = self.state.language == "DE"
        pl = self.state.language == "PL"
        role_k = str(target_role or self.intercom_target_combo.currentData() or "AI").upper().strip()
        if role_k not in ("AI", "ENGINEERING", "NAV"):
            role_k = "AI"
        self._last_intercom_role = role_k
        self._intercom_streamed_count = 0
        off_name = self.state.crew_names.get(role_k, role_k)

        if role_k == "AI":
            to_lbl = (
                f"CAPTAIN -> {off_name} (AI)"
                if off_name
                else ("CAPTAIN -> SCHIFFSCOMPUTER" if de else ("CAPTAIN -> KOMPUTER" if pl else "CAPTAIN -> SHIP COMPUTER"))
            )
        else:
            to_lbl = f"CAPTAIN -> {off_name} ({role_k})"
        self._append_dialog_html(to_lbl, question)

        # Direct live bridge system commands only apply when addressing Ship Computer (AI)
        if role_k == "AI":
            direct_reply = self._try_execute_bridge_command(question)
            if direct_reply is not None:
                self.sound_engine.play_sfx("confirm_beep", 0.55)
                self.status_lbl.setText(
                    "SCHIFFSCOMPUTER (AI): SYSTEMBEFEHL AUSGEFÜHRT"
                    if de
                    else ("KOMPUTER (AI): KOMENDA WYKONANA" if pl else "SHIP COMPUTER (AI): SYSTEM COMMAND EXECUTED")
                )
                self._is_speaking = True
                self.stt_engine.set_tts_active(True)
                self.tts_pipeline.play_dialog([{"speaker": "AI", "text": direct_reply}], self.state.language)
                return

        self.status_lbl.setText(
            f"INTERCOM ({off_name}): VERARBEITE ANFRAGE..."
            if de
            else (f"INTERKOM ({off_name}): PRZETWARZANIE..." if pl else f"INTERCOM ({off_name}): PROCESSING...")
        )
        self.ask_ai_text_btn.setEnabled(False)
        self.com_ai_btn.setEnabled(False)
        self.intercom_target_combo.setEnabled(False)

        self._ai_com_worker = _AIComWorker(self.llm_client, self.state, question, target_role=role_k)
        self._ai_com_worker.sentence_ready.connect(self._on_intercom_sentence_ready)
        self._ai_com_worker.answer_ready.connect(self._on_ai_answer_ready)
        self._ai_com_worker.answer_failed.connect(self._on_ai_answer_failed)
        self._ai_com_worker.start()

    def _on_intercom_sentence_ready(self, speaker: str, text: str) -> None:
        if self._closing or not text.strip():
            return
        if self._intercom_streamed_count == 0:
            self._intercom_streamed_count = 1
            self._is_speaking = True
            self.stt_engine.set_tts_active(True)
            off_name = self.state.crew_names.get(speaker.upper(), speaker.upper())
            self.status_lbl.setText(f"INTERCOM ({off_name}) // LIVE STREAM...")
            self.tts_pipeline.start_streaming_session()
        else:
            self._intercom_streamed_count += 1
        self.tts_pipeline.enqueue_stream_line(speaker, text, self.state.language)

    def _on_ai_answer_ready(self, payload: dict) -> None:
        self.ask_ai_text_btn.setEnabled(not self._is_decoding)
        self.com_ai_btn.setEnabled(not self._is_decoding)
        self.intercom_target_combo.setEnabled(not self._is_decoding)
        self._refresh_engine_status()
        speaker = str(payload.get("speaker") or self._last_intercom_role or "AI").upper().strip()
        if speaker not in ("AI", "ENGINEERING", "NAV"):
            speaker = "AI"
        answer = str(payload.get("answer", "")).strip()
        delta = payload.get("state_delta") or {}
        log_summary = str(payload.get("log_summary", "")).strip()

        if speaker == "AI":
            dh = int(delta.get("hull", 0) or 0)
            de_val = int(delta.get("energy", 0) or 0)
            df = int(delta.get("fuel", 0) or 0)
            new_alert = str(delta.get("alert_level", self.state.alert_level)).upper()
            if new_alert not in ("GREEN", "YELLOW", "RED"):
                new_alert = self.state.alert_level
            has_change = dh != 0 or de_val != 0 or df != 0 or new_alert != self.state.alert_level
            if has_change:
                prev_alert = self.state.alert_level
                self.state.hull = max(0, min(self.state.max_hull, self.state.hull + dh))
                self.state.energy = max(0, min(100, self.state.energy + de_val))
                self.state.fuel = max(0, min(100, self.state.fuel + df))
                self.state.alert_level = new_alert  # type: ignore[assignment]
                if log_summary:
                    self._append_log_entry(f"[AI] {log_summary}")
                if self.state.alert_level == "RED" and prev_alert != "RED":
                    self.sound_engine.play_sfx("alert_klaxon", 0.55)

        self._refresh_telemetry_ui()
        off_name = self.state.crew_names.get(speaker, speaker)
        self.status_lbl.setText(
            f"INTERCOM ({off_name}): ANTWORTET..."
            if self.state.language == "DE"
            else (f"INTERKOM ({off_name}): ODPOWIADA..." if self.state.language == "PL" else f"INTERCOM ({off_name}): RESPONDING...")
        )
        self._refresh_engine_status()

        if self._intercom_streamed_count > 0:
            self.tts_pipeline.finish_streaming_session()
            self._intercom_streamed_count = 0
        elif answer:
            self._is_speaking = True
            self.stt_engine.set_tts_active(True)
            self.tts_pipeline.play_dialog([{"speaker": speaker, "text": answer}], self.state.language)

    def _on_set_power_routing(self, shields: int, sensors: int, engines: int) -> None:
        self.state.set_power_routing(shields, sensors, engines)
        self.sound_engine.play_sfx("confirm_beep", 0.45)
        self._refresh_telemetry_ui()
        self.status_lbl.setText(
            f"POWER ROUTED: SHD {self.state.power_shields}% | SNS {self.state.power_sensors}% | ENG {self.state.power_engines}%"
        )

    def _on_radar_contact_clicked(self, contact_label: str) -> None:
        if self._is_decoding:
            return
        self.state.locked_target = contact_label
        self.radar_widget.set_locked_target(contact_label)
        self._refresh_telemetry_ui()
        self.sound_engine.play_sfx("sonar_ping", 0.50)
        self.status_lbl.setText(
            f"ZIELERFASSUNG (LOCK): {contact_label} — BEREIT FÜR HAIL TARGET / AWAY TEAM / PHASER (RECHTSKLICK)"
            if self.state.language == "DE"
            else f"TARGET LOCKED: {contact_label} — READY FOR HAIL TARGET / AWAY TEAM / PHASER (RIGHT-CLICK)"
        )

    def _announce_crew_levelup(self, leveled_up: bool, new_level: int) -> None:
        if not leveled_up:
            return
        self.sound_engine.play_sfx("confirm_beep", 0.70)
        cd = self.state.ability_cooldown_turns()
        self._append_system_line(
            f"★ CREW BEFÖRDERT -> {self.state.crew_rank_title()}! Cooldowns auf {cd} Züge verkürzt & stärkere Spezialfähigkeiten!"
            if self.state.language == "DE"
            else f"★ CREW PROMOTED -> {self.state.crew_rank_title()}! Ability cooldowns reduced to {cd} turns & boosted effects!"
        )

    def _sync_stealth_ui(self, msg: str) -> None:
        if hasattr(self, "stealth_btn"):
            self.stealth_btn.blockSignals(True)
            self.stealth_btn.setChecked(self.state.silent_running)
            self.stealth_btn.blockSignals(False)
        self.sound_engine.play_sfx("thruster_burn" if self.state.silent_running else "confirm_beep", 0.50)
        self.sound_engine.adapt_music_to_alert(self.state.alert_level)
        self._append_system_line(msg)
        self._refresh_telemetry_ui()

    def _on_toggle_silent_running(self) -> None:
        if self._is_decoding or self.state.is_destroyed_or_stranded():
            return
        _, msg = self.state.toggle_silent_running()
        self._sync_stealth_ui(msg)

    def _trigger_enemy_return_fire_if_any(self, provoked_target: str = "") -> bool:
        """Process hostile enemy return fire with Viewscreen disruptor FX & Power Routing mitigation."""
        rf = self.state.process_enemy_return_fire(provoked_target=provoked_target)
        if rf is None:
            return False
        attacker = str(rf.get("attacker", "Hostile"))
        dodged = bool(rf.get("dodged", False))
        self.viewscreen_widget.trigger_enemy_fire(attacker, dodged=dodged)
        self.sound_engine.play_sfx("enemy_fire", 0.66)
        if rf.get("hit"):
            self.radar_widget.trigger_hit_flash()
            self.sound_engine.play_sfx(
                "shield_hit" if int(rf.get("shield_absorbed", 0)) > 0 else "hull_breach",
                0.62,
            )
        elif dodged:
            self.sound_engine.play_sfx("thruster_burn", 0.50)
        summary = str(rf.get("summary", ""))
        if summary:
            self._append_system_line(summary)
            self._append_log_entry(summary)
        self._refresh_telemetry_ui()
        return True

    def _on_fire_torpedo(self) -> None:
        if self._is_decoding or self.state.is_destroyed_or_stranded():
            return
        target = self.state.locked_target
        res = self.state.fire_weapon_at_target(target, weapon="TORPEDO")
        if not res.get("ok"):
            reason = str(res.get("reason", "Torpedo unavailable."))
            self.status_lbl.setText(reason)
            self._append_system_line(reason)
            return
        tgt_name = str(res["target"])
        destroyed = bool(res["destroyed"])
        self.viewscreen_widget.trigger_torpedo_impact(tgt_name, destroyed=destroyed)
        self.sound_engine.play_sfx("explosion" if destroyed else "laser", 0.72)
        self._append_system_line(str(res["summary"]))
        if destroyed:
            self.state.add_memory_fact(str(res["summary"]))
        else:
            self._trigger_enemy_return_fire_if_any(provoked_target=tgt_name)
        self._announce_crew_levelup(bool(res.get("leveled_up")), int(res.get("new_level", 1)))
        self._refresh_telemetry_ui()
        if self.state.is_destroyed_or_stranded():
            return
        order = (
            (
                f"Quantentorpedo hat '{tgt_name}' vollständig zerstört! Trümmerfeld scannen."
                if self.state.language == "DE"
                else f"Quantum torpedo completely destroyed '{tgt_name}'! Scan debris field."
            )
            if destroyed
            else (
                f"Quantentorpedo trifft '{tgt_name}' (Schilde {res['shield']}, Hülle {res['hp']})!"
                if self.state.language == "DE"
                else f"Quantum torpedo impacts '{tgt_name}' (Shields {res['shield']}, Hull {res['hp']})!"
            )
        )
        self._dispatch_order(order, echo_captain=True)

    def _on_hack_target(self) -> None:
        if self._is_decoding or self.state.is_destroyed_or_stranded():
            return
        if self.state.silent_running:
            msg = (
                "Aktiver Cyber-Breach im SILENT RUNNING gesperrt — Tarnmodus zuerst deaktivieren!"
                if self.state.language == "DE"
                else "Active Cyber-Breach locked in SILENT RUNNING — disengage stealth first!"
            )
            self.status_lbl.setText(msg)
            self._append_system_line(msg)
            return
        target = self.state.locked_target or (
            str(self.state.radar_contacts[0].get("label", self.state.sector))
            if self.state.radar_contacts
            else self.state.sector
        )
        self._stop_auto_countdown()
        dlg = HackTargetDialog(target, language=self.state.language, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            res = self.state.hack_target_shields(target)
            self.sound_engine.play_sfx("confirm_beep", 0.68)
            self.viewscreen_widget.trigger_weapons_flash()
            self._append_system_line(str(res["summary"]))
            self.state.add_memory_fact(str(res["summary"]))
            self._announce_crew_levelup(bool(res.get("leveled_up")), int(res.get("new_level", 1)))
            self._refresh_telemetry_ui()
            self._save_autosave()
        else:
            self.sound_engine.play_sfx("alert_klaxon", 0.45)
            self._append_system_line(
                f"CYBER-BREACH ABGEBROCHEN — Firewall von '{target}' hat unseren Trace blockiert."
                if self.state.language == "DE"
                else f"CYBER-BREACH ABORTED — Firewall on '{target}' blocked our intrusion trace."
            )

    def _on_viewscreen_contact_action(self, contact_label: str, kind: str) -> None:
        if self._is_decoding or self.state.is_destroyed_or_stranded():
            return
        self.state.locked_target = contact_label
        self.radar_widget.set_locked_target(contact_label)
        self._refresh_telemetry_ui()
        if kind in ("POD", "BEACON"):
            self.sound_engine.play_sfx("thruster_burn", 0.60)
            self.state.salvage += 8
            self._refresh_telemetry_ui()
            order = (
                f"Traktorstrahl auf '{contact_label}' aktivieren und Objekt in den Frachtraum ziehen (+8 Salvage)"
                if self.state.language == "DE"
                else f"Engage tractor beam on '{contact_label}' and haul object into cargo bay (+8 Salvage)"
            )
        else:
            res = self.state.fire_weapon_at_target(contact_label, weapon="PHASER")
            if not res.get("ok"):
                reason = str(res.get("reason", "Weapons offline."))
                self.status_lbl.setText(reason)
                self._append_system_line(reason)
                return
            destroyed = bool(res["destroyed"])
            if destroyed:
                self.viewscreen_widget.trigger_torpedo_impact(contact_label, destroyed=True)
                self.sound_engine.play_sfx("explosion", 0.72)
                self.state.add_memory_fact(str(res["summary"]))
            else:
                self.sound_engine.play_sfx("laser", 0.68)
                self._trigger_enemy_return_fire_if_any(provoked_target=contact_label)
            self._append_system_line(str(res["summary"]))
            self._announce_crew_levelup(bool(res.get("leveled_up")), int(res.get("new_level", 1)))
            self._refresh_telemetry_ui()
            if self.state.is_destroyed_or_stranded():
                return
            order = (
                (
                    f"Phaser-Salve hat '{contact_label}' zerstört!"
                    if self.state.language == "DE"
                    else f"Phaser volley destroyed '{contact_label}'!"
                )
                if destroyed
                else (
                    f"Phaser-Bänke gezielt auf '{contact_label}' abfeuern (Schilde {res['shield']}, Hülle {res['hp']})!"
                    if self.state.language == "DE"
                    else f"Fire targeted phaser banks at '{contact_label}' (Shields {res['shield']}, Hull {res['hp']})!"
                )
            )
        self._dispatch_order(order, echo_captain=True)

    def _on_use_crew_ability(self, ability_id: str) -> None:
        if self._is_decoding or self.state.is_destroyed_or_stranded():
            return
        ok, msg = self.state.use_crew_ability(ability_id)
        if not ok:
            self.status_lbl.setText(msg)
            self.sound_engine.play_sfx("radio_click", 0.35)
            return
        aid = ability_id.upper()
        if aid == "OVERDRIVE":
            self.sound_engine.play_sfx("warp_jump", 0.60)
        elif aid == "EVASIVE":
            self.sound_engine.play_sfx("thruster_burn", 0.65)
            self._cancel_crisis(averted=True)
            self.viewscreen_widget.trigger_warp_jump()
        else:
            self.sound_engine.play_sfx("sonar_ping", 0.62)
            self.viewscreen_widget.trigger_weapons_flash()
        self._append_system_line(msg)
        self._refresh_telemetry_ui()
        self._save_autosave()

    def _on_send_away_team(self) -> None:
        if self._is_decoding or self.state.is_destroyed_or_stranded():
            return
        target = self.state.locked_target or (
            str(self.state.radar_contacts[0].get("label", "Unbekannte Struktur"))
            if self.state.radar_contacts
            else self.state.sector
        )
        res = self.state.execute_away_team(target)
        if not res.get("ok"):
            reason = str(res.get("reason", "Away Team unavailable."))
            self.status_lbl.setText(reason)
            self._append_system_line(reason)
            return

        outcome = str(res.get("outcome", "CACHE"))
        summary = str(res.get("summary", ""))
        xp_gain = 10 if outcome == "AMBUSH" else 15
        leveled, new_lvl = self.state.award_crew_xp(xp_gain)
        self._append_system_line(f"{summary} (+{xp_gain} XP)")
        self.state.add_memory_fact(summary)
        self._announce_crew_levelup(leveled, new_lvl)

        if outcome == "AMBUSH":
            self.sound_engine.play_sfx("hull_breach", 0.70)
            self.radar_widget.trigger_hit_flash()
            self.viewscreen_widget.trigger_hit()
            self.sound_engine.adapt_music_to_alert(self.state.alert_level)
            order = (
                f"NOTFALL! Außenteam bei '{target}' geriet im Raumanzug unter Beschuss — sofortige Notfall-Evakuierung einleiten!"
                if self.state.language == "DE"
                else f"EMERGENCY! EVA Away Team at '{target}' came under hostile fire — execute emergency extraction immediately!"
            )
        elif outcome == "ARTIFACT":
            self.sound_engine.play_sfx("confirm_beep", 0.65)
            aname = str(res.get("artifact_name", "Alien-Artefakt"))
            order = (
                f"Außenteam im Raumanzug meldet Fund des Alien-Artefakts '{aname}' bei '{target}' und kehrt zum Hangar zurück"
                if self.state.language == "DE"
                else f"EVA Away Team in spacesuits reports recovery of alien artifact '{aname}' at '{target}' and returns to hangar"
            )
        else:
            self.sound_engine.play_sfx("radio_click", 0.60)
            order = (
                f"Außenteam im Raumanzug hat bei '{target}' einen Datenkern und Bergungsgut gesichert und funkt zur Brücke"
                if self.state.language == "DE"
                else f"EVA Away Team in spacesuits secured a data core and salvage cache at '{target}' and hails the bridge"
            )
        self._refresh_telemetry_ui()
        self._dispatch_order(order, echo_captain=True)

    def _on_activate_artifact(self) -> None:
        if self._is_decoding or self.state.is_destroyed_or_stranded():
            return
        ok, msg = self.state.activate_artifact()
        if not ok:
            self._append_system_line(msg)
            return
        self.sound_engine.play_sfx("warp_jump", 0.65)
        self.viewscreen_widget.trigger_weapons_flash()
        self._cancel_crisis(averted=True)
        self._append_system_line(msg)
        self._refresh_telemetry_ui()

    def _on_cycle_hud_theme(self) -> None:
        themes = ("CYAN", "AMBER", "RED")
        cur = getattr(self, "_hud_theme", "CYAN").upper()
        nxt = themes[(themes.index(cur) + 1) % len(themes)] if cur in themes else "AMBER"
        self._apply_hud_theme(nxt)
        self.sound_engine.play_sfx("confirm_beep", 0.45)

    def _apply_hud_theme(self, theme: str) -> None:
        self._hud_theme = theme.upper()
        if hasattr(self, "theme_btn"):
            self.theme_btn.setText(f"HUD: {self._hud_theme}")
        self.config.section("gameplay")["hud_theme"] = self._hud_theme
        self.config.save()
        if self._hud_theme == "AMBER":
            self.setStyleSheet(
                "QLabel#SectionHeader { color: #FFB000; } "
                "QLabel#HeaderTitle { color: #FFB000; } "
                "QFrame#PanelCard { border-color: #3D2B08; } "
                "QPushButton { border-color: #4D360A; color: #FFE0A3; } "
                "QPushButton:hover { border-color: #FFB000; color: #FFB000; }"
            )
        elif self._hud_theme == "RED":
            self.setStyleSheet(
                "QLabel#SectionHeader { color: #FF3B5C; } "
                "QLabel#HeaderTitle { color: #FF3B5C; } "
                "QFrame#PanelCard { border-color: #4A121E; } "
                "QPushButton { border-color: #5C1625; color: #FFD2DA; } "
                "QPushButton:hover { border-color: #FF3B5C; color: #FF3B5C; }"
            )
        else:
            self.setStyleSheet("")

    def _on_hail_target(self) -> None:
        if self._is_decoding or self.state.is_destroyed_or_stranded():
            return
        target = self.state.locked_target or (
            str(self.state.radar_contacts[0].get("label", "Unbekannter Kontakt"))
            if self.state.radar_contacts
            else "Offener Subraum-Kanal"
        )
        self.sound_engine.play_sfx("radio_click", 0.55)
        order = (
            f"Subraum-Funkkanal an Ziel '{target}' öffnen und Identität anfordern"
            if self.state.language == "DE"
            else f"Open subspace hailing frequency to target '{target}' and request identification"
        )
        self._dispatch_order(order, echo_captain=True)

    def _on_open_signal_tuner(self) -> None:
        if self._is_decoding or self.state.is_destroyed_or_stranded():
            return
        target = self.state.locked_target or self.state.sector
        self._stop_auto_countdown()
        dlg = SignalTuningDialog(target, language=self.state.language, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.sound_engine.play_sfx("confirm_beep", 0.65)
            self.state.salvage += 12
            self.state.energy = min(100, self.state.energy + 8)
            self.state.signals_decoded += 1
            self.state.reputation["SCIENCE"] = self.state.reputation.get("SCIENCE", 0) + 1
            self.state.advance_mission_progress(amount=18)
            leveled, new_lvl = self.state.award_crew_xp(20)
            clue = (
                f"Subraum-Signal '{target}' mit {dlg.match_pct}% Resonanz dekodiert."
                if self.state.language == "DE"
                else f"Decoded subspace signal '{target}' at {dlg.match_pct}% resonance."
            )
            self.state.add_memory_fact(clue)
            self._append_system_line(clue + " (+12 SALVAGE, +8% ENERGY, +18% PROGRESS, +1 SCIENCE, +20 XP)")
            self._announce_crew_levelup(leveled, new_lvl)
            self._refresh_telemetry_ui()
            self._save_autosave()

    def _on_repair_subsystem(self, key: str) -> None:
        if self._is_decoding or self.state.is_destroyed_or_stranded():
            return
        ok, status = self.state.repair_subsystem(key)
        if not ok:
            if status == "NOMINAL":
                self.sound_engine.play_sfx("confirm_beep", 0.35)
                self.status_lbl.setText(
                    f"DIAGNOSE // SUBSYSTEM {key}: NOMINAL (100% — BEI SCHADEN FÜR NOTFALLREPARATUR KLICKEN)"
                    if self.state.language == "DE"
                    else f"DIAGNOSTIC // SUBSYSTEM {key}: NOMINAL (100% — CLICK WHEN DAMAGED FOR FIELD REPAIR)"
                )
            else:
                self._append_system_line(
                    f"NOTFALLREPARATUR {key} FEHLGESCHLAGEN: ZU WENIG SALVAGE/ENERGIE."
                    if self.state.language == "DE"
                    else f"EMERGENCY REPAIR {key} FAILED: INSUFFICIENT SALVAGE/ENERGY."
                )
            return
        self.sound_engine.play_sfx("confirm_beep", 0.60)
        self._append_system_line(
            f"FELDREPARATUR {key} -> STATUS: {status}"
            if self.state.language == "DE"
            else f"FIELD REPAIR {key} -> STATUS: {status}"
        )
        self._refresh_telemetry_ui()

    def _on_toggle_handsfree(self, checked: bool) -> None:
        if checked:
            if self.stt_engine.is_recording:
                self.handsfree_btn.setChecked(False)
                return
            ok = self.stt_engine.start_handsfree(
                language=self.state.language, barge_in=self._barge_in_enabled
            )
            if ok:
                self.handsfree_btn.setText(self._handsfree_label(True))
                self.handsfree_btn.setStyleSheet(
                    "padding: 2px 4px; font-size: 10px; background-color: #0E3342; border-color: #39FF88; color: #39FF88;"
                )
            else:
                self.handsfree_btn.setChecked(False)
        else:
            self.stt_engine.stop_handsfree()
            self.handsfree_btn.setText(self._handsfree_label(False))
            self.handsfree_btn.setStyleSheet("padding: 2px 4px; font-size: 10px;")
            self.status_lbl.setText("BRIDGE READY // AWAITING ORDERS")

    def _on_barge_in(self) -> None:
        if self._is_speaking:
            self.tts_pipeline.stop_all()
            self._is_speaking = False
            self.stt_engine.set_tts_active(False)
            self.status_lbl.setText("BARGE-IN: SPEAK COMMAND...")

    def _on_open_blackbox_report(self) -> None:
        dlg = BlackboxReportDialog(self.state, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            if dlg.action_choice == "EXPORT":
                self._on_export_logbook()
            elif dlg.action_choice == "EXPORT_PDF":
                self._on_export_pdf_dossier()
            elif dlg.action_choice == "NEW":
                self._on_new_mission()

    def _on_play_captains_log(self) -> None:
        if self._is_decoding or self._is_speaking:
            return
        log_text = self.llm_client.generate_captains_log(self.state)
        self.sound_engine.play_sfx("confirm_beep", 0.45)
        self._is_speaking = True
        self.tts_pipeline.play_dialog([{"speaker": "AI", "text": log_text}], self.state.language)

    def _start_crisis(self, seconds: int = 15) -> None:
        self._crisis_seconds = max(5, seconds)
        self.crisis_banner.setText(
            f"⚠ KRISE: AKUTE GEFAHR — GEGENMASSNAHME IN {self._crisis_seconds}s!"
            if self.state.language == "DE"
            else f"⚠ CRISIS ALERT: IMMEDIATE ACTION REQUIRED IN {self._crisis_seconds}s!"
        )
        self.crisis_banner.show()
        self._crisis_timer.start()

    def _cancel_crisis(self, averted: bool = False) -> None:
        was_active = self._crisis_timer.isActive()
        if was_active:
            self._crisis_timer.stop()
        self._crisis_seconds = 0
        self.crisis_banner.hide()
        if was_active and averted:
            self.state.crises_averted += 1
            leveled, new_lvl = self.state.award_crew_xp(15)
            self._append_system_line(
                "KRISE ABGEWENDET — GEGENMASSNAHME RECHTZEITIG EINGELEITET (+15 XP)."
                if self.state.language == "DE"
                else "CRISIS AVERTED — COUNTERMEASURE EXECUTED IN TIME (+15 XP)."
            )
            self._announce_crew_levelup(leveled, new_lvl)

    def _on_crisis_tick(self) -> None:
        if self.state.is_destroyed_or_stranded():
            self._cancel_crisis(averted=False)
            return
        # Pause countdown while crew is still speaking or LLM is decoding
        if self._is_speaking or self._is_decoding:
            return
        self._crisis_seconds -= 1
        if self._crisis_seconds <= 0:
            self._cancel_crisis(averted=False)
            self.sound_engine.play_sfx("explosion", 0.75)
            self.radar_widget.trigger_hit_flash()
            self.viewscreen_widget.trigger_hit()
            self.state.apply_delta(
                {"hull": -12, "energy": -4, "fuel": 0, "alert_level": "RED"},
                "Kritischer Treffer durch verzögerte Reaktion!"
                if self.state.language == "DE"
                else "Critical impact due to delayed response!",
            )
            self._refresh_telemetry_ui()
            self._append_system_line(
                "KRISEN-EINSCHLAG! -12 HÜLLE DURCH VERZÖGERTE REAKTION!"
                if self.state.language == "DE"
                else "CRISIS IMPACT! -12 HULL FROM DELAYED RESPONSE!"
            )
        else:
            if self._crisis_seconds <= 5:
                self.sound_engine.play_sfx("confirm_beep", 0.35)
            self.crisis_banner.setText(
                f"⚠ KRISE: AKUTE GEFAHR — GEGENMASSNAHME IN {self._crisis_seconds}s!"
                if self.state.language == "DE"
                else f"⚠ CRISIS ALERT: IMMEDIATE ACTION REQUIRED IN {self._crisis_seconds}s!"
            )

    def _on_open_starmap(self) -> None:
        dlg = StarMapDialog(self.state, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.selected_sector_id:
            self._stop_auto_countdown()
            self.tts_pipeline.stop_all()
            self._finale_announced = False
            self._pending_debrief_rewards = None
            self.starmap_btn.setText("STAR MAP")
            self.starmap_btn.setStyleSheet("padding: 4px 7px; font-size: 11px;")
            self.sound_engine.play_sfx("warp_jump", 0.70)
            self.viewscreen_widget.trigger_warp_jump()
            self.state.jump_to_sector(
                dlg.selected_sector_id,
                resupply=dlg.resupply_checked,
                fuel_cost=dlg.selected_fuel_cost,
            )
            self.sound_engine.adapt_music_to_alert(self.state.alert_level)
            self.llm_client.reset_conversation()
            self._refresh_telemetry_ui()
            self._save_autosave()
            self._append_system_line(
                f"WARP JUMP COMPLETE -> {self.state.sector}"
            )
            self._dispatch_order("__INIT__", echo_captain=False)
        else:
            # Refresh telemetry in case user bought upgrades or resupply inside StarMapDialog
            self._refresh_telemetry_ui()
            self._save_autosave()

    def _build_save_payload(self) -> dict:
        return {
            "ship_state": self.state.to_dict(),
            "transcript_html": self.transcript_view.toHtml(),
            "transcript_entries": [list(e) for e in self._transcript_entries[-250:]],
            "llm_history": self.llm_client.export_history(),
            "choices": list(self._current_choices),
        }

    def _save_autosave(self) -> None:
        """Persist automatic mission checkpoint so user can resume seamlessly."""
        try:
            saves_dir = self.llm_client.base_dir / "saves"
            saves_dir.mkdir(parents=True, exist_ok=True)
            autosave_path = saves_dir / "autosave.subspace.json"
            tmp_path = saves_dir / "autosave.subspace.json.tmp"
            tmp_path.write_text(
                json.dumps(self._build_save_payload(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(autosave_path)
        except Exception as exc:
            logger.debug("Autosave skipped: %s", exc)

    def _restore_mission_payload(self, data: dict, play_recap: bool = True) -> None:
        """Restore complete bridge state, transcript, LLM history, and choices from a save payload."""
        self._stop_auto_countdown()
        self.tts_pipeline.stop_all()
        self.state = ShipState.from_dict(data["ship_state"])
        self._blackbox_shown = self.state.is_destroyed_or_stranded()
        self._finale_announced = self.state.episode_rewarded
        self._pending_debrief_rewards = None
        self.llm_client.import_history(data.get("llm_history", []))

        raw_entries = data.get("transcript_entries")
        self._transcript_entries = []
        self._transcript_filter = "ALL"
        self._style_transcript_filter_btns()
        if isinstance(raw_entries, list) and raw_entries:
            for item in raw_entries:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    self._transcript_entries.append((str(item[0]), str(item[1])))
            self._render_transcript_entries()
        else:
            self.transcript_view.setHtml(str(data.get("transcript_html", "")))

        choices = data.get("choices", [])
        self._current_choices = list(choices[:3])
        for idx, btn in enumerate(self.choice_buttons):
            lbl = self._current_choices[idx] if idx < len(self._current_choices) else "---"
            btn.setText(f"[{idx + 1}] {lbl}")
        if self.state.is_episode_complete():
            self.starmap_btn.setText("STAR MAP (JUMP READY)")
            self.starmap_btn.setStyleSheet(
                "padding: 4px 7px; font-size: 11px; border-color: #39FF88; color: #39FF88;"
            )
        else:
            self.starmap_btn.setText("STAR MAP")
            self.starmap_btn.setStyleSheet("padding: 4px 7px; font-size: 11px;")
        self._apply_bridge_language()
        self._refresh_telemetry_ui()
        self.sound_engine.adapt_music_to_alert(self.state.alert_level)
        self.status_lbl.setText(f"MISSION RESUMED: {self.state.ship_name} ({self.state.story_chapter})")
        if play_recap and not self._closing and not self.state.is_destroyed_or_stranded():
            QTimer.singleShot(500, self._play_episode_recap)

    def _on_save_mission(self) -> None:
        saves_dir = self.llm_client.base_dir / "saves"
        saves_dir.mkdir(parents=True, exist_ok=True)
        default_file = saves_dir / f"{self.state.ship_name.replace(' ', '_')}.subspace.json"
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "SAVE SUBSPACE MISSION",
            str(default_file),
            "SUBSPACE Save (*.subspace.json);;JSON (*.json)",
        )
        if not path_str:
            return
        Path(path_str).write_text(
            json.dumps(self._build_save_payload(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.status_lbl.setText(f"MISSION SAVED: {Path(path_str).name}")

    def _on_load_mission(self) -> None:
        saves_dir = self.llm_client.base_dir / "saves"
        saves_dir.mkdir(parents=True, exist_ok=True)
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "LOAD SUBSPACE MISSION",
            str(saves_dir),
            "SUBSPACE Save (*.subspace.json);;JSON (*.json)",
        )
        if not path_str:
            return
        try:
            data = json.loads(Path(path_str).read_text(encoding="utf-8"))
            self._restore_mission_payload(data)
            self.status_lbl.setText(f"MISSION LOADED: {Path(path_str).name}")
        except Exception as exc:
            QMessageBox.warning(self, "LOAD FAILED", f"Could not load save file:\n{exc}")

    def _on_export_logbook(self) -> None:
        saves_dir = self.llm_client.base_dir / "saves"
        saves_dir.mkdir(parents=True, exist_ok=True)
        default_file = saves_dir / f"{self.state.ship_name.replace(' ', '_')}_logbook.md"
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "EXPORT MISSION LOGBOOK",
            str(default_file),
            "Markdown (*.md);;Text (*.txt)",
        )
        if not path_str:
            return
        header = (
            f"# SUBSPACE MISSION LOGBOOK — {self.state.ship_name}\n"
            f"- **Class:** {self.state.ship_class_label}\n"
            f"- **Sector:** {self.state.sector}\n"
            f"- **Chapter:** {self.state.story_chapter}\n\n---\n\n"
        )
        Path(path_str).write_text(header + self.transcript_view.toPlainText(), encoding="utf-8")
        self.status_lbl.setText(f"LOGBOOK EXPORTED: {Path(path_str).name}")

    def _on_export_pdf_dossier(self, target_path: str | Path | None = None) -> Path | None:
        """Export a formatted Starfleet Mission Dossier PDF using Qt's built-in PDF printer."""
        if target_path is None:
            saves_dir = self.llm_client.base_dir / "saves"
            saves_dir.mkdir(parents=True, exist_ok=True)
            default_file = saves_dir / f"{self.state.ship_name.replace(' ', '_')}_Dossier.pdf"
            path_str, _ = QFileDialog.getSaveFileName(
                self,
                "EXPORT STARFLEET PDF DOSSIER",
                str(default_file),
                "PDF Document (*.pdf)",
            )
            if not path_str:
                return None
            out_path = Path(path_str)
        else:
            out_path = Path(target_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)

        from PySide6.QtGui import QPageLayout, QPageSize, QTextDocument
        from PySide6.QtPrintSupport import QPrinter

        st = self.state
        rep = st.reputation
        ups = ", ".join(u.replace("_", " ") for u in st.upgrades) or "None"
        lang_key = "de" if st.language == "DE" else "en"
        arts = ", ".join(
            ARTIFACT_SPECS.get(a, {"de": a, "en": a})[lang_key] for a in st.artifacts
        ) or ("Keine" if st.language == "DE" else "None")
        mem_rows = "".join(
            f"<li>{html.escape(fact)}</li>" for fact in st.memory_facts
        ) or "<li>—</li>"
        transcript_plain = html.escape(self.transcript_view.toPlainText()).replace("\n", "<br>")

        doc_html = f"""
        <html>
        <head>
        <style>
            body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #162230; font-size: 10pt; }}
            .banner {{ background-color: #0B1624; color: #00E5FF; padding: 14px 18px; border-left: 6px solid #FF9F1C; }}
            .banner h1 {{ margin: 0; font-size: 16pt; letter-spacing: 1px; }}
            .banner .sub {{ color: #B8D4EA; font-size: 9.5pt; margin-top: 4px; }}
            h2 {{ color: #0E3A5C; border-bottom: 1.5px solid #00A8C6; padding-bottom: 3px; margin-top: 14px; font-size: 11.5pt; }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 6px; }}
            td, th {{ border: 1px solid #C8D8E6; padding: 5px 8px; text-align: left; font-size: 9.5pt; }}
            th {{ background-color: #EDF4FA; color: #0E3A5C; width: 26%; }}
            .logbox {{ background-color: #F7FAFC; border: 1px solid #C8D8E6; padding: 10px; font-family: Consolas, monospace; font-size: 8.5pt; line-height: 1.35; }}
            ul {{ margin: 4px 0 8px 18px; }}
        </style>
        </head>
        <body>
            <div class="banner">
                <h1>SUBSPACE // STARFLEET MISSION DOSSIER</h1>
                <div class="sub">{html.escape(st.ship_name)} ({html.escape(st.ship_class_label)}) &bull; EP{st.episode:02d}: {html.escape(st.episode_title or st.story_chapter)} &bull; {html.escape(st.sector)}</div>
            </div>

            <h2>1. VESSEL &amp; COMMAND TELEMETRY</h2>
            <table>
                <tr><th>Mission Status</th><td>{html.escape(st.episode_status)} ({st.mission_progress}%) — {html.escape(st.story_chapter)}</td></tr>
                <tr><th>Hull / Energy / Fuel</th><td>Hull {st.hull}/{st.max_hull} &nbsp;|&nbsp; Reactor {st.energy}% &nbsp;|&nbsp; Fuel {st.fuel}% &nbsp;|&nbsp; Salvage {st.salvage}</td></tr>
                <tr><th>Crew Rank &amp; Experience</th><td>{html.escape(st.crew_rank_title())} &nbsp;|&nbsp; {st.crew_xp} XP &nbsp;|&nbsp; Ability Cooldown: {st.ability_cooldown_turns()} turns</td></tr>
                <tr><th>Tactical Record</th><td>Torpedoes {st.torpedoes}/{st.max_torpedoes} &nbsp;|&nbsp; Hostiles Destroyed: {st.hostiles_destroyed} &nbsp;|&nbsp; Signals: {st.signals_decoded} &nbsp;|&nbsp; Crises Averted: {st.crises_averted}</td></tr>
                <tr><th>Campaign &amp; Reputation</th><td>Archon Fragments: {st.campaign_fragments}/{st.campaign_target_fragments} &nbsp;|&nbsp; FLEET {rep.get('FLEET', 0)} &nbsp;|&nbsp; SYNDICATE {rep.get('SYNDICATE', 0)} &nbsp;|&nbsp; SCIENCE {rep.get('SCIENCE', 0)}</td></tr>
                <tr><th>Upgrades &amp; Artifacts</th><td><b>Upgrades:</b> {html.escape(ups)}<br><b>Artifacts:</b> {html.escape(arts)}</td></tr>
            </table>

            <h2>2. VERIFIED MEMORY FACTS &amp; INTEL</h2>
            <ul>{mem_rows}</ul>

            <h2>3. COMPLETE BRIDGE TRANSCRIPT &amp; LOGBOOK</h2>
            <div class="logbox">{transcript_plain}</div>
        </body>
        </html>
        """

        printer = QPrinter(QPrinter.PrinterMode.HighResolution)
        printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
        printer.setOutputFileName(str(out_path))
        printer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
        printer.setPageOrientation(QPageLayout.Orientation.Portrait)

        doc = QTextDocument()
        doc.setHtml(doc_html)
        doc.print_(printer)

        self.status_lbl.setText(f"PDF DOSSIER EXPORTED: {out_path.name}")
        self._append_system_line(
            f"STARFLEET PDF-DOSSIER GESPEICHERT: {out_path.name}"
            if st.language == "DE"
            else f"STARFLEET PDF DOSSIER SAVED: {out_path.name}"
        )
        return out_path

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if not event.isAutoRepeat():
            if event.key() == Qt.Key.Key_F1:
                self._on_ptt_pressed("CREW")
                event.accept()
                return
            if event.key() == Qt.Key.Key_F2:
                self._on_ptt_pressed("AI_COM")
                event.accept()
                return
            if event.key() == Qt.Key.Key_Escape:
                self._on_skip_voice()
                event.accept()
                return
            typing_focused = self.order_input.hasFocus()
            if not typing_focused:
                if event.key() == Qt.Key.Key_Space:
                    self._on_ptt_pressed("CREW")
                    event.accept()
                    return
                if event.key() == Qt.Key.Key_1 and self.choice_buttons[0].isEnabled():
                    self._on_choice_clicked(0)
                    event.accept()
                    return
                if event.key() == Qt.Key.Key_2 and self.choice_buttons[1].isEnabled():
                    self._on_choice_clicked(1)
                    event.accept()
                    return
                if event.key() == Qt.Key.Key_3 and self.choice_buttons[2].isEnabled():
                    self._on_choice_clicked(2)
                    event.accept()
                    return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if not event.isAutoRepeat() and self.stt_engine.is_recording:
            if event.key() in (Qt.Key.Key_F1, Qt.Key.Key_Space) and self._stt_target == "CREW":
                self._on_ptt_released()
                event.accept()
                return
            if event.key() == Qt.Key.Key_F2 and self._stt_target == "AI_COM":
                self._on_ptt_released()
                event.accept()
                return
        super().keyReleaseEvent(event)

    def _on_ai_answer_failed(self, err: str) -> None:
        if getattr(self, "_intercom_streamed_count", 0) > 0:
            self.tts_pipeline.finish_streaming_session()
            self._intercom_streamed_count = 0
        self.ask_ai_text_btn.setEnabled(not self._is_decoding)
        self.com_ai_btn.setEnabled(not self._is_decoding)
        if hasattr(self, "intercom_target_combo"):
            self.intercom_target_combo.setEnabled(not self._is_decoding)
        self._append_system_line(f"INTERCOM ERROR: {err}")
        self.status_lbl.setText("BRIDGE READY")

    def _on_reconnect_llm(self) -> None:
        url = str(self.config.section("llm").get("server_url", self.llm_client.base_url)).strip() or self.llm_client.base_url
        connected = self.llm_client.set_base_url(url)
        self._refresh_engine_status()
        if connected:
            self.sound_engine.play_sfx("confirm_beep", 0.55)
            self._append_system_line(
                f"CONNECTED TO LIVE LLAMA.CPP SERVER: {self.llm_client.engine_status_label}"
            )
            return

        is_local = any(h in self.llm_client.base_url.lower() for h in ("127.0.0.1", "localhost"))
        if is_local and self.llm_client.available_gguf_models():
            preferred = self.llm_client.resolve_model_path(self.config.section("llm").get("model_path"))
            self.llm_connect_btn.setEnabled(False)
            self.llm_connect_btn.setText("…")
            self._append_system_line(
                f"STARTING BUNDLED LLAMA.CPP SERVER AT {self.llm_client.base_url}..."
            )
            self._reconnect_worker = _ActivateLLMWorker(self.llm_client, preferred)
            self._reconnect_worker.finished_ok.connect(self._on_reconnect_worker_done)
            self._reconnect_worker.start()
        else:
            self._append_system_line(
                f"NO LIVE LLAMA.CPP SERVER AT {self.llm_client.base_url} — USING MOCK-NARRATIVE"
            )

    def _on_reconnect_worker_done(self, ok: bool) -> None:
        self.llm_connect_btn.setEnabled(True)
        self.llm_connect_btn.setText("↻")
        self._refresh_engine_status()
        if ok:
            self.sound_engine.play_sfx("confirm_beep", 0.55)
            self._append_system_line(
                f"CONNECTED TO LIVE LLAMA.CPP SERVER: {self.llm_client.engine_status_label}"
            )
        else:
            self._append_system_line(
                f"NO LIVE LLAMA.CPP SERVER AT {self.llm_client.base_url} — USING MOCK-NARRATIVE"
            )

    def _refresh_engine_status(self) -> None:
        dot = "●" if self.llm_client.is_live_llm else "○"
        dot_col = "#39FF88" if self.llm_client.is_live_llm else "#FF9F1C"
        self.engine_status_lbl.setText(
            f"<span style='color:{dot_col};'>{dot}</span> {html.escape(self.llm_client.compact_status_label)}<br>"
            f"<span style='color:#6E8CA8;'>TTS: {html.escape(self.tts_pipeline.backend_label)}</span>"
        )
        full_tip = (
            f"LLM: {self.llm_client.engine_status_label}\n"
            f"URL: {self.llm_client.base_url}\n"
            f"SPEED: {self.llm_client.last_perf_label}\n"
            f"TTS: {self.tts_pipeline.backend_label}"
        )
        self.engine_status_lbl.setToolTip(full_tip)
        if hasattr(self, "llm_connect_btn"):
            de = self.state.language == "DE"
            pl = self.state.language == "PL"
            self.llm_connect_btn.setToolTip(
                f"Mit KI-Server neu verbinden / starten ({self.llm_client.base_url})\nURL änderbar unter OPTIONEN → AI ENGINE"
                if de
                else (
                    f"Połącz ponownie / uruchom serwer AI ({self.llm_client.base_url})\nZmiana URL: OPCJE → AI ENGINE"
                    if pl
                    else f"Reconnect / start LLM server ({self.llm_client.base_url})\nEdit URL in SETTINGS → AI ENGINE"
                )
            )

    def _on_new_mission(self) -> None:
        dlg = PreFlightDialog(
            llm_client=self.llm_client,
            tts_pipeline=self.tts_pipeline,
            stt_engine=self.stt_engine,
            config=self.config,
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            if dlg.loaded_autosave is not None:
                self._restore_mission_payload(dlg.loaded_autosave)
                self._refresh_engine_status()
                return
            self.tts_pipeline.stop_all()
            self.llm_client.reset_conversation()
            self._finale_announced = False
            self._blackbox_shown = False
            self._pending_debrief_rewards = None
            self._crit_warned.clear()
            self.state = dlg.build_ship_state()
            self._apply_bridge_language()
            self.starmap_btn.setText("STAR MAP")
            self.starmap_btn.setStyleSheet("padding: 4px 7px; font-size: 11px;")
            self._refresh_telemetry_ui()
            self._refresh_engine_status()
            self._start_mission_opening()

    def _show_about_dialog(self) -> None:
        QMessageBox.information(
            self,
            "ABOUT SUBSPACE",
            "<h3>SUBSPACE // TACTICAL BRIDGE TERMINAL</h3>"
            "<p>Procedural Sci-Fi Starship Bridge Simulator &amp; Crew Audio Drama.</p>"
            "<p><b>Author / Maintainer:</b> mr.robot "
            "(<a href='mailto:mr.robotic@googlemail.com'>mr.robotic@googlemail.com</a>)</p>"
            f"<p><b>LLM Backend:</b> {html.escape(self.llm_client.engine_status_label)}<br>"
            f"<b>TTS Backend:</b> {html.escape(self.tts_pipeline.backend_label)}</p>",
        )

    # ------------------------------------------------------------------
    # UI Helpers
    # ------------------------------------------------------------------

    def _set_controls_enabled(self, enabled: bool) -> None:
        for btn in self.choice_buttons:
            btn.setEnabled(enabled)
        self.order_input.setEnabled(enabled)
        self.send_order_btn.setEnabled(enabled)
        self.ask_ai_text_btn.setEnabled(enabled)
        if hasattr(self, "intercom_target_combo"):
            self.intercom_target_combo.setEnabled(enabled)
        self.mic_btn.setEnabled(enabled)
        self.com_ai_btn.setEnabled(enabled)
        self.tune_freq_btn.setEnabled(enabled)
        self.hail_target_btn.setEnabled(enabled)
        if hasattr(self, "hack_target_btn"):
            self.hack_target_btn.setEnabled(enabled and not self.state.silent_running)
        if hasattr(self, "torpedo_btn"):
            self.torpedo_btn.setEnabled(enabled and not self.state.silent_running and self.state.torpedoes > 0)
        if hasattr(self, "stealth_btn"):
            self.stealth_btn.setEnabled(enabled)
        if hasattr(self, "away_team_btn"):
            self.away_team_btn.setEnabled(enabled and self.state.away_team_cooldown == 0)
        if hasattr(self, "use_artifact_btn"):
            self.use_artifact_btn.setEnabled(enabled and bool(self.state.artifacts))
        if hasattr(self, "ability_btns"):
            for aid, abtn in self.ability_btns.items():
                abtn.setEnabled(enabled and self.state.ability_cooldowns.get(aid, 0) == 0)
        self.handsfree_btn.setEnabled(enabled)

    def _refresh_telemetry_ui(self) -> None:
        self.ship_title_lbl.setText(self.state.ship_name)
        self.ship_title_lbl.setToolTip(self.state.ship_class_label)
        short_sector = self.state.sector.split("(")[0].strip()
        self.sector_lbl.setText(f"SECTOR: {short_sector}")
        self.sector_lbl.setToolTip(self.state.sector)
        chap = self.state.story_chapter
        self.chapter_lbl.setText(chap if len(chap) <= 28 else chap[:27] + "…")
        if self.state.act_titles:
            arc_tip = "\n".join(
                f"{'▶ ' if idx + 1 == self.state.story_act else '  '}{t}: {b}"
                for idx, (t, b) in enumerate(zip(self.state.act_titles, self.state.act_beats or [""] * 5))
            )
            hdr_tip = (
                f"EP{self.state.episode:02d}: {self.state.episode_title}\n{self.state.custom_story}\n\n{arc_tip}"
            )
            self.chapter_lbl.setToolTip(hdr_tip.strip())
        else:
            self.chapter_lbl.setToolTip(self.state.custom_story or self.state.story_chapter)

        if hasattr(self, "mission_tracker"):
            self.mission_tracker.sync_state(self.state)

        self.hull_bar.setRange(0, self.state.max_hull)
        self.hull_bar.setValue(self.state.hull)
        self.hull_bar.setFormat(f"{self.state.hull} / {self.state.max_hull}")

        self.energy_bar.setValue(self.state.energy)
        self.energy_bar.setFormat(f"{self.state.energy}%")

        self.fuel_bar.setValue(self.state.fuel)
        self.fuel_bar.setFormat(f"{self.state.fuel}%")

        # Critical Resource Visual & Acoustic Warning Alarms (#6)
        hull_pct = int(round((self.state.hull / max(1, self.state.max_hull)) * 100))
        crit_bar_qss = "QProgressBar { border: 1.5px solid #FF3B5C; background-color: #2B0B12; } QProgressBar::chunk { background-color: #FF3B5C; }"
        crit_checks = (
            (
                "HULL",
                hull_pct < 25 and self.state.hull > 0,
                self.hull_bar,
                self.hull_lbl,
                self._base_hull_lbl,
                "⚠ WARNUNG: HÜLLENINTEGRITÄT KRITISCH (<25%)!",
                "⚠ WARNING: HULL INTEGRITY CRITICAL (<25%)!",
                "⚠ OSTRZEŻENIE: KRYTYCZNY STAN KADŁUBA (<25%)!",
            ),
            (
                "ENERGY",
                self.state.energy < 20 and self.state.energy > 0,
                self.energy_bar,
                self.energy_lbl,
                self._base_energy_lbl,
                "⚠ WARNUNG: REAKTORENERGIE KRITISCH (<20%) — OVERDRIVE ODER REPARATUR EMPFOHLEN!",
                "⚠ WARNING: REACTOR ENERGY CRITICAL (<20%) — OVERDRIVE RECOMMENDED!",
                "⚠ OSTRZEŻENIE: KRYTYCZNA ENERGIA REAKTORA (<20%) — ZALECANY OVERDRIVE!",
            ),
            (
                "FUEL",
                self.state.fuel < 15 and self.state.fuel > 0,
                self.fuel_bar,
                self.fuel_lbl,
                self._base_fuel_lbl,
                "⚠ WARNUNG: DEUTERIUM-TREIBSTOFF KRITISCH (<15%)!",
                "⚠ WARNING: DEUTERIUM FUEL CRITICAL (<15%)!",
                "⚠ OSTRZEŻENIE: KRYTYCZNY POZIOM PALIWA (<15%)!",
            ),
        )
        crit_badge = "KRITISCH" if self.state.language == "DE" else ("KRYTYCZNY" if self.state.language == "PL" else "CRITICAL")
        for ckey, is_crit, pbar, plbl, base_title, msg_de, msg_en, msg_pl in crit_checks:
            if is_crit:
                pbar.setStyleSheet(crit_bar_qss)
                plbl.setText(f"{base_title}  [⚠ {crit_badge}]")
                plbl.setStyleSheet("color: #FF3B5C; font-weight: bold;")
                if ckey not in self._crit_warned:
                    self._crit_warned.add(ckey)
                    self.sound_engine.play_sfx("alert_klaxon", 0.50)
                    self._append_system_line(
                        msg_de if self.state.language == "DE" else (msg_pl if self.state.language == "PL" else msg_en)
                    )
            else:
                pbar.setStyleSheet("")
                plbl.setText(base_title)
                plbl.setStyleSheet("")
                self._crit_warned.discard(ckey)
        self._sync_intercom_tooltip()

        # Update Crew Tactical Ability buttons (station-color left stripe) & Away Team cooldown display
        if hasattr(self, "ability_btns"):
            ab_labels = {"OVERDRIVE": "ENG: OVERDRIVE", "EVASIVE": "NAV: EVASIVE", "TACHYON": "AI: TACHYON"}
            ab_accents = {"OVERDRIVE": "#FF9F1C", "EVASIVE": "#39FF88", "TACHYON": "#00E5FF"}
            for aid, abtn in self.ability_btns.items():
                cd = int(self.state.ability_cooldowns.get(aid, 0))
                acc = ab_accents.get(aid, "#00E5FF")
                if aid == "EVASIVE" and self.state.evasive_shield_active:
                    abtn.setText("NAV: EVASIVE [ON]")
                    abtn.setStyleSheet(
                        "padding: 1px 4px; font-size: 10px; border-left: 3px solid #39FF88; "
                        "border-color: #39FF88; color: #39FF88; background-color: #0D2920;"
                    )
                elif cd > 0:
                    abtn.setText(f"{ab_labels[aid]} ({cd})")
                    abtn.setStyleSheet(
                        "padding: 1px 4px; font-size: 10px; border-left: 3px solid #2A3F54; color: #5C7794;"
                    )
                else:
                    abtn.setText(ab_labels[aid])
                    abtn.setStyleSheet(
                        f"padding: 1px 4px; font-size: 10px; border-left: 3px solid {acc};"
                    )
                abtn.setEnabled(not self._is_decoding and not self.state.is_destroyed_or_stranded() and cd == 0)

        if hasattr(self, "away_team_btn"):
            at_cd = int(self.state.away_team_cooldown)
            self.away_team_btn.setText(f"AWAY TEAM ({at_cd})" if at_cd > 0 else "AWAY TEAM")
            self.away_team_btn.setEnabled(not self._is_decoding and not self.state.is_destroyed_or_stranded() and at_cd == 0)

        can_act = not self._is_decoding and not self.state.is_destroyed_or_stranded()
        if hasattr(self, "torpedo_btn"):
            self.torpedo_btn.setText(f"TORPEDO ({self.state.torpedoes})")
            torp_ready = can_act and not self.state.silent_running and self.state.torpedoes > 0
            self.torpedo_btn.setEnabled(torp_ready)
            if self.state.torpedoes > 0 and not self.state.silent_running:
                self.torpedo_btn.setStyleSheet(
                    "padding: 4px 4px; font-size: 10px; border-color: #FF9F1C; color: #FF9F1C;"
                )
            else:
                self.torpedo_btn.setStyleSheet("padding: 4px 4px; font-size: 10px; color: #5C7794;")

        if hasattr(self, "stealth_btn"):
            self.stealth_btn.blockSignals(True)
            self.stealth_btn.setChecked(self.state.silent_running)
            self.stealth_btn.blockSignals(False)
            self.stealth_btn.setEnabled(can_act)
            if self.state.silent_running:
                self.stealth_btn.setText("STEALTH: ON")
                self.stealth_btn.setStyleSheet(
                    "padding: 4px 4px; font-size: 10px; border-color: #7FA6FF; color: #A6C8FF; background-color: #122042; font-weight: bold;"
                )
            else:
                self.stealth_btn.setText("STEALTH: OFF")
                self.stealth_btn.setStyleSheet("padding: 4px 4px; font-size: 10px;")

        if hasattr(self, "hack_target_btn"):
            self.hack_target_btn.setEnabled(can_act and not self.state.silent_running)

        stress = self.state.crew_stress
        self.stress_bar.setValue(stress)
        self.stress_bar.setFormat(f"{stress}%")
        st_col = "#FF3B5C" if stress >= 70 else ("#FFC83D" if stress >= 40 else "#39FF88")
        self.stress_bar.setStyleSheet(f"QProgressBar::chunk {{ background-color: {st_col}; }}")
        self.salvage_badge_lbl.setText(f"SALVAGE: {self.state.salvage}")

        self.spec_summary_lbl.setText(
            f"SNS: x{self.state.effective_sensor_range():.2f}  |  "
            f"CREW LV.{self.state.crew_level()} ({self.state.crew_xp} XP)  |  EP{self.state.episode:02d}"
        )
        self.spec_summary_lbl.setToolTip(
            f"{self.state.crew_rank_title()} — {self.state.crew_xp} XP | "
            f"Ability Cooldown: {self.state.ability_cooldown_turns()} turns | "
            f"Torpedoes: {self.state.torpedoes}/{self.state.max_torpedoes}"
        )
        self.power_lbl.setText(
            f"SHD {self.state.power_shields}%  |  SNS {self.state.power_sensors}%  |  ENG {self.state.power_engines}%"
        )
        cur_pwr = (self.state.power_shields, self.state.power_sensors, self.state.power_engines)
        for vals, pbtn in self._pwr_buttons.items():
            if vals == cur_pwr:
                pbtn.setStyleSheet(
                    "border-color: #00E5FF; color: #00E5FF; background-color: #102B3D; font-weight: bold;"
                )
            else:
                pbtn.setStyleSheet("")

        for skey, sbtn in self.subsystem_btns.items():
            st = self.state.subsystems.get(skey, "NOMINAL").upper()
            sbtn.setText(f"{skey[:4]}:{st[:3]}")
            if st == "OFFLINE":
                sbtn.setStyleSheet("border-color: #FF3B5C; color: #FF3B5C; background-color: #3E111B; font-size: 11px;")
            elif st == "DAMAGED":
                sbtn.setStyleSheet("border-color: #FFC83D; color: #FFC83D; background-color: #382A0B; font-size: 11px;")
            else:
                sbtn.setStyleSheet("border-color: #1F3246; color: #39FF88; font-size: 11px;")

        self.radar_widget.set_contacts(self.state.radar_contacts, self.state.locked_target)
        if hasattr(self, "schematic_widget"):
            self.schematic_widget.set_ship_status(
                self.state.ship_class_id,
                self.state.subsystems,
                self.state.power_shields,
            )

        # Update Right-Column Tactical Intel & Persistent Memory Panel (DE / EN / PL + clickable crew intercom)
        de = self.state.language == "DE"
        pl = self.state.language == "PL"
        tgt_txt = self.state.locked_target or (
            "KEIN ZIEL (Radar/Screen klicken)"
            if de
            else ("BRAK CELU (Kliknij Radar/Ekran)" if pl else "NONE (Click Radar/Viewscreen)")
        )
        tgt_stats_suffix = ""
        if self.state.locked_target:
            for c in self.state.radar_contacts:
                if str(c.get("label", "")) == self.state.locked_target and int(c.get("max_hp", 0)) > 0:
                    c_shd = int(c.get("shield", 0))
                    c_mshd = int(c.get("max_shield", 0))
                    c_hp = int(c.get("hp", 0))
                    c_mhp = int(c.get("max_hp", 1))
                    tgt_stats_suffix = f"  [SHD {c_shd}/{c_mshd} | HP {c_hp}/{c_mhp}]"
                    break
        tgt_col = "#FF9F1C" if self.state.locked_target else "#8FAAC4"
        ups = ", ".join(u.replace("_", " ") for u in self.state.upgrades) or (
            "Keine" if de else ("Brak" if pl else "None")
        )
        if self.state.artifacts:
            lang_key = "de" if de else "en"
            art_names = [
                ARTIFACT_SPECS.get(a, {"de": a, "en": a})[lang_key]
                for a in self.state.artifacts
            ]
            art_txt = ", ".join(art_names)
            art_col = "#39FF88"
            art_btn_lbl = (
                f"ARTEFAKT NUTZEN ({len(self.state.artifacts)})"
                if de
                else (
                    f"UŻYJ ARTEFAKTU ({len(self.state.artifacts)})"
                    if pl
                    else f"USE ARTIFACT ({len(self.state.artifacts)})"
                )
            )
            self.use_artifact_btn.setText(art_btn_lbl)
            self.use_artifact_btn.setEnabled(not self._is_decoding)
            self.use_artifact_btn.setVisible(True)
        else:
            art_txt = (
                "Keine (AWAY TEAM senden)"
                if de
                else ("Brak (wyślij AWAY TEAM)" if pl else "None (Send AWAY TEAM)")
            )
            art_col = "#8FAAC4"
            self.use_artifact_btn.setEnabled(False)
            self.use_artifact_btn.setVisible(False)

        rep = self.state.reputation
        rep_txt = f"FLEET {rep.get('FLEET', 0)} &nbsp;|&nbsp; SYN {rep.get('SYNDICATE', 0)} &nbsp;|&nbsp; SCI {rep.get('SCIENCE', 0)}"
        if not self.state.free_play and self.state.act_titles:
            ep_t = self.state.episode_title or f"EP{self.state.episode:02d}"
            cur_beat = self.state.current_act_beat()
            beat_txt = f" — {cur_beat}" if cur_beat else ""
            mission_txt = f"EP{self.state.episode:02d}: {ep_t} | {self.state.current_act_title()}{beat_txt}"
        elif self.state.custom_story:
            mission_txt = f"STORY: {self.state.custom_story}"
        else:
            mission_txt = f"STATUS: {self.state.story_chapter}"

        # Clickable Crew Roster + Live Moods inside TACTICAL INTEL (click officer -> 1-on-1 Intercom!)
        crew_bits = []
        role_cols = {"AI": "#6EE7FF", "ENGINEERING": "#FFBF66", "NAV": "#7DFFB2"}
        for role in ("AI", "ENGINEERING", "NAV"):
            p = self.state.crew_profiles.get(role) or {}
            nm = str(p.get("name") or self.state.crew_names.get(role, role))
            g = str(p.get("gender", "")).upper()
            g_sym = "♀" if g == "FEMALE" else ("♂" if g == "MALE" else ("🤖" if g == "DROID" else "•"))
            mood_lbl = self.state.crew_mood_label(role)
            al = str(p.get("alignment", "")).upper()
            m_col = "#FF3B5C" if al == "DARK" else "#00E5FF"
            r_col = role_cols.get(role, "#DCE7F2")
            crew_bits.append(
                f"<a href='intercom:{role}' style='color:{r_col}; text-decoration:none;'>"
                f"{g_sym} {html.escape(nm)}</a> "
                f"<span style='color:{m_col};'>[{html.escape(mood_lbl)}]</span>"
            )
        crew_line = " &nbsp;·&nbsp; ".join(crew_bits)

        loy_html = ""
        if self.state.mature_mode:
            loy_val = int(self.state.crew_loyalty)
            loy_col = "#FF3B5C" if loy_val <= 35 else ("#FFC83D" if loy_val <= 55 else "#39FF88")
            bm_tag = (
                f" &nbsp;|&nbsp; <span style='color:#FF8FA3;'><b>☠ TECH:</b> {html.escape(', '.join(self.state.black_market_tech))}</span>"
                if self.state.black_market_tech
                else ""
            )
            loy_lbl = "LOYALITÄT" if de else ("LOJALNOŚĆ" if pl else "LOYALTY")
            loy_html = (
                f" &nbsp;|&nbsp; <b style='color:{loy_col};'>{loy_lbl}: {loy_val}%</b>"
                f" <span style='color:#FF3B5C; font-weight:bold;'>[18+]</span>{bm_tag}"
            )

        lock_lbl = "ZIEL" if de else ("CEL" if pl else "LOCK")
        art_lbl = "ARTEFAKTE" if de else ("ARTEFAKTY" if pl else "ARTIFACTS")
        rep_lbl = "RUF" if de else ("REPUTACJA" if pl else "REP")
        intel_html = (
            f"<div style='line-height:1.34;'>"
            f"<div><b style='color:{tgt_col};'>{lock_lbl}: {html.escape(tgt_txt + tgt_stats_suffix)}</b>{loy_html}</div>"
            f"<div style='font-size:11px;'><b style='color:#8FAAC4;'>CREW:</b> {crew_line}</div>"
            f"<div style='color:{art_col};'><b>{art_lbl}:</b> {html.escape(art_txt)}</div>"
            f"<div style='color:#8FAAC4;'><b>UPGRADES:</b> {html.escape(ups)} &nbsp;|&nbsp; <b>{rep_lbl}:</b> {rep_txt}</div>"
            f"<div style='color:#7FA0BD;'>{html.escape(mission_txt)}</div>"
            f"</div>"
        )
        self.intel_summary_view.setHtml(intel_html)

        self.intel_tabs.setTabText(
            1,
            f"{'GEDÄCHTNIS' if self.state.language == 'DE' else ('PAMIĘĆ' if self.state.language == 'PL' else 'MEMORY')} ({len(self.state.memory_facts)})",
        )
        if self.state.memory_facts:
            mem_html = "<br>".join(
                f"<span style='color:#00E5FF;'>•</span> {html.escape(f)}"
                for f in reversed(self.state.memory_facts)
            )
        else:
            mem_empty = (
                "Noch keine Langzeit-Fakten erfasst."
                if self.state.language == "DE"
                else ("Brak zapisanych faktów długoterminowych." if self.state.language == "PL" else "No long-term memory facts recorded yet.")
            )
            mem_html = f"<span style='color:#8FAAC4;'>{mem_empty}</span>"
        self.memory_list_view.setHtml(mem_html)

        # Acoustic damage cues & Crew-Stress TTS pacing
        warp_bad = self.state.subsystems.get("WARP_CORE", "NOMINAL") != "NOMINAL"
        life_bad = self.state.subsystems.get("LIFE_SUPPORT", "NOMINAL") != "NOMINAL"
        self.sound_engine.set_damage_cues(warp_bad, life_bad)
        self.tts_pipeline.set_crew_stress(self.state.crew_stress)

        self.alert_badge.setText(f"ALERT: {self.state.alert_level}")
        self.alert_badge.setProperty("alert", self.state.alert_level)
        self.alert_badge.style().unpolish(self.alert_badge)
        self.alert_badge.style().polish(self.alert_badge)

        sensor_bad = self.state.subsystems.get("SENSORS", "NOMINAL") != "NOMINAL"
        self.radar_widget.set_telemetry(
            self.state.alert_level,
            self.state.effective_sensor_range(),
            is_decoding=self._is_decoding,
            is_speaking=self._is_speaking,
            sensor_damaged=sensor_bad,
        )
        self._sync_viewscreen()

    def _sync_viewscreen(self) -> None:
        if not hasattr(self, "viewscreen_widget") or self.viewscreen_widget is None:
            return
        self.viewscreen_widget.set_scene_state(
            sector_id=self.state.sector_id,
            sector_title=self.state.sector,
            alert_level=self.state.alert_level,
            engine_power=self.state.power_engines,
            shield_power=self.state.power_shields,
            contacts=self.state.radar_contacts,
            locked_target=self.state.locked_target,
            is_decoding=self._is_decoding,
            is_speaking=self._is_speaking,
            silent_running=self.state.silent_running,
        )

    def _on_toggle_viewscreen(self, checked: bool) -> None:
        self.viewscreen_widget.setVisible(checked)
        self.viewscreen_toggle_btn.setText("SCREEN: ON" if checked else "SCREEN: OFF")

    def _style_auto_story_btn(self) -> None:
        if self._auto_story_enabled:
            self.auto_story_btn.setStyleSheet(
                "padding: 1px 7px; font-size: 10px; font-weight: bold; "
                "background-color: #0D2920; border-color: #39FF88; color: #39FF88;"
            )
        else:
            self.auto_story_btn.setStyleSheet(
                "padding: 1px 7px; font-size: 10px; color: #7FA0BD;"
            )

    def _adjust_transcript_font(self, delta: int) -> None:
        self._transcript_font_px = max(11, min(18, self._transcript_font_px + delta))
        self.transcript_view.setStyleSheet(
            f"QTextBrowser#TranscriptView {{ font-size: {self._transcript_font_px}px; }}"
        )

    def _set_transcript_filter(self, filter_key: str) -> None:
        self._transcript_filter = filter_key.upper()
        self._style_transcript_filter_btns()
        self._render_transcript_entries()

    def _style_transcript_filter_btns(self) -> None:
        if not hasattr(self, "_filter_btns"):
            return
        for fkey, fbtn in self._filter_btns.items():
            if fkey == self._transcript_filter:
                fbtn.setStyleSheet(
                    "padding: 1px 5px; font-size: 9px; border-color: #00E5FF; "
                    "color: #00E5FF; background-color: #102B3D; font-weight: bold;"
                )
            else:
                fbtn.setStyleSheet("padding: 1px 5px; font-size: 9px; color: #7FA0BD;")

    def _render_transcript_entries(self) -> None:
        self.transcript_view.clear()
        flt = self._transcript_filter
        for kind, block_html in self._transcript_entries:
            if flt == "ALL" or kind == flt:
                self.transcript_view.append(block_html)
        sb = self.transcript_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _record_transcript_block(self, kind: str, block_html: str) -> None:
        self._transcript_entries.append((kind, block_html))
        if len(self._transcript_entries) > 400:
            self._transcript_entries = self._transcript_entries[-350:]
        if self._transcript_filter in ("ALL", kind):
            self.transcript_view.append(block_html)
            sb = self.transcript_view.verticalScrollBar()
            sb.setValue(sb.maximum())

    def _append_dialog_html(self, speaker: str, text: str) -> None:
        spk_up = speaker.upper()
        color_map = {
            "AI": "#00E5FF",
            "ENGINEERING": "#FF9F1C",
            "NAV": "#39FF88",
            "COMMS": "#FF6B9D",
            "CAPTAIN": "#FFFFFF",
        }
        col = color_map.get(spk_up, "#DCE7F2")
        display_spk = spk_up
        if spk_up in self.state.crew_names:
            display_spk = f"{spk_up} // {self.state.crew_names[spk_up].upper()}"
        elif spk_up == "COMMS":
            display_spk = "COMMS // SUBSPACE"
        safe_spk = html.escape(display_spk)
        safe_txt = html.escape(text)
        block = (
            f"<div style='margin-bottom:6px;'>"
            f"<span style='color:{col}; font-weight:bold;'>[{safe_spk}]</span> "
            f"<span style='color:#DCE7F2;'>{safe_txt}</span>"
            f"</div>"
        )
        self._record_transcript_block("DIALOG", block)

    def _append_log_entry(self, summary: str) -> None:
        safe = html.escape(summary)
        block = (
            f"<div style='margin:6px 0; color:#7FA0BD; font-size:11px;'>"
            f"&#9656; LOGBOOK: {safe}</div>"
        )
        self._record_transcript_block("LOG", block)

    def _append_system_line(self, message: str) -> None:
        safe = html.escape(message)
        block = (
            f"<div style='margin:6px 0; color:#FF9F1C; font-weight:bold;'>"
            f"// {safe}</div>"
        )
        self._record_transcript_block("SYS", block)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._closing = True
        self._stop_auto_countdown()
        self._cancel_crisis(averted=False)
        if hasattr(self, "radar_widget") and self.radar_widget is not None:
            self.radar_widget._timer.stop()
        if hasattr(self, "viewscreen_widget") and self.viewscreen_widget is not None:
            self.viewscreen_widget.stop()
        if hasattr(self, "crew_avatar") and self.crew_avatar is not None:
            self.crew_avatar.stop()
        self._save_autosave()
        # Shut down local llama-server first so any pending worker HTTP calls abort promptly
        self.llm_client.shutdown()
        for worker in (
            self._llm_worker,
            self._ai_com_worker,
            self._episode_worker,
            self._reconnect_worker,
        ):
            if worker is not None and worker.isRunning():
                worker.blockSignals(True)
                if not worker.wait(5000):
                    worker.terminate()
                    worker.wait(1000)
        self._save_all_config()
        self.stt_engine.shutdown()
        self.tts_pipeline.stop_all(wait_for_finish=True)
        self.sound_engine.save_settings()
        self.sound_engine.shutdown()
        super().closeEvent(event)

    def _save_all_config(self) -> None:
        acfg = self.config.section("audio")
        acfg["reactor_volume"] = round(self.sound_engine._reactor_volume, 3)
        acfg["music_volume"] = round(self.sound_engine._music_volume, 3)
        acfg["sfx_volume"] = round(self.sound_engine._sfx_volume, 3)
        acfg["voice_volume"] = round(self.sound_engine._voice_volume, 3)
        acfg["music_style"] = self.sound_engine._music_style

        vcfg = self.config.section("voices")
        vcfg["assignments"] = self.tts_pipeline.get_role_voices()
        vcfg["dsp_profiles"] = self.tts_pipeline.get_role_dsp_profiles()

        self.config.section("stt")["whisper_model"] = self.stt_engine.selected_model
        self.config.section("stt")["barge_in"] = self._barge_in_enabled
        lcfg = self.config.section("llm")
        lcfg["server_url"] = self.llm_client.base_url
        if self.llm_client._active_model_path is not None:
            lcfg["model_path"] = self.llm_client._active_model_path.name
        lcfg["context_size"] = self.llm_client.context_size
        lcfg["thinking_mode"] = self.llm_client.thinking_mode
        lcfg["thinking_budget"] = self.llm_client.thinking_budget
        lcfg["history_turns"] = self.llm_client.history_turns
        self.config.section("gameplay")["auto_story"] = self._auto_story_enabled
        self.config.save()
