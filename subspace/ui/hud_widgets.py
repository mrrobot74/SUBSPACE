"""SUBSPACE — Mission Objective 5-Act Tracker Bar & Retro-CRT Crew Avatar Widgets."""

from __future__ import annotations

import math
from typing import Callable

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.ship_state import ShipState


class MissionTrackerBar(QFrame):
    """Compact 5-Act Mission Objective HUD with live progress bar and campaign fragment counter."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MissionTrackerBar")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(58)
        self.setStyleSheet(
            "QFrame#MissionTrackerBar { background-color: #070D16; border: 1px solid #1A2E44; border-radius: 4px; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(5)

        top_row = QHBoxLayout()
        top_row.setSpacing(4)

        self.act_pills: list[QLabel] = []
        for idx in range(5):
            pill = QLabel(f"○ {idx + 1}")
            pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pill.setFixedHeight(20)
            pill.setFixedWidth(34)
            self.act_pills.append(pill)
            top_row.addWidget(pill)

        self.ep_title_lbl = QLabel("EP01")
        self.ep_title_lbl.setStyleSheet("color: #00E5FF; font-weight: bold; font-size: 11px; padding-left: 4px;")
        self.ep_title_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        top_row.addWidget(self.ep_title_lbl, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedSize(78, 16)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setStyleSheet(
            "QProgressBar { background-color: #0A1420; border: 1px solid #1F344A; border-radius: 3px; "
            "color: #DCE7F2; font-size: 10px; font-weight: bold; text-align: center; } "
            "QProgressBar::chunk { background-color: #00B8D4; border-radius: 2px; }"
        )
        top_row.addWidget(self.progress_bar)

        self.fragment_lbl = QLabel("ARCHON: 0/3")
        self.fragment_lbl.setFixedHeight(20)
        self.fragment_lbl.setStyleSheet(
            "color: #FF9F1C; font-weight: bold; font-size: 10px; padding: 1px 6px; "
            "border: 1px solid #593B10; border-radius: 3px; background-color: #1F1507;"
        )
        top_row.addWidget(self.fragment_lbl)

        root.addLayout(top_row)

        self.objective_lbl = QLabel("OBJECTIVE: Initializing bridge sensors...")
        self.objective_lbl.setStyleSheet("color: #C7D9EB; font-size: 11px;")
        self.objective_lbl.setWordWrap(True)
        self.objective_lbl.setMinimumHeight(24)
        root.addWidget(self.objective_lbl)

    def sync_state(self, state: ShipState) -> None:
        """Update 5-act pills, progress bar, campaign fragments, and active objective text."""
        de = state.language == "DE"
        complete = state.is_episode_complete()

        # Campaign fragment badge
        frag_color = "#39FF88" if state.campaign_victory else "#FF9F1C"
        frag_border = "#1F6B43" if state.campaign_victory else "#593B10"
        frag_bg = "#0C291C" if state.campaign_victory else "#1F1507"
        frag_tag = "★ ARCHON" if state.campaign_victory else "ARCHON"
        if state.campaign_fragments > state.campaign_target_fragments:
            extra = state.campaign_fragments - state.campaign_target_fragments
            frag_txt = f"{frag_tag}: {state.campaign_target_fragments}/{state.campaign_target_fragments} (+{extra})"
        else:
            frag_txt = f"{frag_tag}: {state.campaign_fragments}/{state.campaign_target_fragments}"
        self.fragment_lbl.setText(frag_txt)
        self.fragment_lbl.setStyleSheet(
            f"color: {frag_color}; font-weight: bold; font-size: 10px; padding: 1px 6px; "
            f"border: 1px solid {frag_border}; border-radius: 3px; background-color: {frag_bg};"
        )
        self.fragment_lbl.setToolTip(
            "Kampagnen-Hauptziel: Schließe 3 verschiedene Sektoren ab, um alle Archon-Fragmente zu sichern!"
            if de
            else "Campaign Goal: Complete 3 distinct sectors to secure all Archon Fragments!"
        )

        if state.free_play:
            for idx, pill in enumerate(self.act_pills):
                pill.setVisible(False)
            self.progress_bar.setVisible(False)
            self.ep_title_lbl.setText(
                f"FREIES SPIEL // ZUG {state.turn_count:02d}"
                if de
                else f"FREE PLAY // TURN {state.turn_count:02d}"
            )
            premise = state.custom_story or (
                "Offene Tiefraum-Erkundung — bestimme deinen eigenen Kurs."
                if de
                else "Open deep-space exploration — chart your own course."
            )
            self.objective_lbl.setText(f"SANDBOX: {premise[:140]}")
            self.objective_lbl.setStyleSheet("color: #A8C4DF; font-size: 11px;")
            return

        for idx, pill in enumerate(self.act_pills):
            pill.setVisible(True)
            act_num = idx + 1
            tip = ""
            if idx < len(state.act_titles):
                beat = state.act_beats[idx] if idx < len(state.act_beats) else ""
                tip = f"{state.act_titles[idx]}" + (f"\n{beat}" if beat else "")
            pill.setToolTip(tip)

            if complete or act_num < state.story_act:
                pill.setText(f"✓ {act_num}")
                pill.setStyleSheet(
                    "color: #39FF88; font-weight: bold; font-size: 10px; "
                    "border: 1px solid #1C5E3A; border-radius: 3px; background-color: #0B2618;"
                )
            elif act_num == state.story_act:
                pill.setText(f"▶ {act_num}")
                pill.setStyleSheet(
                    "color: #00E5FF; font-weight: bold; font-size: 10px; "
                    "border: 1px solid #00E5FF; border-radius: 3px; background-color: #0B2A3A;"
                )
            else:
                pill.setText(f"○ {act_num}")
                pill.setStyleSheet(
                    "color: #5C7794; font-size: 10px; "
                    "border: 1px solid #192A3D; border-radius: 3px; background-color: #080E17;"
                )

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(100 if complete else state.mission_progress)
        chunk_col = "#39FF88" if complete else ("#FF9F1C" if state.story_act >= 4 else "#00B8D4")
        self.progress_bar.setStyleSheet(
            "QProgressBar { background-color: #0A1420; border: 1px solid #1F344A; border-radius: 3px; "
            "color: #DCE7F2; font-size: 10px; font-weight: bold; text-align: center; } "
            f"QProgressBar::chunk {{ background-color: {chunk_col}; border-radius: 2px; }}"
        )

        ep_name = state.episode_title or (f"EPISODE {state.episode:02d}")
        self.ep_title_lbl.setText(f"EP{state.episode:02d}")
        self.ep_title_lbl.setToolTip(f"EP{state.episode:02d}: {ep_name} — {state.current_act_title()}")

        if complete:
            self.objective_lbl.setText(
                "★ EPISODE ABGESCHLOSSEN — Öffne 'STAR MAP' für Upgrades & Sprung in den nächsten Sektor!"
                if de
                else "★ EPISODE COMPLETE — Open 'STAR MAP' for upgrades & warp jump to the next sector!"
            )
            self.objective_lbl.setStyleSheet("color: #39FF88; font-weight: bold; font-size: 11px;")
        else:
            beat = state.current_act_beat() or state.custom_story or (
                "Untersuche die Sektor-Kontakte und triff taktische Entscheidungen."
                if de
                else "Investigate sector contacts and issue tactical bridge commands."
            )
            act_short = state.current_act_title().split("//")[-1].strip()
            prefix = f"{act_short} · ZIEL:" if de else f"{act_short} · OBJ:"
            self.objective_lbl.setText(f"{prefix} {beat[:140]}")
            self.objective_lbl.setToolTip(f"{state.current_act_title()}\n{beat}")
            self.objective_lbl.setStyleSheet("color: #DCE7F2; font-size: 11px;")


class CrewAvatarWidget(QWidget):
    """Procedural Retro-CRT vector portrait & voice-reactive waveform for the active speaker."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(40, 40)
        self._role: str = "STANDBY"
        self._speaking: bool = False
        self._entity_type: str = ""  # FEMALE | MALE | DROID
        self._alignment: str = ""  # HEROIC | PRAGMATIC | DARK
        self._phase: float = 0.0
        self._amp_provider: Callable[[], float] | None = None

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start(55)

    def set_voice_amplitude_provider(self, provider: Callable[[], float]) -> None:
        self._amp_provider = provider

    def set_speaker(
        self,
        role: str,
        speaking: bool,
        entity_type: str = "",
        alignment: str = "",
    ) -> None:
        self._role = (role or "STANDBY").upper()
        self._speaking = bool(speaking)
        self._entity_type = (entity_type or "").upper()
        self._alignment = (alignment or "").upper()
        self.update()

    def stop(self) -> None:
        if self._timer.isActive():
            self._timer.stop()

    def _on_tick(self) -> None:
        self._phase += 0.28 if self._speaking else 0.07
        if self.isVisible():
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())
        cx, cy = w * 0.5, h * 0.5

        colors = {
            "AI": QColor("#00E5FF"),
            "ENGINEERING": QColor("#FF9F1C"),
            "NAV": QColor("#39FF88"),
            "COMMS": QColor("#FF6B9D"),
            "STANDBY": QColor("#4C6680"),
        }
        col = colors.get(self._role, colors["STANDBY"])
        amp = 0.0
        if self._speaking:
            try:
                amp = float(self._amp_provider()) if self._amp_provider else 0.45
            except Exception:
                amp = 0.45
            amp = max(0.18, min(1.0, amp))

        # CRT bezel & phosphor background
        painter.fillRect(QRectF(0, 0, w, h), QColor("#050A12"))
        border_alpha = int(170 + 85 * amp) if self._speaking else 95
        painter.setPen(QPen(QColor(col.red(), col.green(), col.blue(), border_alpha), 1.4))
        painter.drawRoundedRect(QRectF(1, 1, w - 2, h - 2), 4, 4)

        # Role/entity-specific procedural vector portrait / emblem
        if self._entity_type == "DROID" and self._role in ("AI", "ENGINEERING", "NAV"):
            # Angular robotic chassis + optical sensor scanner (crimson eye if DARK!)
            eye_col = QColor("#FF3B5C") if self._alignment == "DARK" else col
            painter.setPen(QPen(col, 1.4))
            painter.setBrush(QColor(col.red(), col.green(), col.blue(), 26))
            painter.drawRoundedRect(QRectF(cx - 10, cy - 11, 20, 16), 2, 2)
            # Antenna ticks
            painter.drawLine(QPointF(cx - 5, cy - 11), QPointF(cx - 7, cy - 15))
            painter.drawLine(QPointF(cx + 5, cy - 11), QPointF(cx + 7, cy - 15))
            # Glowing robotic optical eye(s)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(eye_col.red(), eye_col.green(), eye_col.blue(), int(150 + 100 * amp)))
            if self._role == "AI":
                # HAL-style central optic lens
                painter.drawEllipse(QPointF(cx, cy - 3), 3.6 + 1.2 * amp, 3.6 + 1.2 * amp)
            else:
                # Dual droid optics + voice grille
                painter.drawRect(QRectF(cx - 6.5, cy - 6.5, 4.5, 3.2))
                painter.drawRect(QRectF(cx + 2.0, cy - 6.5, 4.5, 3.2))
                painter.setPen(QPen(col, 1.0))
                painter.drawLine(QPointF(cx - 5, cy + 1), QPointF(cx + 5, cy + 1))
        elif self._role == "AI":
            # Concentric neural core + pulsing iris (red iris if DARK!)
            iris_col = QColor("#FF3B5C") if self._alignment == "DARK" else col
            r_outer = 11.5 + 1.8 * amp * math.sin(self._phase * 2.0)
            painter.setPen(QPen(col, 1.3))
            painter.setBrush(QColor(col.red(), col.green(), col.blue(), 28))
            painter.drawEllipse(QPointF(cx, cy - 2), r_outer, r_outer)
            painter.setPen(QPen(iris_col, 1.1))
            painter.drawEllipse(QPointF(cx, cy - 2), 5.0 + 2.2 * amp, 5.0 + 2.2 * amp)
            painter.setBrush(iris_col)
            painter.drawEllipse(QPointF(cx, cy - 2), 2.2, 2.2)
        elif self._role == "ENGINEERING":
            # Industrial visor helmet silhouette
            painter.setPen(QPen(col, 1.4))
            painter.setBrush(QColor(col.red(), col.green(), col.blue(), 30))
            painter.drawRoundedRect(QRectF(cx - 10, cy - 12, 20, 17), 5, 5)
            # Visor slit
            painter.setBrush(QColor(col.red(), col.green(), col.blue(), int(110 + 120 * amp)))
            painter.drawRect(QRectF(cx - 7, cy - 7, 14, 4.5))
            # Shoulders
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawArc(QRectF(cx - 13, cy + 4, 26, 14), 0, 180 * 16)
        elif self._role == "NAV":
            # Tactical helm silhouette + orbital heading ring
            painter.setPen(QPen(col, 1.3))
            painter.setBrush(QColor(col.red(), col.green(), col.blue(), 28))
            painter.drawEllipse(QPointF(cx, cy - 5), 7.5, 8.0)
            painter.drawArc(QRectF(cx - 13, cy + 3, 26, 14), 0, 180 * 16)
            # Visor HUD line
            painter.setPen(QPen(col, 1.6))
            painter.drawLine(QPointF(cx - 5, cy - 5), QPointF(cx + 5, cy - 5))
            # Rotating orbital ticks
            ang = self._phase
            painter.drawPoint(QPointF(cx + math.cos(ang) * 14, cy - 2 + math.sin(ang) * 11))
        elif self._role == "COMMS":
            # Subspace radio waves + transmission node
            painter.setPen(QPen(col, 1.5))
            painter.setBrush(col)
            painter.drawEllipse(QPointF(cx, cy - 2), 2.5, 2.5)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for idx, r in enumerate((7.0, 11.5, 15.0)):
                a = int(170 * max(0.2, (0.5 + 0.5 * math.sin(self._phase * 2.2 - idx * 0.9))))
                painter.setPen(QPen(QColor(col.red(), col.green(), col.blue(), a), 1.2))
                painter.drawArc(QRectF(cx - r, cy - 2 - r, r * 2, r * 2), -45 * 16, 90 * 16)
                painter.drawArc(QRectF(cx - r, cy - 2 - r, r * 2, r * 2), 135 * 16, 90 * 16)
        else:
            # Standby reticle
            painter.setPen(QPen(col, 1.1))
            painter.drawEllipse(QPointF(cx, cy), 9.0, 9.0)
            painter.drawLine(QPointF(cx - 13, cy), QPointF(cx - 5, cy))
            painter.drawLine(QPointF(cx + 5, cy), QPointF(cx + 13, cy))
            painter.drawLine(QPointF(cx, cy - 13), QPointF(cx, cy - 5))
            painter.drawLine(QPointF(cx, cy + 5), QPointF(cx, cy + 13))

        # Bottom live voice-meter bars when speaking
        if self._speaking:
            bar_count = 6
            bw = 3.0
            gap = 2.0
            start_x = cx - (bar_count * (bw + gap) - gap) * 0.5
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(col)
            for i in range(bar_count):
                lvl = abs(math.sin(self._phase * 2.5 + i * 1.1)) * amp
                bh = max(2.0, lvl * 9.0)
                bx = start_x + i * (bw + gap)
                painter.drawRect(QRectF(bx, h - 3.0 - bh, bw, bh))

        # Subtle CRT scanlines
        painter.setPen(QPen(QColor(0, 0, 0, 42), 1))
        y = 2.0
        while y < h - 1:
            painter.drawLine(QPointF(1, y), QPointF(w - 1, y))
            y += 3.0
