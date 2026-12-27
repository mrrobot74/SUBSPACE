"""
SUBSPACE — Tactical Interactive Dialogs: FTL Node Star-Map, Signal Frequency Tuner & Blackbox Report.

Author: mr.robot (mr.robotic@googlemail.com)
"""

from __future__ import annotations

import math
import random
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSlider,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from core.ship_state import (
    BLACK_MARKET_SPECS,
    MISSION_SECTORS,
    ShipState,
    UPGRADE_SPECS,
    sector_display_brief,
    sector_display_name,
)


class _StarMapCanvas(QWidget):
    """Interactive FTL node-graph star map canvas."""

    sector_clicked = Signal(str)

    def __init__(self, state: ShipState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.selected_id = state.sector_id or str(MISSION_SECTORS[0]["id"])
        # Pick a connected neighbor by default if currently on a sector
        cur = next((s for s in MISSION_SECTORS if s["id"] == self.state.sector_id), MISSION_SECTORS[0])
        links = list(cur.get("links", []))
        if links:
            self.selected_id = str(links[0])
        self.setMinimumSize(620, 270)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._phase = 0.0
        self._node_rects: list[tuple[QPointF, str]] = []
        rng = random.Random(4707)
        self._stars = [(rng.random(), rng.random(), rng.uniform(0.7, 1.8)) for _ in range(70)]

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(45)

    def _tick(self) -> None:
        self._phase += 0.14
        self.update()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802
        if not self._timer.isActive():
            self._timer.start(45)
        super().showEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pos = event.position()
        for pt, sid in self._node_rects:
            dx = pos.x() - pt.x()
            dy = pos.y() - pt.y()
            if (dx * dx + dy * dy) <= 24.0 * 24.0:
                self.selected_id = sid
                self.sector_clicked.emit(sid)
                self.update()
                return
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = float(self.width())
        h = float(self.height())
        painter.fillRect(self.rect(), QColor("#060A0F"))

        # Subtle tactical grid & stars
        painter.setPen(QPen(QColor(22, 42, 62, 110), 1))
        for gx in range(1, 8):
            x = w * gx / 8.0
            painter.drawLine(QPointF(x, 0), QPointF(x, h))
        for gy in range(1, 5):
            y = h * gy / 5.0
            painter.drawLine(QPointF(0, y), QPointF(w, y))

        painter.setPen(Qt.PenStyle.NoPen)
        for sx, sy, sr in self._stars:
            alpha = int(85 + 75 * math.sin(self._phase + sx * 12.0))
            painter.setBrush(QColor(180, 220, 255, max(30, min(180, alpha))))
            painter.drawEllipse(QPointF(sx * w, sy * h), sr, sr)

        sec_by_id = {str(s["id"]): s for s in MISSION_SECTORS}
        cur_sec = sec_by_id.get(self.state.sector_id, MISSION_SECTORS[0])
        cur_links = set(str(x) for x in cur_sec.get("links", []))

        def _pt(sec: dict[str, Any]) -> QPointF:
            return QPointF(32.0 + float(sec["x"]) * (w - 64.0), 28.0 + float(sec["y"]) * (h - 56.0))

        # Draw warp corridors
        drawn_edges: set[tuple[str, str]] = set()
        for sec in MISSION_SECTORS:
            s_id = str(sec["id"])
            p1 = _pt(sec)
            for tgt_id in sec.get("links", []):
                edge = (min(s_id, tgt_id), max(s_id, tgt_id))
                if edge in drawn_edges or tgt_id not in sec_by_id:
                    continue
                drawn_edges.add(edge)
                p2 = _pt(sec_by_id[tgt_id])
                is_active_route = (
                    (s_id == self.state.sector_id and tgt_id == self.selected_id)
                    or (tgt_id == self.state.sector_id and s_id == self.selected_id)
                )
                is_reachable = self.state.sector_id in (s_id, tgt_id)
                if is_active_route:
                    pen = QPen(QColor("#00E5FF"), 2.4)
                elif is_reachable:
                    pen = QPen(QColor(57, 255, 136, 155), 1.6, Qt.PenStyle.DashLine)
                else:
                    pen = QPen(QColor(52, 82, 112, 120), 1.1)
                painter.setPen(pen)
                painter.drawLine(p1, p2)

        # Draw nodes
        self._node_rects.clear()
        tag_colors = {
            "NEBULA": QColor("#00E5FF"),
            "WRECKAGE": QColor("#FF9F1C"),
            "ANOMALY": QColor("#C36EFF"),
            "OUTPOST": QColor("#39FF88"),
            "HAZARD": QColor("#FF3B5C"),
            "ALIEN": QColor("#FF6B9D"),
            "QUARANTINE": QColor("#FFC83D"),
        }
        painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))

        for sec in MISSION_SECTORS:
            sid = str(sec["id"])
            pt = _pt(sec)
            self._node_rects.append((pt, sid))
            tag = str(sec.get("tag", "SECTOR"))
            col = tag_colors.get(tag, QColor("#00E5FF"))
            is_current = sid == self.state.sector_id
            is_selected = sid == self.selected_id
            is_linked = sid in cur_links
            visited = sid in self.state.sectors_visited
            completed = sid in self.state.sectors_completed
            danger = max(1, min(3, int(sec.get("danger", 1))))

            if is_current:
                pulse_r = 15.0 + 3.0 * math.sin(self._phase * 1.5)
                painter.setPen(QPen(QColor("#00E5FF"), 1.6))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(pt, pulse_r, pulse_r)

            if is_selected:
                painter.setPen(QPen(QColor("#FF9F1C"), 2.2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(pt, 13.0, 13.0)

            painter.setPen(QPen(col if (is_linked or is_current) else QColor("#56708A"), 1.8))
            fill = QColor(col.red(), col.green(), col.blue(), 190 if (is_current or is_selected) else 80)
            painter.setBrush(fill)
            painter.drawEllipse(pt, 7.5, 7.5)

            if completed:
                painter.setPen(QColor("#39FF88"))
                painter.drawText(QRectF(pt.x() + 8, pt.y() - 13, 14, 14), Qt.AlignmentFlag.AlignCenter, "✓")
            elif visited and not is_current:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#39FF88"))
                painter.drawEllipse(QPointF(pt.x() + 7, pt.y() - 7), 2.5, 2.5)

            short_name = str(sec["de"] if self.state.language == "DE" else sec["en"]).split("(")[0].strip()
            painter.setPen(QColor("#E8F1FA") if (is_linked or is_selected or is_current) else QColor("#7A93AC"))
            painter.drawText(QRectF(pt.x() - 75, pt.y() + 12, 150, 14), Qt.AlignmentFlag.AlignCenter, short_name[:22])
            painter.setPen(col)
            stars = "★" * danger
            badge = f"[{tag} {stars}]" + (" *" if is_current else "")
            painter.drawText(QRectF(pt.x() - 72, pt.y() - 25, 144, 12), Qt.AlignmentFlag.AlignCenter, badge)


class StarMapDialog(QDialog):
    """FTL-inspired Visual Star-Map, Warp Route Planner & Salvage Upgrade Hangar."""

    def __init__(self, state: ShipState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.selected_sector_id: str | None = None
        self.selected_fuel_cost: int = 0
        self.resupply_checked = True
        self.setWindowTitle("SUBSPACE // TACTICAL STAR-MAP & HANGAR")
        self.setMinimumSize(700, 560)
        self.setModal(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QLabel("TACTICAL STAR-MAP // CLICK DESTINATION NODE TO PLOT WARP VECTOR")
        hdr.setObjectName("SectionHeader")
        root.addWidget(hdr)

        de = state.language == "DE"
        frag_status = (
            f"★ KAMPAGNEN-ZIEL ERREICHT ({state.campaign_fragments}/{state.campaign_target_fragments} Archon-Fragmente)!"
            if (state.campaign_victory and de)
            else (
                f"★ CAMPAIGN GOAL COMPLETE ({state.campaign_fragments}/{state.campaign_target_fragments} Archon Fragments)!"
                if state.campaign_victory
                else (
                    f"KAMPAGNEN-HAUPTZIEL: {state.campaign_fragments}/{state.campaign_target_fragments} Archon-Sektorfragmente sichern  |  "
                    f"RUF-BONI: FLEET {state.reputation.get('FLEET', 0)} (Depot) · SYN {state.reputation.get('SYNDICATE', 0)} (Hangar) · SCI {state.reputation.get('SCIENCE', 0)} (Artefakte)"
                    if de
                    else f"CAMPAIGN GOAL: Secure {state.campaign_fragments}/{state.campaign_target_fragments} Archon Fragments  |  "
                    f"FACTION BONUSES: FLEET {state.reputation.get('FLEET', 0)} (Depot) · SYN {state.reputation.get('SYNDICATE', 0)} (Hangar) · SCI {state.reputation.get('SCIENCE', 0)} (Artifacts)"
                )
            )
        )
        camp_lbl = QLabel(frag_status)
        camp_lbl.setStyleSheet(
            "color: #39FF88; font-weight: bold; font-size: 11px; padding: 4px 8px; "
            "border: 1px solid #1E613D; border-radius: 3px; background-color: #092115;"
            if state.campaign_victory
            else "color: #FF9F1C; font-weight: bold; font-size: 11px; padding: 4px 8px; "
            "border: 1px solid #593B10; border-radius: 3px; background-color: #1F1507;"
        )
        root.addWidget(camp_lbl)

        cur_lbl = QLabel(
            f"CURRENT POSITION: {state.sector}  |  FUEL: {state.fuel}%  |  SALVAGE: {state.salvage}"
        )
        cur_lbl.setObjectName("MetaValue")
        root.addWidget(cur_lbl)

        self.canvas = _StarMapCanvas(state)
        self.canvas.sector_clicked.connect(self._on_node_selected)
        root.addWidget(self.canvas)

        self.brief_lbl = QLabel()
        self.brief_lbl.setObjectName("MetaMuted")
        self.brief_lbl.setWordWrap(True)
        root.addWidget(self.brief_lbl)

        self.resupply_chk = QCheckBox(
            "Feldreparatur & Vorräte beim Sektor-Sprung (+25 Hülle, +30 Energie, +25 Treibstoff)"
            if state.language == "DE"
            else "Field resupply during warp transit (+25 Hull, +30 Energy, +25 Fuel)"
        )
        self.resupply_chk.setChecked(True)
        root.addWidget(self.resupply_chk)

        # Outpost / Field Resupply Salvage Trades
        trade_hdr = QLabel("EMERGENCY FIELD DEPOT (TRADE SALVAGE)")
        trade_hdr.setObjectName("SectionHeader")
        root.addWidget(trade_hdr)

        trade_row = QHBoxLayout()
        self._trade_btns: dict[str, QPushButton] = {}
        trade_items = (
            ("PATCH_HULL", "HÜLLEN-PATCH +25 (12)" if state.language == "DE" else "HULL PATCH +25 (12)"),
            ("FUEL_CELLS", "DEUTERIUM +25% (10)" if state.language == "DE" else "FUEL CELLS +25% (10)"),
            ("STRESS_RELIEF", "CREW-PAUSE -25% (10)" if state.language == "DE" else "CREW R&R -25% (10)"),
            ("TORPEDO_PACK", "TORPEDOS +2 (14)" if state.language == "DE" else "TORPEDOES +2 (14)"),
        )
        for tid, tlabel in trade_items:
            tbtn = QPushButton(tlabel)
            tbtn.clicked.connect(lambda _=False, k=tid: self._on_trade(k))
            self._trade_btns[tid] = tbtn
            trade_row.addWidget(tbtn)
        root.addLayout(trade_row)

        # Permanent 6-Upgrade Ship Hangar
        up_hdr = QLabel("SHIP UPGRADE HANGAR (SALVAGE)")
        up_hdr.setObjectName("SectionHeader")
        root.addWidget(up_hdr)

        self.salvage_lbl = QLabel()
        self.salvage_lbl.setObjectName("MetaValue")
        root.addWidget(self.salvage_lbl)

        up_grid = QGridLayout()
        up_grid.setSpacing(6)
        self._up_buttons: dict[str, QPushButton] = {}
        for idx, (uid, spec) in enumerate(UPGRADE_SPECS.items()):
            label = str(spec["de"] if state.language == "DE" else spec["en"])
            cost = int(spec["cost"])
            ubtn = QPushButton(f"{label} ({cost})")
            ubtn.clicked.connect(lambda _=False, k=uid: self._on_buy_upgrade(k))
            self._up_buttons[uid] = ubtn
            up_grid.addWidget(ubtn, idx // 3, idx % 3)
        root.addLayout(up_grid)

        # Illegal Syndicate Black Market (visible in 18+ Grimdark Mode)
        self._bm_buttons: dict[str, QPushButton] = {}
        if state.mature_mode:
            bm_hdr = QLabel("☠ BLACK MARKET // SYNDICATE UNDERWORLD (18+)")
            bm_hdr.setStyleSheet("color: #FF3B5C; font-weight: bold; font-size: 11px; letter-spacing: 1px;")
            root.addWidget(bm_hdr)

            bm_row = QHBoxLayout()
            bm_row.setSpacing(6)
            for bid, bspec in BLACK_MARKET_SPECS.items():
                blbl = str(bspec["de"] if state.language == "DE" else bspec["en"]).split("(")[0].strip()
                bcost = int(bspec["cost"])
                bbtn = QPushButton(f"☠ {blbl} ({bcost})")
                bbtn.setToolTip(str(bspec["de"] if state.language == "DE" else bspec["en"]))
                bbtn.setStyleSheet("border-color: #8A1E33; color: #FF99AA; font-size: 11px;")
                bbtn.clicked.connect(lambda _=False, k=bid: self._on_buy_black_market(k))
                self._bm_buttons[bid] = bbtn
                bm_row.addWidget(bbtn)
            root.addLayout(bm_row)

        self._refresh_hangar()
        self._on_node_selected(self.canvas.selected_id)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("CANCEL")
        cancel_btn.clicked.connect(self.reject)
        self.jump_btn = QPushButton("ENGAGE WARP JUMP")
        self.jump_btn.setObjectName("PrimaryActionBtn")
        self.jump_btn.clicked.connect(self._on_jump)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self.jump_btn)
        root.addLayout(btn_row)

    def _calc_jump_cost(self, target_sid: str) -> tuple[int, bool]:
        cur = next((s for s in MISSION_SECTORS if s["id"] == self.state.sector_id), MISSION_SECTORS[0])
        tgt = next((s for s in MISSION_SECTORS if s["id"] == target_sid), MISSION_SECTORS[0])
        is_linked = target_sid in cur.get("links", [])
        base_cost = int(tgt.get("fuel_cost", 15))
        if target_sid == self.state.sector_id:
            return 8, True
        return (base_cost if is_linked else base_cost + 10), is_linked

    def _on_node_selected(self, sid: str) -> None:
        sec = next((s for s in MISSION_SECTORS if s["id"] == sid), MISSION_SECTORS[0])
        cost, is_linked = self._calc_jump_cost(sid)
        lang = self.state.language
        route_note = (
            ("DIREKTE WARP-ROUTE" if is_linked else "LANGSTRECKEN-NOTSPRUNG (+10 Treibstoff)")
            if lang == "DE"
            else (
                ("BEZPOŚREDNI KORYTARZ WARP" if is_linked else "SKOK AWARYJNY (+10 Paliwa)")
                if lang == "PL"
                else ("DIRECT CORRIDOR" if is_linked else "LONG-RANGE EMERGENCY JUMP (+10 Fuel)")
            )
        )
        brief = sector_display_brief(sec, lang)
        title = sector_display_name(sec, lang)
        danger = max(1, min(3, int(sec.get("danger", 1))))
        done_tag = (
            (" [✓ ABGESCHLOSSEN]" if lang == "DE" else (" [✓ UKOŃCZONO]" if lang == "PL" else " [✓ COMPLETED]"))
            if sid in self.state.sectors_completed
            else ""
        )
        self.brief_lbl.setText(
            f"[{sec['tag']} {'★' * danger}]{done_tag} {title} — {route_note} (-{cost}% FUEL)\n{brief}"
        )
        if hasattr(self, "jump_btn"):
            self.jump_btn.setText(
                f"SKOK WARP (-{cost}% PALIWA)" if lang == "PL" else f"ENGAGE WARP JUMP (-{cost}% FUEL)"
            )

    def _refresh_hangar(self) -> None:
        lang = self.state.language
        de = lang == "DE"
        pl = lang == "PL"
        self.salvage_lbl.setText(
            f"VERFÜGBARES BERGUNGSSGUT: {self.state.salvage}  |  HÜLLE: {self.state.hull}/{self.state.max_hull}  |  FUEL: {self.state.fuel}%  |  STRESS: {self.state.crew_stress}%"
            if de
            else (
                f"DOSTĘPNY ZŁOM: {self.state.salvage}  |  KADŁUB: {self.state.hull}/{self.state.max_hull}  |  PALIWO: {self.state.fuel}%  |  STRES: {self.state.crew_stress}%"
                if pl
                else f"AVAILABLE SALVAGE: {self.state.salvage}  |  HULL: {self.state.hull}/{self.state.max_hull}  |  FUEL: {self.state.fuel}%  |  STRESS: {self.state.crew_stress}%"
            )
        )
        for uid, btn in self._up_buttons.items():
            spec = UPGRADE_SPECS[uid]
            cost = self.state.upgrade_cost(uid)
            base_cost = int(spec["cost"])
            label = str(spec["de"] if self.state.language == "DE" else spec["en"])
            installed = uid in self.state.upgrades
            affordable = self.state.salvage >= cost
            btn.setEnabled(not installed and affordable)
            disc_tag = f"{cost}*" if cost != base_cost else f"{cost}"
            btn.setText(f"{label} [OK]" if installed else f"{label} ({disc_tag})")

        c_hull = self.state.resupply_cost("PATCH_HULL")
        c_fuel = self.state.resupply_cost("FUEL_CELLS")
        c_str = self.state.resupply_cost("STRESS_RELIEF")
        c_torp = self.state.resupply_cost("TORPEDO_PACK")
        de = self.state.language == "DE"
        self._trade_btns["PATCH_HULL"].setText(f"HÜLLEN-PATCH +25 ({c_hull})" if de else f"HULL PATCH +25 ({c_hull})")
        self._trade_btns["FUEL_CELLS"].setText(f"DEUTERIUM +25% ({c_fuel})" if de else f"FUEL CELLS +25% ({c_fuel})")
        self._trade_btns["STRESS_RELIEF"].setText(f"CREW-PAUSE -25% ({c_str})" if de else f"CREW R&R -25% ({c_str})")
        self._trade_btns["TORPEDO_PACK"].setText(
            f"TORPEDOS +2 [{self.state.torpedoes}/{self.state.max_torpedoes}] ({c_torp})"
            if de
            else f"TORPEDOES +2 [{self.state.torpedoes}/{self.state.max_torpedoes}] ({c_torp})"
        )
        self._trade_btns["PATCH_HULL"].setEnabled(self.state.salvage >= c_hull and self.state.hull < self.state.max_hull)
        self._trade_btns["FUEL_CELLS"].setEnabled(self.state.salvage >= c_fuel and self.state.fuel < 100)
        self._trade_btns["STRESS_RELIEF"].setEnabled(
            self.state.salvage >= c_str and (self.state.crew_stress > 0 or self.state.crew_loyalty < 100)
        )
        self._trade_btns["TORPEDO_PACK"].setEnabled(
            self.state.salvage >= c_torp and self.state.torpedoes < self.state.max_torpedoes
        )
        for bid, bbtn in self._bm_buttons.items():
            bspec = BLACK_MARKET_SPECS[bid]
            bcost = int(bspec["cost"])
            if self.state.reputation.get("SYNDICATE", 0) >= 3:
                bcost = max(6, int(round(bcost * 0.80)))
            blbl = str(bspec["de"] if de else bspec["en"]).split("(")[0].strip()
            installed = (not bool(bspec.get("consumable", False))) and (bid in self.state.black_market_tech)
            bbtn.setText(f"☠ {blbl} [OK]" if installed else f"☠ {blbl} ({bcost})")
            bbtn.setEnabled(not installed and self.state.salvage >= bcost)

    def _on_buy_black_market(self, item_id: str) -> None:
        ok, msg = self.state.buy_black_market(item_id)
        if ok:
            self.state.add_memory_fact(msg)
            self._refresh_hangar()

    def _on_trade(self, kind: str) -> None:
        if self.state.buy_resupply(kind):
            self._refresh_hangar()

    def _on_buy_upgrade(self, uid: str) -> None:
        if self.state.apply_upgrade(uid):
            self._refresh_hangar()

    def _on_jump(self) -> None:
        self.selected_sector_id = self.canvas.selected_id
        cost, _ = self._calc_jump_cost(self.selected_sector_id)
        self.selected_fuel_cost = cost
        self.resupply_checked = self.resupply_chk.isChecked()
        self.accept()


class _WaveScopeCanvas(QWidget):
    """Dual-waveform comparison oscilloscope for the Signal Tuning minigame."""

    def __init__(self, target_freq: float, target_phase: float, target_harm: int, parent=None) -> None:
        super().__init__(parent)
        self.target_freq = target_freq
        self.target_phase = target_phase
        self.target_harm = target_harm
        self.player_freq = 45.0
        self.player_phase = 90.0
        self.player_harm = 1
        self._tick_phase = 0.0
        self.setMinimumHeight(170)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(35)

    def _tick(self) -> None:
        self._tick_phase += 0.10
        self.update()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802
        if not self._timer.isActive():
            self._timer.start(35)
        super().showEvent(event)

    def match_percent(self) -> int:
        freq_err = abs(self.player_freq - self.target_freq) / 90.0
        raw_p = abs((self.player_phase - self.target_phase + 180.0) % 360.0 - 180.0) / 180.0
        harm_err = 0.0 if self.player_harm == self.target_harm else 0.18
        score = max(0.0, 1.0 - (freq_err * 0.65 + raw_p * 0.45 + harm_err))
        return int(round(score * 100))

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = float(self.width())
        h = float(self.height())
        painter.fillRect(self.rect(), QColor("#060A0F"))

        mid = h / 2.0
        painter.setPen(QPen(QColor(30, 55, 78, 130), 1, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(0, mid), QPointF(w, mid))

        def _draw_wave(freq: float, phase_deg: float, harm: int, col: QColor, width_px: float) -> None:
            path = QPainterPath()
            steps = max(80, int(w / 3))
            p_rad = math.radians(phase_deg)
            omega = (freq / 100.0) * 14.0
            for i in range(steps + 1):
                t = i / steps
                x = t * w
                y_val = math.sin(t * omega + p_rad + self._tick_phase)
                if harm > 1:
                    y_val = 0.72 * y_val + 0.28 * math.sin(t * omega * harm - self._tick_phase * 1.4)
                y = mid + y_val * (h * 0.36)
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            painter.setPen(QPen(col, width_px))
            painter.drawPath(path)

        _draw_wave(self.target_freq, self.target_phase, self.target_harm, QColor(255, 110, 180, 195), 2.0)
        match = self.match_percent()
        player_col = QColor("#39FF88") if match >= 88 else QColor("#00E5FF")
        _draw_wave(self.player_freq, self.player_phase, self.player_harm, player_col, 2.2)


class SignalTuningDialog(QDialog):
    """Interactive Subspace Signal Resonance & Frequency-Alignment Minigame."""

    def __init__(self, target_label: str, language: str = "DE", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.language = language
        self.target_label = target_label
        self.match_pct = 0
        self.setWindowTitle("SUBSPACE // FREQUENCY RESONANCE TUNER")
        self.setMinimumWidth(520)
        self.setModal(True)

        rng = random.Random()
        t_freq = float(rng.randint(20, 88))
        t_phase = float(rng.randint(20, 320))
        t_harm = rng.randint(1, 3)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QLabel(
            f"SUBRAUM-FREQUENZABGLEICH // {target_label}"
            if language == "DE"
            else f"SUBSPACE RESONANCE TUNER // {target_label}"
        )
        hdr.setObjectName("SectionHeader")
        root.addWidget(hdr)

        hint = QLabel(
            "Synchronisiere die cyanfarbene Trägerwelle auf das rosafarbene Anomalie-Signal (>= 88% Resonanz)."
            if language == "DE"
            else "Align the cyan carrier wave with the magenta anomaly waveform (>= 88% resonance)."
        )
        hint.setObjectName("MetaMuted")
        hint.setWordWrap(True)
        root.addWidget(hint)

        self.scope = _WaveScopeCanvas(t_freq, t_phase, t_harm)
        root.addWidget(self.scope)

        self.match_bar = QProgressBar()
        self.match_bar.setRange(0, 100)
        self.match_bar.setObjectName("EnergyBar")
        root.addWidget(self.match_bar)

        # Sliders: Frequency, Phase, Harmonic
        self.freq_slider = QSlider(Qt.Orientation.Horizontal)
        self.freq_slider.setRange(10, 100)
        self.freq_slider.setValue(45)
        self.freq_val = QLabel("45 Hz")
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("FREQ:"))
        r1.addWidget(self.freq_slider, 1)
        r1.addWidget(self.freq_val)
        root.addLayout(r1)

        self.phase_slider = QSlider(Qt.Orientation.Horizontal)
        self.phase_slider.setRange(0, 360)
        self.phase_slider.setValue(90)
        self.phase_val = QLabel("90°")
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("PHASE:"))
        r2.addWidget(self.phase_slider, 1)
        r2.addWidget(self.phase_val)
        root.addLayout(r2)

        self.harm_slider = QSlider(Qt.Orientation.Horizontal)
        self.harm_slider.setRange(1, 3)
        self.harm_slider.setValue(1)
        self.harm_val = QLabel("x1")
        r3 = QHBoxLayout()
        r3.addWidget(QLabel("HARMONIC:"))
        r3.addWidget(self.harm_slider, 1)
        r3.addWidget(self.harm_val)
        root.addLayout(r3)

        self.freq_slider.valueChanged.connect(self._update_match)
        self.phase_slider.valueChanged.connect(self._update_match)
        self.harm_slider.valueChanged.connect(self._update_match)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("ABORT")
        cancel_btn.clicked.connect(self.reject)
        self.lock_btn = QPushButton("LOCK & DECODE SIGNAL")
        self.lock_btn.setObjectName("PrimaryActionBtn")
        self.lock_btn.clicked.connect(self.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self.lock_btn)
        root.addLayout(btn_row)

        self._update_match()

    def _update_match(self) -> None:
        self.scope.player_freq = float(self.freq_slider.value())
        self.scope.player_phase = float(self.phase_slider.value())
        self.scope.player_harm = int(self.harm_slider.value())
        self.freq_val.setText(f"{int(self.scope.player_freq)} Hz")
        self.phase_val.setText(f"{int(self.scope.player_phase)}°")
        self.harm_val.setText(f"x{self.scope.player_harm}")
        self.match_pct = self.scope.match_percent()
        self.match_bar.setValue(self.match_pct)
        self.match_bar.setFormat(f"RESONANCE LOCK: {self.match_pct}%")
        locked = self.match_pct >= 88
        self.lock_btn.setEnabled(locked)
        self.lock_btn.setText(
            "RESONANZ-LOCK BESTÄTIGEN (+12 SALVAGE)"
            if locked and self.language == "DE"
            else ("CONFIRM RESONANCE LOCK (+12 SALVAGE)" if locked else f"NEED >= 88% ({self.match_pct}%)")
        )
        self.scope.update()


class BlackboxReportDialog(QDialog):
    """Cassette-Futurism Blackbox Post-Mortem / Mission Telemetry Report."""

    def __init__(self, state: ShipState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.action_choice = "CLOSE"
        de = state.language == "DE"
        lost = state.is_destroyed_or_stranded()

        self.setWindowTitle("SUBSPACE // BLACKBOX RECORDER & MISSION REPORT")
        self.setMinimumSize(560, 480)
        self.setModal(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        title = QLabel(
            ("BLACKBOX-PROTOKOLL // SCHIFFSVERLUST" if lost else "BLACKBOX-PROTOKOLL // EINSATZBERICHT")
            if de
            else ("BLACKBOX RECORDER // VESSEL LOST" if lost else "BLACKBOX RECORDER // MISSION SUMMARY")
        )
        title.setObjectName("SectionHeader")
        root.addWidget(title)

        stats_frame = QFrame()
        stats_frame.setObjectName("PanelCard")
        grid = QGridLayout(stats_frame)
        grid.setSpacing(6)
        pl = state.language == "PL"
        rows = [
            ("VESSEL:", f"{state.ship_name} ({state.ship_class_id.upper()})"),
            ("SECTOR:", state.sector),
            ("EPISODE / TURNS:", f"EP{state.episode:02d}  |  {state.total_turns} {'Züge' if de else ('tur' if pl else 'turns')}"),
            ("CREW RANK / XP:", f"{state.crew_rank_title()}  ({state.crew_xp} XP)"),
            ("SECTORS / ARCHON:", f"{len(state.sectors_visited)} {'besucht' if de else ('odwiedzonych' if pl else 'visited')}  |  Archon {state.campaign_fragments}/{state.campaign_target_fragments}"),
            ("COMBAT / CRISES:", f"{state.hostiles_destroyed} {'zerstört' if de else ('zniszczonych' if pl else 'destroyed')}  |  {state.crises_averted} {'Krisen' if de else ('kryzysów' if pl else 'crises')}  |  {state.signals_decoded} {'Signale' if de else ('sygnałów' if pl else 'signals')}"),
            ("UPGRADES:", ", ".join(state.upgrades) if state.upgrades else ("Keine" if de else ("Brak" if pl else "None"))),
            ("REPUTATION:", f"FLT {state.reputation.get('FLEET', 0)} | SYN {state.reputation.get('SYNDICATE', 0)} | SCI {state.reputation.get('SCIENCE', 0)}"),
        ]
        for r, (k, v) in enumerate(rows):
            kl = QLabel(k)
            kl.setObjectName("MetaMuted")
            vl = QLabel(v)
            vl.setObjectName("MetaValue")
            grid.addWidget(kl, r, 0)
            grid.addWidget(vl, r, 1)
        root.addWidget(stats_frame)

        mem_hdr = QLabel("PERSISTENT CAMPAIGN MEMORY & KEY EVENTS" if not de else "GESPEICHERTE MISSIONS-ERINNERUNGEN")
        mem_hdr.setObjectName("SectionHeader")
        root.addWidget(mem_hdr)

        view = QTextBrowser()
        view.setObjectName("TranscriptView")
        facts_html = (
            "<br>".join(f"• {f}" for f in state.memory_facts)
            if state.memory_facts
            else ("Keine Langzeit-Einträge vorhanden." if de else "No permanent memory entries recorded.")
        )
        log_html = "<br>".join(state.log_history) if state.log_history else ""
        view.setHtml(f"<div style='color:#DCE7F2;'>{facts_html}<hr>{log_html}</div>")
        root.addWidget(view, 1)

        btn_row = QHBoxLayout()
        export_btn = QPushButton("EXPORT LOGBOOK")
        export_btn.clicked.connect(lambda: self._finish("EXPORT"))
        pdf_btn = QPushButton("EXPORT PDF")
        pdf_btn.setStyleSheet("border-color: #00E5FF; color: #00E5FF;")
        pdf_btn.setToolTip("Formatiertes Sternenflotten-Missionsdossier als PDF exportieren")
        pdf_btn.clicked.connect(lambda: self._finish("EXPORT_PDF"))
        relaunch_btn = QPushButton("NEW MISSION")
        relaunch_btn.setObjectName("PrimaryActionBtn")
        relaunch_btn.clicked.connect(lambda: self._finish("NEW"))
        close_btn = QPushButton("CLOSE")
        close_btn.clicked.connect(lambda: self._finish("CLOSE"))
        btn_row.addWidget(export_btn)
        btn_row.addWidget(pdf_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(close_btn)
        btn_row.addWidget(relaunch_btn)
        root.addLayout(btn_row)

    def _finish(self, action: str) -> None:
        self.action_choice = action
        self.accept()


class EpisodeDebriefDialog(QDialog):
    """Tactical Episode Debriefing & Campaign Endgame Victory Modal."""

    def __init__(
        self,
        state: ShipState,
        rewards: dict[str, Any],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.action_choice: str = "STAY"
        de = state.language == "DE"
        camp_win = bool(rewards.get("campaign_victory", False))

        self.setWindowTitle(
            ("SUBSPACE // KAMPAGNEN-SIEG!" if camp_win else "SUBSPACE // EPISODEN-ABSCHLUSSBERICHT")
            if de
            else ("SUBSPACE // CAMPAIGN VICTORY!" if camp_win else "SUBSPACE // EPISODE DEBRIEFING")
        )
        self.setMinimumSize(540, 410)
        self.setModal(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        ep_title = state.episode_title or f"EPISODE {state.episode:02d}"
        hdr_txt = (
            f"★ KAMPAGNEN-TRIUMPH // ALLE ARCHON-FRAGMENTE GESICHERT!"
            if (camp_win and de)
            else (
                "★ CAMPAIGN VICTORY // ALL ARCHON FRAGMENTS SECURED!"
                if camp_win
                else (
                    f"★ EPISODE {state.episode:02d} ABGESCHLOSSEN // {ep_title}"
                    if de
                    else f"★ EPISODE {state.episode:02d} COMPLETE // {ep_title}"
                )
            )
        )
        hdr = QLabel(hdr_txt)
        hdr.setStyleSheet(
            "color: #39FF88; font-size: 16px; font-weight: bold; letter-spacing: 1px;"
            if camp_win
            else "color: #00E5FF; font-size: 15px; font-weight: bold; letter-spacing: 1px;"
        )
        hdr.setWordWrap(True)
        root.addWidget(hdr)

        sub = QLabel(
            f"SCHIFF: {state.ship_name}  |  SEKTOR: {state.sector}  |  ZÜGE: {state.turn_count}"
            if de
            else f"VESSEL: {state.ship_name}  |  SECTOR: {state.sector}  |  TURNS: {state.turn_count}"
        )
        sub.setObjectName("MetaValue")
        root.addWidget(sub)

        # Rewards card
        card = QFrame()
        card.setObjectName("PanelCard")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(12, 10, 12, 10)
        c_lay.setSpacing(6)

        rew_hdr = QLabel("MISSIONS-BELOHNUNGEN & KAMPAGNEN-FORTSCHRITT" if de else "MISSION REWARDS & CAMPAIGN PROGRESS")
        rew_hdr.setObjectName("SectionHeader")
        c_lay.addWidget(rew_hdr)

        salv = int(rewards.get("salvage_bonus", 15))
        relief = int(rewards.get("stress_relief", 15))
        frag_txt = (
            "+1 Archon-Sektorfragment gesichert!"
            if (rewards.get("fragment_gained") and de)
            else (
                "+1 Archon Sector Fragment secured!"
                if rewards.get("fragment_gained")
                else ("Sektor bereits kartiert." if de else "Sector already charted.")
            )
        )
        rew_lbl = QLabel(
            f"• +{salv} Salvage   • -{relief}% Crew-Stress   • +1 FLEET Reputation\n"
            f"• {frag_txt}"
        )
        rew_lbl.setStyleSheet("color: #39FF88; font-weight: bold; font-size: 12px;")
        c_lay.addWidget(rew_lbl)

        frag_bar = QProgressBar()
        frag_bar.setRange(0, max(1, state.campaign_target_fragments))
        frag_bar.setValue(min(state.campaign_target_fragments, state.campaign_fragments))
        frag_bar.setFormat(
            f"ARCHON-FRAGMENTE: {state.campaign_fragments} / {state.campaign_target_fragments}"
            if de
            else f"ARCHON FRAGMENTS: {state.campaign_fragments} / {state.campaign_target_fragments}"
        )
        c_lay.addWidget(frag_bar)
        root.addWidget(card)

        summary_view = QTextBrowser()
        summary_view.setObjectName("TranscriptView")
        recent_logs = "<br>".join(state.log_history[-4:]) if state.log_history else ""
        premise_html = f"<b style='color:#FF9F1C;'>{state.custom_story}</b><br><br>" if state.custom_story else ""
        camp_note = (
            (
                "<br><br><b style='color:#39FF88;'>Das Subraum-Tor wurde stabilisiert! "
                "Du kannst die Galaxie im Endlos-Modus weiter erkunden oder im Report dein Logbuch sichern.</b>"
                if de
                else "<br><br><b style='color:#39FF88;'>The Subspace Gate has been stabilized! "
                "You may keep exploring in endless campaign mode or export your logbook.</b>"
            )
            if camp_win
            else ""
        )
        summary_view.setHtml(f"<div style='color:#DCE7F2;'>{premise_html}{recent_logs}{camp_note}</div>")
        root.addWidget(summary_view, 1)

        btn_row = QHBoxLayout()
        stay_btn = QPushButton("IM SEKTOR BLEIBEN" if de else "STAY IN SECTOR")
        stay_btn.clicked.connect(lambda: self._finish("STAY"))
        starmap_btn = QPushButton("STAR MAP: NÄCHSTER SEKTOR" if de else "STAR MAP: NEXT SECTOR")
        starmap_btn.setObjectName("PrimaryActionBtn")
        starmap_btn.clicked.connect(lambda: self._finish("STARMAP"))
        btn_row.addWidget(stay_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(starmap_btn)
        root.addLayout(btn_row)

    def _finish(self, action: str) -> None:
        self.action_choice = action
        self.accept()


class HackTargetDialog(QDialog):
    """Fast 15-second Subspace Firewall / 3x3 Hex-Matrix Cyber-Breach Minigame."""

    def __init__(self, target_label: str, language: str = "DE", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.language = language
        self.de = language == "DE"
        self.target_label = target_label
        self.setWindowTitle(
            "SUBSPACE // CYBER-BREACH & SYSTEM-OVERRIDE"
            if self.de
            else "SUBSPACE // CYBER-BREACH & FIREWALL OVERRIDE"
        )
        self.setMinimumSize(420, 360)
        self.setModal(True)

        hex_pool = ["A7", "3F", "C9", "5E", "B4", "8D", "1A", "E2", "7C", "F0", "4B", "92", "D6", "2E", "6A"]
        self._grid_codes = random.sample(hex_pool, 9)
        self._sequence = random.sample(self._grid_codes, 4)
        self._step = 0
        self._remaining_ms = 15000

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QLabel(
            f"FIREWALL-BREACH // ZIEL: {target_label}"
            if self.de
            else f"FIREWALL BREACH // TARGET: {target_label}"
        )
        hdr.setObjectName("SectionHeader")
        hdr.setWordWrap(True)
        root.addWidget(hdr)

        hint = QLabel(
            "Klicke die 4 Hex-Knoten der Zielsequenz in exakter Reihenfolge an, bevor der Trace abläuft (Fehler: -2s)!"
            if self.de
            else "Click the 4 target hex nodes in exact order before the trace completes (Mistake: -2s)!"
        )
        hint.setObjectName("MetaMuted")
        hint.setWordWrap(True)
        root.addWidget(hint)

        self.seq_lbl = QLabel()
        self.seq_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.seq_lbl.setStyleSheet(
            "background-color: #070E17; border: 1px solid #00E5FF; border-radius: 4px; "
            "padding: 8px; font-size: 16px; font-weight: bold; letter-spacing: 3px;"
        )
        root.addWidget(self.seq_lbl)

        self.timer_bar = QProgressBar()
        self.timer_bar.setRange(0, 15000)
        self.timer_bar.setValue(15000)
        self.timer_bar.setFormat("TRACE: 15.0s")
        root.addWidget(self.timer_bar)

        grid = QGridLayout()
        grid.setSpacing(8)
        self._node_btns: list[QPushButton] = []
        for idx, code in enumerate(self._grid_codes):
            btn = QPushButton(f"0x{code}")
            btn.setMinimumHeight(46)
            btn.setStyleSheet("font-size: 15px; font-weight: bold;")
            btn.clicked.connect(lambda _=False, c=code, b=btn: self._on_node_clicked(c, b))
            self._node_btns.append(btn)
            grid.addWidget(btn, idx // 3, idx % 3)
        root.addLayout(grid)

        self.status_lbl = QLabel("BEREIT FÜR INJEKTION..." if self.de else "READY FOR INJECTION...")
        self.status_lbl.setObjectName("MetaMuted")
        self.status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self.status_lbl)

        cancel_row = QHBoxLayout()
        cancel_row.addStretch(1)
        abort_btn = QPushButton("ABORT")
        abort_btn.clicked.connect(self.reject)
        cancel_row.addWidget(abort_btn)
        root.addLayout(cancel_row)

        self._refresh_sequence_display()

        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    def _refresh_sequence_display(self) -> None:
        parts = []
        for idx, code in enumerate(self._sequence):
            if idx < self._step:
                parts.append(f"<span style='color:#39FF88;'>✓ 0x{code}</span>")
            elif idx == self._step:
                parts.append(f"<span style='color:#FF9F1C; text-decoration:underline;'>▶ 0x{code}</span>")
            else:
                parts.append(f"<span style='color:#7FA0BD;'>0x{code}</span>")
        self.seq_lbl.setText(" &nbsp;→&nbsp; ".join(parts))

    def _on_tick(self) -> None:
        self._remaining_ms = max(0, self._remaining_ms - 100)
        self.timer_bar.setValue(self._remaining_ms)
        self.timer_bar.setFormat(f"TRACE: {self._remaining_ms / 1000.0:.1f}s")
        if self._remaining_ms <= 4500:
            self.timer_bar.setStyleSheet("QProgressBar::chunk { background-color: #FF3B5C; }")
        if self._remaining_ms <= 0:
            self._timer.stop()
            self.reject()

    def _on_node_clicked(self, code: str, btn: QPushButton) -> None:
        if self._step >= len(self._sequence):
            return
        if code == self._sequence[self._step]:
            btn.setStyleSheet(
                "font-size: 15px; font-weight: bold; background-color: #0D2E22; "
                "border-color: #39FF88; color: #39FF88;"
            )
            btn.setEnabled(False)
            self._step += 1
            self._refresh_sequence_display()
            if self._step >= len(self._sequence):
                self._timer.stop()
                self.status_lbl.setText("★ FIREWALL DURCHBROCHEN!" if self.de else "★ FIREWALL BREACHED!")
                self.accept()
            else:
                self.status_lbl.setText(
                    f"KNOTEN {self._step}/4 ÜBERNOMMEN..." if self.de else f"NODE {self._step}/4 BREACHED..."
                )
        else:
            self._remaining_ms = max(0, self._remaining_ms - 2000)
            self.status_lbl.setText(
                "⚠ FEHLERHAFTE SEQUENZ! TRACE -2.0s" if self.de else "⚠ WRONG NODE! TRACE -2.0s"
            )
            self.status_lbl.setStyleSheet("color: #FF3B5C; font-weight: bold;")

    def closeEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().closeEvent(event)


