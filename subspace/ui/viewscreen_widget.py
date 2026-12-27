"""
SUBSPACE — Animated Procedural Sci-Fi Main Bridge Viewscreen Widget.

Renders sector-specific deep-space vistas, parallax starfields, dynamic contact
silhouettes, warp-jump streaks, shield ripples, impact shake/sparks, and CRT HUD
chrome purely with QPainter at ~30 FPS.

Author: mr.robot (mr.robotic@googlemail.com)
"""

from __future__ import annotations

import math
import random
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget


class MainViewscreenWidget(QWidget):
    """Animated tactical bridge forward viewport synchronized to sector & ShipState."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(140)
        self.setMaximumHeight(195)

        self._sector_id = "kepler_nebula"
        self._sector_title = "KEPLER-NEBEL"
        self._alert_level = "GREEN"
        self._engine_power = 33
        self._shield_power = 34
        self._is_decoding = False
        self._is_speaking = False
        self._contacts: list[dict[str, Any]] = []
        self._locked_target = ""

        self._phase = 0.0
        self._hit_timer = 0.0
        self._warp_timer = 0.0
        self._laser_timer = 0.0
        self._rng = random.Random(4747)

        # Parallax stars: [x_norm, y_norm, depth(0.3..1.0), size, hue_shift]
        self._stars: list[list[float]] = [
            [
                self._rng.random(),
                self._rng.random(),
                0.3 + 0.7 * self._rng.random(),
                0.8 + 1.5 * self._rng.random(),
                self._rng.random(),
            ]
            for _ in range(72)
        ]

        # Asteroid silhouettes for outer_belt
        self._asteroids: list[tuple[float, float, float, float, list[tuple[float, float]]]] = []
        for idx in range(7):
            verts = []
            for a_i in range(7):
                ang = (a_i / 7.0) * math.tau
                rad = 0.65 + 0.35 * self._rng.random()
                verts.append((math.cos(ang) * rad, math.sin(ang) * rad))
            self._asteroids.append(
                (
                    0.12 + 0.76 * (idx / 6.0),
                    0.22 + 0.56 * self._rng.random(),
                    10.0 + 14.0 * self._rng.random(),
                    (0.012 if idx % 2 == 0 else -0.015),
                    verts,
                )
            )

        # Impact sparks: [x_norm, y_norm, vx, vy, life]
        self._sparks: list[list[float]] = []

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    def stop(self) -> None:
        """Stop animation timer cleanly on window shutdown."""
        if self._timer.isActive():
            self._timer.stop()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802
        if not self._timer.isActive():
            self._timer.start(33)
        super().showEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        event.accept()

    def set_scene_state(
        self,
        sector_id: str,
        sector_title: str,
        alert_level: str,
        engine_power: int,
        shield_power: int,
        contacts: list[dict[str, Any]],
        locked_target: str = "",
        is_decoding: bool = False,
        is_speaking: bool = False,
        silent_running: bool = False,
    ) -> None:
        """Update live telemetry and contacts rendered by the viewscreen."""
        self._sector_id = (sector_id or "kepler_nebula").lower()
        self._sector_title = (sector_title or "DEEP SPACE").split("(")[0].strip().upper()
        self._alert_level = (alert_level or "GREEN").upper()
        self._engine_power = max(0, min(100, int(engine_power)))
        self._shield_power = max(0, min(100, int(shield_power)))
        self._contacts = [dict(c) for c in (contacts or [])]
        self._locked_target = (locked_target or "").strip()
        self._silent_running = bool(silent_running)
        self._is_decoding = bool(is_decoding)
        self._is_speaking = bool(is_speaking)

    def trigger_hit(self) -> None:
        """Trigger hull-impact screen shake, shield arc ripple & sparks."""
        self._hit_timer = 1.0
        for _ in range(22):
            ang = self._rng.uniform(0.0, math.tau)
            spd = self._rng.uniform(0.008, 0.028)
            self._sparks.append(
                [
                    0.5 + self._rng.uniform(-0.22, 0.22),
                    0.5 + self._rng.uniform(-0.18, 0.18),
                    math.cos(ang) * spd,
                    math.sin(ang) * spd,
                    1.0,
                ]
            )
        self.update()

    def trigger_warp_jump(self) -> None:
        """Trigger warp-tunnel star-streak transition effect."""
        self._warp_timer = 1.0
        self.update()

    def trigger_weapons_flash(self) -> None:
        """Trigger phaser/laser pulse across the forward viewport."""
        self._laser_timer = 1.0
        self.update()

    def _on_tick(self) -> None:
        self._phase += 0.055
        if self._hit_timer > 0.0:
            self._hit_timer = max(0.0, self._hit_timer - 0.045)
        if self._warp_timer > 0.0:
            self._warp_timer = max(0.0, self._warp_timer - 0.018)
        if self._laser_timer > 0.0:
            self._laser_timer = max(0.0, self._laser_timer - 0.06)

        # Advance parallax starfield toward/across viewer
        base_speed = 0.0005 + (self._engine_power / 100.0) * 0.0018
        if self._warp_timer > 0.0:
            base_speed += 0.024 * self._warp_timer
        for star in self._stars:
            dx = star[0] - 0.5
            dy = star[1] - 0.5
            if self._warp_timer > 0.05:
                star[0] += dx * base_speed * 2.2 * star[2]
                star[1] += dy * base_speed * 2.2 * star[2]
            else:
                star[0] -= base_speed * star[2] * 1.4
                star[1] += math.sin(self._phase * 0.4 + star[4] * 6.0) * 0.00012

            if star[0] < -0.05 or star[0] > 1.05 or star[1] < -0.05 or star[1] > 1.05:
                if self._warp_timer > 0.05:
                    star[0] = 0.5 + self._rng.uniform(-0.08, 0.08)
                    star[1] = 0.5 + self._rng.uniform(-0.08, 0.08)
                else:
                    star[0] = 1.02
                    star[1] = self._rng.random()

        # Advance impact sparks
        if self._sparks:
            next_sparks: list[list[float]] = []
            for sp in self._sparks:
                sp[0] += sp[2]
                sp[1] += sp[3]
                sp[4] -= 0.045
                if sp[4] > 0.0:
                    next_sparks.append(sp)
            self._sparks = next_sparks

        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = float(self.width())
        h = float(self.height())
        rect = self.rect()

        # Micro shake during hit
        if self._hit_timer > 0.05:
            amp = 5.0 * self._hit_timer
            sx = math.sin(self._phase * 28.0) * amp
            sy = math.cos(self._phase * 34.0) * amp * 0.65
            painter.save()
            painter.translate(sx, sy)
        else:
            painter.save()

        self._draw_background_and_stars(painter, w, h)
        self._draw_sector_scenery(painter, w, h)
        self._draw_horizon_contacts(painter, w, h)
        self._draw_effects_and_hud(painter, w, h)

        painter.restore()

        # Crisp frame border (keeps crisp even during impact shake)
        border_col = QColor("#FF3B5C") if self._alert_level == "RED" else (
            QColor("#FFC83D") if self._alert_level == "YELLOW" else QColor("#1F3A52")
        )
        painter.setPen(QPen(border_col, 1.5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(1, 1, rect.width() - 2, rect.height() - 2), 4, 4)

    def _draw_background_and_stars(self, painter: QPainter, w: float, h: float) -> None:
        grad = QLinearGradient(0, 0, 0, h)
        if self._sector_id == "kepler_nebula":
            grad.setColorAt(0.0, QColor("#040D16"))
            grad.setColorAt(0.55, QColor("#081C2C"))
            grad.setColorAt(1.0, QColor("#050A11"))
        elif self._sector_id in ("tartarus_rift", "subspace_echo"):
            grad.setColorAt(0.0, QColor("#070514"))
            grad.setColorAt(0.55, QColor("#140B26"))
            grad.setColorAt(1.0, QColor("#050810"))
        elif self._sector_id in ("cygnus_vortex", "orion_quarantine"):
            grad.setColorAt(0.0, QColor("#0A0912"))
            grad.setColorAt(0.5, QColor("#18121E"))
            grad.setColorAt(1.0, QColor("#06090F"))
        else:
            grad.setColorAt(0.0, QColor("#050910"))
            grad.setColorAt(1.0, QColor("#0A131E"))

        painter.fillRect(QRectF(-10, -10, w + 20, h + 20), grad)

        # Parallax starfield (+ warp streaks when jumping)
        for sx, sy, depth, size, hue_seed in self._stars:
            px = sx * w
            py = sy * h
            alpha = int(110 + 135 * depth * (0.75 + 0.25 * math.sin(self._phase * 2.0 + hue_seed * 10.0)))
            col = QColor(195, 232, 255, max(40, min(255, alpha)))
            if self._warp_timer > 0.05:
                dx = px - w * 0.5
                dy = py - h * 0.5
                streak = 0.22 * self._warp_timer
                warp_col = QColor(110, 235, 255, min(255, alpha))
                painter.setPen(QPen(warp_col, max(1.0, size * 0.85)))
                painter.drawLine(QPointF(px, py), QPointF(px - dx * streak, py - dy * streak))
            else:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(col)
                painter.drawEllipse(QPointF(px, py), size * 0.65, size * 0.65)

    def _draw_sector_scenery(self, painter: QPainter, w: float, h: float) -> None:
        sid = self._sector_id
        if sid == "kepler_nebula":
            # Glowing ionized nebula plumes + subspace arc
            for cx_f, cy_f, r_f, c_rgba in (
                (0.28, 0.42, 0.34, QColor(0, 210, 235, 42)),
                (0.68, 0.48, 0.30, QColor(57, 255, 165, 32)),
                (0.50, 0.35, 0.26, QColor(120, 140, 255, 28)),
            ):
                cx = w * (cx_f + 0.015 * math.sin(self._phase * 0.5 + cy_f * 5.0))
                cy = h * (cy_f + 0.02 * math.cos(self._phase * 0.4 + cx_f * 4.0))
                rad = max(w, h) * r_f
                rg = QRadialGradient(QPointF(cx, cy), rad)
                rg.setColorAt(0.0, c_rgba)
                rg.setColorAt(1.0, QColor(0, 0, 0, 0))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(rg)
                painter.drawEllipse(QPointF(cx, cy), rad, rad * 0.65)

        elif sid == "outer_belt":
            # Rotating metallic asteroids
            for x_f, y_f, rad, spin, verts in self._asteroids:
                cx = ((x_f - self._phase * 0.015 * (rad / 14.0)) % 1.16 - 0.08) * w
                cy = y_f * h
                rot = self._phase * spin * 18.0
                poly = QPolygonF()
                c_r, s_r = math.cos(rot), math.sin(rot)
                for vx, vy in verts:
                    rx = vx * c_r - vy * s_r
                    ry = vx * s_r + vy * c_r
                    poly.append(QPointF(cx + rx * rad, cy + ry * rad))
                painter.setBrush(QColor("#24313D"))
                painter.setPen(QPen(QColor("#4F6A82"), 1.2))
                painter.drawPolygon(poly)

        elif sid == "subspace_echo":
            cx, cy = w * 0.56, h * 0.48
            for ring in range(4):
                r = 16.0 + ((ring * 22.0 + self._phase * 18.0) % 88.0)
                fade = max(0, int(170 * (1.0 - r / 96.0)))
                painter.setPen(QPen(QColor(185, 115, 255, fade), 1.4))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(cx, cy), r * 1.45, r * 0.65)

        elif sid == "vesper_outpost":
            # Modular orbital depot silhouette + docking beacons
            cx, cy = w * 0.68, h * 0.46
            painter.setPen(QPen(QColor("#3E6280"), 1.5))
            painter.setBrush(QColor("#142230"))
            painter.drawRect(QRectF(cx - 56, cy - 6, 112, 12))
            painter.drawRect(QRectF(cx - 12, cy - 30, 24, 60))
            painter.drawEllipse(QPointF(cx, cy), 18, 18)
            blink = 0.4 + 0.6 * (0.5 + 0.5 * math.sin(self._phase * 3.0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 159, 28, int(230 * blink)))
            painter.drawEllipse(QPointF(cx - 52, cy), 3.0, 3.0)
            painter.drawEllipse(QPointF(cx + 52, cy), 3.0, 3.0)
            painter.setBrush(QColor(0, 229, 255, 190))
            painter.drawEllipse(QPointF(cx, cy), 4.0, 4.0)

        elif sid == "cygnus_vortex":
            # Spinning relativistic pulsar core with twin jets
            cx, cy = w * 0.52, h * 0.48
            rg = QRadialGradient(QPointF(cx, cy), 44)
            rg.setColorAt(0.0, QColor(140, 245, 255, 220))
            rg.setColorAt(0.35, QColor(135, 70, 255, 110))
            rg.setColorAt(1.0, QColor(0, 0, 0, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(rg)
            painter.drawEllipse(QPointF(cx, cy), 44, 44)

            jet_ang = 0.55 + 0.14 * math.sin(self._phase * 1.1)
            dx = math.cos(jet_ang) * (w * 0.45)
            dy = math.sin(jet_ang) * (h * 0.55)
            painter.setPen(QPen(QColor(0, 229, 255, 115), 3.0))
            painter.drawLine(QPointF(cx - dx, cy - dy), QPointF(cx + dx, cy + dy))

        elif sid == "tartarus_rift":
            # Crystalline monolith shards hovering over a glowing trench
            cx, cy = w * 0.55, h * 0.50
            hover = math.sin(self._phase * 1.4) * 4.0
            for ox, oy, scale in ((-48, 8, 0.65), (0, -4, 1.0), (44, 12, 0.72)):
                px = cx + ox
                py = cy + oy + hover * scale
                poly = QPolygonF([
                    QPointF(px, py - 34 * scale),
                    QPointF(px + 12 * scale, py + 4 * scale),
                    QPointF(px, py + 28 * scale),
                    QPointF(px - 12 * scale, py + 4 * scale),
                ])
                painter.setBrush(QColor(35, 16, 62, 220))
                painter.setPen(QPen(QColor("#C36EFF"), 1.5))
                painter.drawPolygon(poly)

        elif sid == "orion_quarantine":
            # Looming ring-station silhouette + amber hazard strobes
            cx, cy = w * 0.58, h * 0.48
            painter.setPen(QPen(QColor("#5C4B2C"), 4.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(cx, cy), 48, 22)
            painter.setPen(QPen(QColor("#2F485E"), 1.6))
            painter.drawLine(QPointF(cx - 48, cy), QPointF(cx + 48, cy))
            strobe = int(120 + 130 * max(0.0, math.sin(self._phase * 4.0)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 180, 40, strobe))
            painter.drawEllipse(QPointF(cx - 48, cy), 3.2, 3.2)
            painter.drawEllipse(QPointF(cx + 48, cy), 3.2, 3.2)

    def _draw_horizon_contacts(self, painter: QPainter, w: float, h: float) -> None:
        if not self._contacts:
            return
        painter.setFont(QFont("Consolas", 7, QFont.Weight.Bold))
        count = len(self._contacts)
        for idx, c in enumerate(self._contacts[:5]):
            kind = str(c.get("kind", "BEACON")).upper()
            label = str(c.get("label", ""))
            hostile = bool(c.get("hostile", False))
            dist = max(0.15, min(0.95, float(c.get("dist", 0.5))))
            deg = float(c.get("deg", 90.0))

            # Map bearing & index smoothly across horizontal viewport
            x_frac = 0.16 + ((deg % 360.0) / 360.0) * 0.68
            y_frac = 0.34 + 0.32 * (idx / max(1, count - 1)) if count > 1 else 0.48
            px = x_frac * w
            py = y_frac * h + math.sin(self._phase + idx) * 2.2
            scale = max(0.65, 1.35 - dist * 0.65)

            if kind == "SHIP":
                col = QColor("#FF3B5C") if hostile else QColor("#00E5FF")
                poly = QPolygonF([
                    QPointF(px - 11 * scale, py),
                    QPointF(px + 2 * scale, py - 4.5 * scale),
                    QPointF(px + 11 * scale, py),
                    QPointF(px + 2 * scale, py + 4.5 * scale),
                ])
                painter.setBrush(QColor("#1A2634"))
                painter.setPen(QPen(col, 1.4))
                painter.drawPolygon(poly)
                # Engine glow dot
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#FF9F1C") if hostile else QColor("#00E5FF"))
                painter.drawEllipse(QPointF(px + 10 * scale, py), 2.2, 2.2)
            elif kind == "POD":
                painter.setPen(QPen(QColor("#39FF88"), 1.5))
                painter.setBrush(QColor("#0F2D22"))
                painter.drawRoundedRect(QRectF(px - 6 * scale, py - 3.5 * scale, 12 * scale, 7 * scale), 2, 2)
            elif kind == "ANOMALY":
                painter.setPen(QPen(QColor("#C36EFF"), 1.3))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(px, py), 7 * scale, 7 * scale)

            if not hasattr(self, "_frame_contacts"):
                self._frame_contacts: list[tuple[QPointF, str, str]] = []
            self._frame_contacts.append((QPointF(px, py), str(label), str(kind)))

            if self._locked_target and label == self._locked_target:
                r = 14.0 + 1.8 * math.sin(self._phase * 2.0)
                painter.setPen(QPen(QColor("#FF9F1C"), 1.6))
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        cx0 = px + sx * r
                        cy0 = py + sy * r
                        painter.drawLine(QPointF(cx0, cy0), QPointF(cx0 - sx * 5.0, cy0))
                        painter.drawLine(QPointF(cx0, cy0), QPointF(cx0, cy0 - sy * 5.0))
                short = label.split("(")[0].strip()[:24]
                painter.setPen(QColor("#FF9F1C"))
                painter.drawText(QRectF(px - 75, py - r - 14, 150, 12), Qt.AlignmentFlag.AlignCenter, f"LOCK: {short}")

                # Draw Target Shield & Hull HP bars beneath LOCK reticle when combat-capable
                max_hp = int(c.get("max_hp", 0) or 0)
                if max_hp > 0:
                    hp = max(0, int(c.get("hp", max_hp) or 0))
                    max_shd = max(1, int(c.get("max_shield", 1) or 1))
                    shd = max(0, int(c.get("shield", 0) or 0))
                    bw = 52.0
                    bx = px - bw * 0.5
                    by = py + r + 3.0
                    painter.setPen(Qt.PenStyle.NoPen)
                    # Shield bar (cyan)
                    painter.setBrush(QColor(15, 30, 45, 200))
                    painter.drawRect(QRectF(bx, by, bw, 3.5))
                    if shd > 0:
                        painter.setBrush(QColor("#00E5FF"))
                        painter.drawRect(QRectF(bx, by, bw * min(1.0, shd / max_shd), 3.5))
                    # Hull HP bar (red/orange/green)
                    painter.setBrush(QColor(30, 15, 20, 200))
                    painter.drawRect(QRectF(bx, by + 4.5, bw, 4.0))
                    hp_ratio = min(1.0, hp / max_hp)
                    hp_col = QColor("#39FF88") if hp_ratio > 0.6 else (QColor("#FFC83D") if hp_ratio > 0.3 else QColor("#FF3B5C"))
                    painter.setBrush(hp_col)
                    painter.drawRect(QRectF(bx, by + 4.5, bw * hp_ratio, 4.0))

    def _draw_effects_and_hud(self, painter: QPainter, w: float, h: float) -> None:
        self._screen_contacts = list(getattr(self, "_frame_contacts", []))
        self._frame_contacts = []

        # Targeted Phaser / Tractor / Torpedo FX
        if self._beam_timer > 0.05 and self._beam_target is not None:
            tx = self._beam_target.x()
            ty = self._beam_target.y()
            if self._beam_kind == "TRACTOR":
                t_alpha = int(210 * min(1.0, self._beam_timer))
                painter.setPen(QPen(QColor(57, 255, 136, t_alpha), 2.6, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(w * 0.50, h * 0.96), QPointF(tx, ty))
                painter.setPen(QPen(QColor(57, 255, 136, t_alpha // 2), 6.0))
                painter.drawLine(QPointF(w * 0.50, h * 0.96), QPointF(tx, ty))
                painter.setPen(QPen(QColor(57, 255, 136, t_alpha), 1.5))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                ring_r = 10.0 + 6.0 * (1.0 - self._beam_timer)
                painter.drawEllipse(QPointF(tx, ty), ring_r, ring_r)
            elif self._beam_kind == "ENEMY_FIRE":
                # Menacing crimson hostile disruptor twin-beam streaking toward our bridge viewport!
                ef_alpha = int(245 * min(1.0, self._beam_timer))
                dest_x = w * (0.14 if getattr(self, "_enemy_dodged", False) else 0.50)
                dest_y = h * 0.94
                painter.setPen(QPen(QColor(255, 40, 75, ef_alpha // 2), 8.0))
                painter.drawLine(QPointF(tx, ty), QPointF(dest_x, dest_y))
                painter.setPen(QPen(QColor(255, 85, 110, ef_alpha), 2.8))
                painter.drawLine(QPointF(tx, ty), QPointF(dest_x, dest_y))
                painter.setPen(QPen(QColor(255, 230, 235, ef_alpha), 1.2))
                painter.drawLine(QPointF(tx, ty), QPointF(dest_x, dest_y))
            elif self._beam_kind == "TORPEDO":
                prog = 1.0 - self._beam_timer
                if prog < 0.35:
                    # Glowing quantum torpedo flight bolt
                    t = prog / 0.35
                    bx = w * 0.50 + (tx - w * 0.50) * t
                    by = h * 0.95 + (ty - h * 0.95) * t
                    painter.setPen(QPen(QColor(0, 229, 255, 220), 2.5))
                    painter.drawLine(QPointF(w * 0.50, h * 0.95), QPointF(bx, by))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor("#FFFFFF"))
                    painter.drawEllipse(QPointF(bx, by), 5.0, 5.0)
                    painter.setBrush(QColor(0, 229, 255, 140))
                    painter.drawEllipse(QPointF(bx, by), 9.0, 9.0)
                else:
                    # Expanding plasma shockwave explosion!
                    ep = (prog - 0.35) / 0.65
                    e_alpha = int(245 * max(0.0, 1.0 - ep))
                    max_r = 46.0 if getattr(self, "_torpedo_destroyed", False) else 26.0
                    painter.setPen(QPen(QColor(255, 159, 28, e_alpha), 3.0))
                    painter.setBrush(QColor(255, 90, 40, e_alpha // 3))
                    painter.drawEllipse(QPointF(tx, ty), 8.0 + max_r * ep, 8.0 + max_r * ep)
                    painter.setPen(QPen(QColor(255, 255, 200, e_alpha), 1.5))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(QPointF(tx, ty), 4.0 + max_r * 1.25 * ep, 4.0 + max_r * 1.25 * ep)
            else:
                p_alpha = int(240 * min(1.0, self._beam_timer))
                painter.setPen(QPen(QColor(255, 159, 28, p_alpha // 2), 5.0))
                painter.drawLine(QPointF(w * 0.14, h * 0.94), QPointF(tx, ty))
                painter.drawLine(QPointF(w * 0.86, h * 0.94), QPointF(tx, ty))
                painter.setPen(QPen(QColor(0, 229, 255, p_alpha), 2.4))
                painter.drawLine(QPointF(w * 0.14, h * 0.94), QPointF(tx, ty))
                painter.drawLine(QPointF(w * 0.86, h * 0.94), QPointF(tx, ty))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(255, 220, 120, p_alpha))
                painter.drawEllipse(QPointF(tx, ty), 5.5, 5.5)
            self._beam_timer = max(0.0, self._beam_timer - 0.038)

        # Weapons beam flash
        if self._laser_timer > 0.05:
            beam_col = QColor(0, 229, 255, int(220 * self._laser_timer))
            painter.setPen(QPen(beam_col, 3.0))
            painter.drawLine(QPointF(w * 0.12, h * 0.92), QPointF(w * 0.56, h * 0.44))
            painter.drawLine(QPointF(w * 0.88, h * 0.92), QPointF(w * 0.56, h * 0.44))

        # Shield arc + hit sparks
        if self._hit_timer > 0.05:
            shield_alpha = int(175 * self._hit_timer * (0.4 + 0.6 * (self._shield_power / 100.0)))
            painter.setPen(QPen(QColor(0, 229, 255, shield_alpha), 2.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawArc(QRectF(w * 0.10, h * 0.08, w * 0.80, h * 1.40), 25 * 16, 130 * 16)

            vignette = QColor(255, 59, 92, int(90 * self._hit_timer))
            painter.fillRect(QRectF(0, 0, w, h), vignette)

        for sx, sy, _vx, _vy, life in self._sparks:
            col = QColor(255, 165, 45, int(255 * life))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(col)
            painter.drawEllipse(QPointF(sx * w, sy * h), 2.2, 2.2)

        # Silent Running stealth veil
        if getattr(self, "_silent_running", False):
            stealth_pulse = int(32 + 16 * (0.5 + 0.5 * math.sin(self._phase * 1.5)))
            painter.fillRect(QRectF(0, 0, w, h), QColor(22, 48, 115, stealth_pulse))
            painter.setPen(QPen(QColor(110, 180, 255, 120), 2.0, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(2, 2, w - 4, h - 4))

        # Red-alert ambient pulse
        if self._alert_level == "RED":
            pulse = int(28 + 32 * (0.5 + 0.5 * math.sin(self._phase * 2.2)))
            painter.fillRect(QRectF(0, 0, w, h), QColor(255, 30, 60, pulse))

        # Subtle CRT scanlines
        painter.setPen(QPen(QColor(0, 0, 0, 32), 1))
        y = 0.0
        while y < h:
            painter.drawLine(QPointF(0, y), QPointF(w, y))
            y += 4.0

        # Cassette-Futurism HUD overlay labels & corner reticle ticks
        painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        painter.setPen(QColor("#78B7FF") if getattr(self, "_silent_running", False) else QColor("#00E5FF"))
        state_tag = (
            "WARP TRANSIT"
            if self._warp_timer > 0.05
            else (
                "SILENT RUNNING"
                if getattr(self, "_silent_running", False)
                else ("DECODING SIGNAL" if self._is_decoding else ("COMMS ACTIVE" if self._is_speaking else "OPTICS LIVE"))
            )
        )
        painter.drawText(10, 16, f"VIEWSCREEN // {self._sector_title}  [{state_tag}]")

        alert_col = (
            QColor("#FF3B5C")
            if self._alert_level == "RED"
            else (QColor("#FFC83D") if self._alert_level == "YELLOW" else QColor("#39FF88"))
        )
        painter.setPen(alert_col)
        painter.drawText(QRectF(w - 155, 4, 145, 16), Qt.AlignmentFlag.AlignRight, f"COND: {self._alert_level}")

        # Faint center horizon reticle
        cx, cy = w * 0.5, h * 0.5
        painter.setPen(QPen(QColor(0, 229, 255, 55), 1.0))
        painter.drawLine(QPointF(cx - 12, cy), QPointF(cx - 4, cy))
        painter.drawLine(QPointF(cx + 4, cy), QPointF(cx + 12, cy))
        painter.drawLine(QPointF(cx, cy - 8), QPointF(cx, cy - 3))
        painter.drawLine(QPointF(cx, cy + 3), QPointF(cx, cy + 8))

    contact_clicked = Signal(str)
    contact_action_triggered = Signal(str, str)
    _beam_target: QPointF | None = None
    _beam_kind: str = "PHASER"
    _beam_timer: float = 0.0
    _screen_contacts: list[tuple[QPointF, str, str]] = []

    def _hit_test_contact(self, pos: QPointF) -> tuple[QPointF, str, str] | None:
        best: tuple[QPointF, str, str] | None = None
        best_dist = 24.0
        for pt, label, kind in getattr(self, "_screen_contacts", []):
            d = math.hypot(pos.x() - pt.x(), pos.y() - pt.y())
            if d <= best_dist:
                best_dist = d
                best = (pt, label, kind)
        return best

    def trigger_targeted_beam(self, target_pt: QPointF, beam_kind: str = "PHASER") -> None:
        self._beam_target = QPointF(target_pt)
        self._beam_kind = beam_kind.upper()
        self._beam_timer = 1.0
        w = max(1.0, float(self.width()))
        h = max(1.0, float(self.height()))
        nx = max(0.05, min(0.95, target_pt.x() / w))
        ny = max(0.05, min(0.95, target_pt.y() / h))
        for _ in range(10):
            ang = self._rng.uniform(0.0, math.tau)
            spd = self._rng.uniform(0.004, 0.016)
            self._sparks.append([nx, ny, math.cos(ang) * spd, math.sin(ang) * spd, 1.0])
        self.update()

    def trigger_torpedo_impact(self, target_label: str = "", destroyed: bool = False) -> None:
        """Fire a visible quantum torpedo bolt & expanding shockwave explosion at a contact."""
        w = max(1.0, float(self.width()))
        h = max(1.0, float(self.height()))
        target_pt = QPointF(w * 0.55, h * 0.45)
        for pt, lbl, _kind in getattr(self, "_screen_contacts", []):
            if lbl == target_label:
                target_pt = QPointF(pt)
                break
        self._torpedo_destroyed = bool(destroyed)
        self._beam_target = target_pt
        self._beam_kind = "TORPEDO"
        self._beam_timer = 1.0
        nx = max(0.05, min(0.95, target_pt.x() / w))
        ny = max(0.05, min(0.95, target_pt.y() / h))
        spark_count = 26 if destroyed else 14
        for _ in range(spark_count):
            ang = self._rng.uniform(0.0, math.tau)
            spd = self._rng.uniform(0.005, 0.024 if destroyed else 0.016)
            self._sparks.append([nx, ny, math.cos(ang) * spd, math.sin(ang) * spd, 1.0])
        self.update()

    def trigger_enemy_fire(self, attacker_label: str = "", dodged: bool = False) -> None:
        """Render hostile crimson disruptor fire from an enemy contact toward our bridge viewport."""
        w = max(1.0, float(self.width()))
        h = max(1.0, float(self.height()))
        src_pt = QPointF(w * 0.62, h * 0.36)
        for pt, lbl, _kind in getattr(self, "_screen_contacts", []):
            if attacker_label and (attacker_label in lbl or lbl in attacker_label):
                src_pt = QPointF(pt)
                break
        self._enemy_dodged = bool(dodged)
        self._beam_target = src_pt
        self._beam_kind = "ENEMY_FIRE"
        self._beam_timer = 1.0
        if not dodged:
            self.trigger_hit()
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        hit = self._hit_test_contact(pos)
        if hit is not None:
            pt, label, kind = hit
            self._locked_target = label
            if event.button() == Qt.MouseButton.RightButton:
                beam_kind = "TRACTOR" if kind in ("POD", "BEACON") else "PHASER"
                self.trigger_targeted_beam(pt, beam_kind)
                self.contact_action_triggered.emit(label, kind)
            else:
                self.contact_clicked.emit(label)
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        hit = self._hit_test_contact(pos)
        if hit is not None:
            pt, label, kind = hit
            self._locked_target = label
            beam_kind = "TRACTOR" if kind in ("POD", "BEACON") else "PHASER"
            self.trigger_targeted_beam(pt, beam_kind)
            self.contact_action_triggered.emit(label, kind)
            self.update()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

