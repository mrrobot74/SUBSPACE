"""
SUBSPACE — Animated Interactive Radar, Voice-Synced Oscilloscope & Hit-Flash Widget.

Author: mr.robot (mr.robotic@googlemail.com)
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QConicalGradient, QFont, QMouseEvent, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget


class RadarOscilloscopeWidget(QWidget):
    """Interactive tactical radar sweep + live voice-amplitude oscilloscope."""

    contact_clicked = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(220, 195)
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._angle = 0.0
        self._phase = 0.0
        self._alert_level = "GREEN"
        self._sensor_range = 1.0
        self._is_decoding = False
        self._is_speaking = False
        self._sensor_damaged = False
        self._hit_flash = 0.0
        self._voice_amp_provider: Callable[[], float] | None = None
        self._smoothed_amp = 0.0
        self._screen_contacts: list[tuple[QPointF, str]] = []
        self._locked_target: str = ""

        self._contacts: list[dict[str, Any]] = [
            {"id": "c1", "dist": 0.48, "deg": 42.0, "kind": "ANOMALY", "label": "Subraum-Anomalie Alpha (042°)", "hostile": False},
            {"id": "c2", "dist": 0.72, "deg": 138.0, "kind": "BEACON", "label": "Kolonial-Boje Delta (138°)", "hostile": False},
            {"id": "c3", "dist": 0.60, "deg": 255.0, "kind": "HAZARD", "label": "Trümmerfeld / Gravitationsscherung (255°)", "hostile": False},
            {"id": "c4", "dist": 0.35, "deg": 315.0, "kind": "BEACON", "label": "Echo-Relais Omega (315°)", "hostile": False},
        ]

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start(33)  # ~30 FPS

    def set_voice_amplitude_provider(self, provider: Callable[[], float]) -> None:
        self._voice_amp_provider = provider

    def set_contacts(self, contacts: list[dict[str, Any]], locked_target: str = "") -> None:
        """Update radar contacts dynamically from ShipState and highlight locked target."""
        if contacts:
            self._contacts = [dict(c) for c in contacts]
        self._locked_target = locked_target.strip()
        self.update()

    def set_locked_target(self, target_label: str) -> None:
        self._locked_target = target_label.strip()
        self.update()

    def trigger_hit_flash(self) -> None:
        self._hit_flash = 1.0

    def set_telemetry(
        self,
        alert_level: str,
        sensor_range: float,
        is_decoding: bool,
        is_speaking: bool,
        sensor_damaged: bool = False,
    ) -> None:
        self._alert_level = alert_level.upper()
        self._sensor_range = max(0.3, sensor_range)
        self._is_decoding = is_decoding
        self._is_speaking = is_speaking
        self._sensor_damaged = sensor_damaged

    def _on_tick(self) -> None:
        sweep_speed = 3.6 if self._is_decoding else 1.8
        self._angle = (self._angle + sweep_speed) % 360.0
        self._phase += 0.28 if (self._is_speaking or self._is_decoding) else 0.09
        if self._hit_flash > 0.0:
            self._hit_flash = max(0.0, self._hit_flash - 0.07)

        raw_amp = 0.0
        if self._voice_amp_provider is not None:
            try:
                raw_amp = float(self._voice_amp_provider())
            except Exception:
                raw_amp = 0.0
        self._smoothed_amp += (raw_amp - self._smoothed_amp) * 0.45
        self.update()

    def _accent_color(self) -> QColor:
        if self._alert_level == "RED":
            return QColor("#FF3B5C")
        if self._alert_level == "YELLOW":
            return QColor("#FFC83D")
        return QColor("#39FF88")

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pos = event.position()
        for pt, label in self._screen_contacts:
            dx = pos.x() - pt.x()
            dy = pos.y() - pt.y()
            if (dx * dx + dy * dy) <= 18.0 * 18.0:
                self.contact_clicked.emit(label)
                return
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        painter.fillRect(self.rect(), QColor("#070B10"))

        radar_h = int(h * 0.72)
        scope_top = radar_h + 6
        scope_h = max(36, h - scope_top - 4)

        self._paint_radar(painter, w, radar_h)
        self._paint_oscilloscope(painter, 8, scope_top, w - 16, scope_h)

        # Hit flash or Red-Alert pulse border
        if self._hit_flash > 0.02:
            flash_col = QColor("#FF3B5C")
            flash_col.setAlpha(int(210 * self._hit_flash))
            painter.setPen(QPen(flash_col, 4.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(2, 2, w - 4, h - 4), 4, 4)
        elif self._alert_level == "RED":
            pulse = int(70 + 80 * (0.5 + 0.5 * math.sin(self._phase * 1.3)))
            red_col = QColor(255, 59, 92, pulse)
            painter.setPen(QPen(red_col, 2.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(1, 1, w - 2, h - 2), 4, 4)

    def _paint_radar(self, painter: QPainter, w: int, h: int) -> None:
        cx = w / 2.0
        cy = h / 2.0
        radius = max(30.0, min(w, h) * 0.43)
        accent = self._accent_color()

        ring_pen = QPen(QColor(34, 62, 85, 170), 1)
        painter.setPen(ring_pen)
        for frac in (0.33, 0.66, 1.0):
            r = radius * frac
            painter.drawEllipse(QPointF(cx, cy), r, r)

        painter.drawLine(QPointF(cx - radius, cy), QPointF(cx + radius, cy))
        painter.drawLine(QPointF(cx, cy - radius), QPointF(cx, cy + radius))

        # Rotating sweep wedge
        grad = QConicalGradient(QPointF(cx, cy), -self._angle)
        c_head = QColor(accent)
        c_head.setAlpha(135)
        c_tail = QColor(accent)
        c_tail.setAlpha(0)
        grad.setColorAt(0.0, c_head)
        grad.setColorAt(0.16, c_tail)
        grad.setColorAt(1.0, c_tail)

        painter.setBrush(grad)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), radius, radius)

        rad = math.radians(self._angle)
        lx = cx + radius * math.cos(rad)
        ly = cy + radius * math.sin(rad)
        painter.setPen(QPen(accent, 1.6))
        painter.drawLine(QPointF(cx, cy), QPointF(lx, ly))

        # Sensor interference arcs if SENSORS subsystem is damaged
        if self._sensor_damaged:
            rng = random.Random(int(self._angle) // 8)
            noise_pen = QPen(QColor(255, 159, 28, 120), 1.2, Qt.PenStyle.DotLine)
            painter.setPen(noise_pen)
            for _ in range(5):
                rr = radius * rng.uniform(0.25, 0.92)
                painter.drawArc(
                    QRectF(cx - rr, cy - rr, rr * 2, rr * 2),
                    rng.randint(0, 360) * 16,
                    rng.randint(25, 70) * 16,
                )

        # Interactive dynamic contacts
        self._screen_contacts.clear()
        for c in self._contacts:
            dist_frac = float(c.get("dist", 0.5))
            deg = float(c.get("deg", 0.0))
            kind = str(c.get("kind", "BEACON")).upper()
            label = str(c.get("label", "Contact"))
            hostile = bool(c.get("hostile", False))

            effective_dist = min(0.95, dist_frac / max(0.65, self._sensor_range * 0.85))
            c_rad = math.radians(deg)
            bx = cx + radius * effective_dist * math.cos(c_rad)
            by = cy + radius * effective_dist * math.sin(c_rad)
            pt = QPointF(bx, by)
            self._screen_contacts.append((pt, label))

            ang_diff = (self._angle - deg) % 360.0
            alpha = max(80, int(255 * max(0.0, 1.0 - ang_diff / 240.0)))
            if kind == "ANOMALY":
                col = QColor(195, 110, 255, alpha)
                painter.setPen(QPen(col, 1.6))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                ring_r = 5.2 + 1.8 * math.sin(self._phase)
                painter.drawEllipse(pt, ring_r, ring_r)
            elif kind == "HAZARD":
                col = QColor(255, 59, 92, alpha) if self._alert_level == "RED" else QColor(255, 200, 61, alpha)
                painter.setBrush(col)
                painter.setPen(Qt.PenStyle.NoPen)
                diamond = QPainterPath()
                diamond.moveTo(bx, by - 4.8)
                diamond.lineTo(bx + 4.8, by)
                diamond.lineTo(bx, by + 4.8)
                diamond.lineTo(bx - 4.8, by)
                diamond.closeSubpath()
                painter.drawPath(diamond)
            elif kind == "SHIP":
                col = QColor(255, 59, 92, alpha) if hostile else QColor(0, 229, 255, alpha)
                painter.setBrush(col)
                painter.setPen(Qt.PenStyle.NoPen)
                poly = QPolygonF([
                    QPointF(bx, by - 5.5),
                    QPointF(bx + 4.5, by + 4.0),
                    QPointF(bx - 4.5, by + 4.0),
                ])
                painter.drawPolygon(poly)
            elif kind == "POD":
                blink = 0.65 + 0.35 * math.sin(self._phase * 2.0)
                col = QColor(57, 255, 136, int(alpha * blink))
                painter.setPen(QPen(col, 2.0))
                painter.drawLine(QPointF(bx - 4.5, by), QPointF(bx + 4.5, by))
                painter.drawLine(QPointF(bx, by - 4.5), QPointF(bx, by + 4.5))
            else:
                col = QColor(0, 229, 255, alpha)
                painter.setBrush(col)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(pt, 3.8, 3.8)

            # Target lock corner brackets
            if self._locked_target and label == self._locked_target:
                lock_col = QColor("#FF9F1C")
                painter.setPen(QPen(lock_col, 1.6))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                r = 9.0 + 1.5 * math.sin(self._phase * 1.8)
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        cx0 = bx + sx * r
                        cy0 = by + sy * r
                        painter.drawLine(QPointF(cx0, cy0), QPointF(cx0 - sx * 4.0, cy0))
                        painter.drawLine(QPointF(cx0, cy0), QPointF(cx0, cy0 - sy * 4.0))

        # Active Target HUD callout in radar corner
        if self._locked_target:
            short = self._locked_target.split("(")[0].strip()[:28]
            painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
            painter.setPen(QColor("#FF9F1C"))
            painter.drawText(10, 14, f"LOCK: {short}")

    def _paint_oscilloscope(self, painter: QPainter, x: int, y: int, w: int, h: int) -> None:
        rect = QRectF(x, y, w, h)
        painter.setPen(QPen(QColor("#1E3246"), 1))
        painter.setBrush(QColor("#090F16"))
        painter.drawRoundedRect(rect, 4, 4)

        mid_y = y + h / 2.0
        painter.setPen(QPen(QColor(30, 55, 78, 130), 1, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(x + 4, mid_y), QPointF(x + w - 4, mid_y))

        if self._is_decoding:
            amp = h * 0.36
            wave_color = QColor("#00E5FF")
            freq = 0.14
        elif self._is_speaking or self._smoothed_amp > 0.02:
            # Live voice-synced amplitude!
            live_scale = max(0.14, min(1.0, self._smoothed_amp * 1.15))
            amp = h * 0.42 * live_scale
            wave_color = QColor("#FF9F1C")
            freq = 0.12
        else:
            amp = h * 0.09
            wave_color = self._accent_color()
            freq = 0.06

        path = QPainterPath()
        steps = max(40, w - 12)
        for i in range(steps + 1):
            px = x + 6 + (i / steps) * (w - 12)
            carrier = math.sin(i * freq + self._phase)
            harmonic = 0.45 * math.sin(i * freq * 2.3 - self._phase * 1.7)
            envelope = math.sin(math.pi * (i / steps))
            py = mid_y + (carrier + harmonic) * amp * envelope
            if i == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)

        painter.setPen(QPen(wave_color, 1.7))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
