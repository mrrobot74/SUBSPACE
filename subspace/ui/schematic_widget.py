"""SUBSPACE — Interactive Top-Down Ship Class Schematic & Subsystem Diagnostic Widget."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


class ShipSchematicWidget(QWidget):
    """Top-down vector hull blueprint for Ishimura, Valkyrie, or Horizon with clickable subsystem nodes."""

    subsystem_clicked = Signal(str)

    _NODE_LAYOUT: tuple[tuple[str, str, float, float], ...] = (
        ("SENSORS", "SENS", 0.78, 0.50),
        ("SHIELDS", "SHLD", 0.54, 0.23),
        ("LIFE_SUPPORT", "LIFE", 0.50, 0.77),
        ("WARP_CORE", "WARP", 0.24, 0.50),
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(64)
        self.setMaximumHeight(72)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click a subsystem node on the hull schematic to dispatch emergency repair (-8% Energy)")
        self._ship_class_id: str = "ishimura"
        self._subsystems: dict[str, str] = {
            "WARP_CORE": "NOMINAL",
            "SENSORS": "NOMINAL",
            "SHIELDS": "NOMINAL",
            "LIFE_SUPPORT": "NOMINAL",
        }
        self._shield_power: int = 34

    def set_ship_status(
        self,
        ship_class_id: str,
        subsystems: dict[str, str],
        shield_power: int = 34,
    ) -> None:
        self._ship_class_id = (ship_class_id or "ishimura").lower()
        self._subsystems = dict(subsystems)
        self._shield_power = max(0, min(100, int(shield_power)))
        self.update()

    def _node_screen_points(self, w: float, h: float) -> list[tuple[str, str, QPointF, str]]:
        points: list[tuple[str, str, QPointF, str]] = []
        for key, short, nx, ny in self._NODE_LAYOUT:
            status = self._subsystems.get(key, "NOMINAL")
            points.append((key, short, QPointF(w * nx, h * ny), status))
        return points

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())

        # Blueprint frame
        painter.fillRect(QRectF(0, 0, w, h), QColor("#050A12"))
        painter.setPen(QPen(QColor("#1A2D42"), 1.0))
        painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 3, 3)

        # Blueprint grid lines
        painter.setPen(QPen(QColor(0, 229, 255, 18), 1.0))
        for gx in (0.25, 0.50, 0.75):
            painter.drawLine(QPointF(w * gx, 2), QPointF(w * gx, h - 2))
        painter.drawLine(QPointF(4, h * 0.50), QPointF(w - 4, h * 0.50))

        # Outer shield envelope
        shield_status = self._subsystems.get("SHIELDS", "NOMINAL")
        if shield_status != "OFFLINE" and self._shield_power > 0:
            sh_alpha = int(35 + 95 * (self._shield_power / 100.0))
            sh_col = QColor(0, 229, 255, sh_alpha) if shield_status == "NOMINAL" else QColor(255, 200, 61, sh_alpha)
            painter.setPen(QPen(sh_col, 1.2, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QRectF(w * 0.08, h * 0.07, w * 0.84, h * 0.86))

        # Hull silhouette by ship class
        hull = QPainterPath()
        if "valkyrie" in self._ship_class_id:
            # Sleek delta scout interceptor
            hull.moveTo(w * 0.88, h * 0.50)
            hull.lineTo(w * 0.58, h * 0.24)
            hull.lineTo(w * 0.20, h * 0.16)
            hull.lineTo(w * 0.14, h * 0.36)
            hull.lineTo(w * 0.14, h * 0.64)
            hull.lineTo(w * 0.20, h * 0.84)
            hull.lineTo(w * 0.58, h * 0.76)
            hull.closeSubpath()
        elif "horizon" in self._ship_class_id:
            # Science explorer with forward saucer ring & twin aft nacelles
            hull.moveTo(w * 0.86, h * 0.50)
            hull.lineTo(w * 0.68, h * 0.22)
            hull.lineTo(w * 0.44, h * 0.26)
            hull.lineTo(w * 0.16, h * 0.20)
            hull.lineTo(w * 0.16, h * 0.80)
            hull.lineTo(w * 0.44, h * 0.74)
            hull.lineTo(w * 0.68, h * 0.78)
            hull.closeSubpath()
        else:
            # Ishimura heavy industrial dreadnought
            hull.moveTo(w * 0.85, h * 0.36)
            hull.lineTo(w * 0.85, h * 0.64)
            hull.lineTo(w * 0.62, h * 0.80)
            hull.lineTo(w * 0.15, h * 0.80)
            hull.lineTo(w * 0.15, h * 0.20)
            hull.lineTo(w * 0.62, h * 0.20)
            hull.closeSubpath()

        painter.setPen(QPen(QColor("#00E5FF"), 1.3))
        painter.setBrush(QColor(0, 229, 255, 22))
        painter.drawPath(hull)

        # Class watermark
        painter.setFont(QFont("Consolas", 7, QFont.Weight.Bold))
        painter.setPen(QColor("#5C7A99"))
        painter.drawText(6, 12, f"HULL: {self._ship_class_id.upper()}")

        # Draw subsystem nodes & status labels
        for _key, short, pt, status in self._node_screen_points(w, h):
            if status == "NOMINAL":
                col = QColor("#39FF88")
            elif status == "DAMAGED":
                col = QColor("#FFC83D")
            else:
                col = QColor("#FF3B5C")

            painter.setPen(QPen(col, 1.4))
            painter.setBrush(QColor(col.red(), col.green(), col.blue(), 75))
            painter.drawEllipse(pt, 5.5, 5.5)

            painter.setPen(col)
            painter.drawText(
                QRectF(pt.x() - 22, pt.y() - 5, 44, 10),
                Qt.AlignmentFlag.AlignCenter,
                short,
            )

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            w = float(self.width())
            h = float(self.height())
            best_key: str | None = None
            best_dist = 20.0
            for key, _short, pt, _status in self._node_screen_points(w, h):
                d = math.hypot(pos.x() - pt.x(), pos.y() - pt.y())
                if d <= best_dist:
                    best_dist = d
                    best_key = key
            if best_key is not None:
                self.subsystem_clicked.emit(best_key)
                event.accept()
                return
        super().mousePressEvent(event)
