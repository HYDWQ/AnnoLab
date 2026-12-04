"""Vector icons drawn at runtime so they can follow the theme colours."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QIcon, QPainter, QPainterPath, QPen,
                           QPixmap, QPolygonF)

import theme


def _pen(color: str, width: float = 1.7) -> QPen:
    p = QPen(QColor(color))
    p.setWidthF(width)
    p.setCapStyle(Qt.RoundCap)
    p.setJoinStyle(Qt.RoundJoin)
    return p


def _draw(name: str, p: QPainter, r: QRectF, color: str) -> None:
    p.setPen(_pen(color))
    p.setBrush(Qt.NoBrush)
    x, y, w, h = r.x(), r.y(), r.width(), r.height()

    def rr(xx, yy, ww, hh, rad=1.6):
        p.drawRoundedRect(QRectF(xx, yy, ww, hh), rad, rad)

    if name == "dashboard":
        s = w * 0.38
        rr(x, y, s, s)
        rr(x + w - s, y, s, s)
        rr(x, y + h - s, s, s)
        rr(x + w - s, y + h - s, s, s)
    elif name == "dataset":
        path = QPainterPath()
        path.moveTo(x, y + h * 0.22)
        path.quadTo(x, y + h * 0.12, x + w * 0.12, y + h * 0.12)
        path.lineTo(x + w * 0.38, y + h * 0.12)
        path.lineTo(x + w * 0.5, y + h * 0.3)
        path.lineTo(x + w * 0.9, y + h * 0.3)
        path.quadTo(x + w, y + h * 0.3, x + w, y + h * 0.42)
        path.lineTo(x + w, y + h * 0.82)
        path.quadTo(x + w, y + h * 0.92, x + w * 0.88, y + h * 0.92)
        path.lineTo(x + w * 0.12, y + h * 0.92)
        path.quadTo(x, y + h * 0.92, x, y + h * 0.82)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "model":
        cx, cy = x + w / 2, y + h / 2
        top = QPolygonF([QPointF(cx, y), QPointF(x + w, y + h * 0.25),
                         QPointF(x + w, y + h * 0.75), QPointF(cx, y + h),
                         QPointF(x, y + h * 0.75), QPointF(x, y + h * 0.25)])
        p.drawPolygon(top)
        p.drawLine(QPointF(cx, cy), QPointF(x + w, y + h * 0.25))
        p.drawLine(QPointF(cx, cy), QPointF(x, y + h * 0.25))
        p.drawLine(QPointF(cx, cy), QPointF(cx, y + h))
    elif name == "pen":
        path = QPainterPath()
        path.moveTo(x + w * 0.12, y + h * 0.88)
        path.lineTo(x + w * 0.22, y + h * 0.6)
        path.lineTo(x + w * 0.72, y + h * 0.1)
        path.lineTo(x + w * 0.9, y + h * 0.28)
        path.lineTo(x + w * 0.4, y + h * 0.78)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(x + w * 0.22, y + h * 0.6), QPointF(x + w * 0.4, y + h * 0.78))
    elif name == "polygon":
        pts = [QPointF(x + w * 0.5, y), QPointF(x + w, y + h * 0.34),
               QPointF(x + w * 0.82, y + h), QPointF(x + w * 0.18, y + h),
               QPointF(x, y + h * 0.34)]
        path = QPainterPath(pts[0])
        for pt in pts[1:]:
            path.lineTo(pt)
        path.closeSubpath()
        p.drawPath(path)
        p.setBrush(QBrush(QColor(color)))
        for pt in pts:
            p.drawEllipse(pt, 1.5, 1.5)
    elif name == "select":
        p.drawPolygon(QPolygonF([QPointF(x + w * 0.25, y), QPointF(x + w * 0.25, y + h * 0.62),
                                 QPointF(x + w * 0.42, y + h * 0.48), QPointF(x + w * 0.58, y + h * 0.92),
                                 QPointF(x + w * 0.72, y + h * 0.84), QPointF(x + w * 0.56, y + h * 0.42),
                                 QPointF(x + w * 0.78, y + h * 0.36)]))
    elif name == "wand":
        p.drawLine(QPointF(x + w * 0.82, y + h * 0.18), QPointF(x + w * 0.18, y + h * 0.82))
        for cx, cy, r in ((0.2, 0.2, 0.1), (0.82, 0.5, 0.08), (0.55, 0.1, 0.07)):
            p.drawLine(QPointF(x + w * (cx - r), y + h * cy), QPointF(x + w * (cx + r), y + h * cy))
            p.drawLine(QPointF(x + w * cx, y + h * (cy - r)), QPointF(x + w * cx, y + h * (cy + r)))
    elif name == "chart":
        for i, hh in enumerate((0.5, 0.9, 0.65, 0.8)):
            bx = x + i * w * 0.28
            p.drawLine(QPointF(bx, y + h), QPointF(bx, y + h * (1 - hh)))
        p.drawLine(QPointF(x, y + h), QPointF(x + w, y + h))
    elif name == "inference":
        path = QPainterPath()
        path.moveTo(x, y + h * 0.8)
        path.lineTo(x + w * 0.35, y + h * 0.45)
        path.lineTo(x + w * 0.55, y + h * 0.62)
        path.lineTo(x + w, y + h * 0.15)
        p.drawPath(path)
        p.drawLine(QPointF(x + w * 0.62, y + h * 0.15), QPointF(x + w, y + h * 0.15))
        p.drawLine(QPointF(x + w, y + h * 0.15), QPointF(x + w, y + h * 0.5))
    elif name == "settings":
        p.drawEllipse(QPointF(x + w / 2, y + h / 2), w * 0.18, w * 0.18)
        p.drawEllipse(QPointF(x + w / 2, y + h / 2), w * 0.36, w * 0.36)
        for i in range(8):
            import math
            a = math.pi * 2 * i / 8
            p.drawLine(QPointF(x + w / 2 + math.cos(a) * w * 0.36, y + h / 2 + math.sin(a) * h * 0.36),
                       QPointF(x + w / 2 + math.cos(a) * w * 0.48, y + h / 2 + math.sin(a) * h * 0.48))
    elif name == "plus":
        p.drawLine(QPointF(x + w / 2, y), QPointF(x + w / 2, y + h))
        p.drawLine(QPointF(x, y + h / 2), QPointF(x + w, y + h / 2))
    elif name == "upload":
        p.drawLine(QPointF(x + w / 2, y + h * 0.15), QPointF(x + w / 2, y + h * 0.62))
        p.drawLine(QPointF(x + w * 0.28, y + h * 0.38), QPointF(x + w / 2, y + h * 0.15))
        p.drawLine(QPointF(x + w * 0.72, y + h * 0.38), QPointF(x + w / 2, y + h * 0.15))
        p.drawLine(QPointF(x, y + h * 0.72), QPointF(x, y + h * 0.88))
        p.drawLine(QPointF(x, y + h * 0.88), QPointF(x + w, y + h * 0.88))
        p.drawLine(QPointF(x + w, y + h * 0.72), QPointF(x + w, y + h * 0.88))
    elif name == "play":
        path = QPainterPath()
        path.moveTo(x + w * 0.3, y + h * 0.15)
        path.lineTo(x + w * 0.85, y + h * 0.5)
        path.lineTo(x + w * 0.3, y + h * 0.85)
        path.closeSubpath()
        p.setBrush(QBrush(QColor(color)))
        p.drawPath(path)
    elif name == "save":
        rr(x + w * 0.12, y + h * 0.12, w * 0.76, h * 0.76, 2)
        p.drawLine(QPointF(x + w * 0.33, y + h * 0.12), QPointF(x + w * 0.33, y + h * 0.4))
        p.drawLine(QPointF(x + w * 0.33, y + h * 0.4), QPointF(x + w * 0.62, y + h * 0.4))
    elif name == "folder":
        path = QPainterPath()
        path.moveTo(x + w * 0.1, y + h * 0.3)
        path.lineTo(x + w * 0.45, y + h * 0.3)
        path.lineTo(x + w * 0.55, y + h * 0.42)
        path.lineTo(x + w * 0.9, y + h * 0.42)
        path.lineTo(x + w * 0.9, y + h * 0.82)
        path.lineTo(x + w * 0.1, y + h * 0.82)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "refresh":
        p.drawArc(QRectF(x + w * 0.12, y + h * 0.12, w * 0.76, h * 0.76), 40 * 16, 280 * 16)
        p.drawLine(QPointF(x + w * 0.82, y + h * 0.2), QPointF(x + w * 0.86, y + h * 0.05))
        p.drawLine(QPointF(x + w * 0.82, y + h * 0.2), QPointF(x + w * 0.66, y + h * 0.16))
    elif name == "export":
        p.drawLine(QPointF(x + w / 2, y + h * 0.15), QPointF(x + w / 2, y + h * 0.62))
        p.drawLine(QPointF(x + w * 0.3, y + h * 0.4), QPointF(x + w / 2, y + h * 0.65))
        p.drawLine(QPointF(x + w * 0.7, y + h * 0.4), QPointF(x + w / 2, y + h * 0.65))
        p.drawLine(QPointF(x, y + h * 0.85), QPointF(x + w, y + h * 0.85))
    elif name == "search":
        p.drawEllipse(QPointF(x + w * 0.42, y + h * 0.42), w * 0.26, h * 0.26)
        p.drawLine(QPointF(x + w * 0.61, y + h * 0.61), QPointF(x + w * 0.88, y + h * 0.88))
    elif name == "left":
        p.drawLine(QPointF(x + w * 0.62, y + h * 0.2), QPointF(x + w * 0.3, y + h * 0.5))
        p.drawLine(QPointF(x + w * 0.3, y + h * 0.5), QPointF(x + w * 0.62, y + h * 0.8))
    elif name == "right":
        p.drawLine(QPointF(x + w * 0.38, y + h * 0.2), QPointF(x + w * 0.7, y + h * 0.5))
        p.drawLine(QPointF(x + w * 0.7, y + h * 0.5), QPointF(x + w * 0.38, y + h * 0.8))
    elif name == "trash":
        rr(x + w * 0.2, y + h * 0.3, w * 0.6, h * 0.55, 1.6)
        p.drawLine(QPointF(x + w * 0.12, y + h * 0.26), QPointF(x + w * 0.88, y + h * 0.26))
        p.drawLine(QPointF(x + w * 0.4, y + h * 0.15), QPointF(x + w * 0.6, y + h * 0.15))
    elif name == "eye":
        path = QPainterPath()
        path.moveTo(x, y + h / 2)
        path.quadTo(x + w * 0.5, y - h * 0.15, x + w, y + h / 2)
        path.quadTo(x + w * 0.5, y + h * 1.15, x, y + h / 2)
        p.drawPath(path)
        p.drawEllipse(QPointF(x + w / 2, y + h / 2), w * 0.11, h * 0.11)
    elif name == "lock":
        rr(x + w * 0.2, y + h * 0.45, w * 0.6, h * 0.42, 2)
        p.drawArc(QRectF(x + w * 0.3, y + h * 0.14, w * 0.4, h * 0.45), 0, 180 * 16)


def icon(name: str, color: str = theme.INK_2, size: int = 18) -> QIcon:
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    pad = size * 0.14
    _draw(name, p, QRectF(pad, pad, size - 2 * pad, size - 2 * pad), color)
    p.end()
    return QIcon(pm)


def pixmap(name: str, color: str = theme.INK_2, size: int = 18) -> QPixmap:
    return icon(name, color, size).pixmap(size, size)
