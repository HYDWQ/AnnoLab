"""Interactive annotation canvas: rectangles and polygons over a photo."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QImage, QPainter, QPainterPath,
                           QPen, QPixmap, QPolygonF)
from PySide6.QtWidgets import QWidget

import theme
from store import Annotation


class ImageCanvas(QWidget):
    changed = Signal()
    sam_requested = Signal(QPointF)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 320)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.CrossCursor)
        self._pixmap: QPixmap | None = None
        self._image_size = (1, 1)
        self._zoom = 1.0
        self._pan = QPointF(0, 0)
        self._annotations: list[Annotation] = []
        self._class_names: list[str] = []
        self._class_colors: list[str] = []
        self._tool = "rect"
        self._active_cls = 0
        self._selected = -1
        self._drawing = False
        self._start = QPointF()
        self._current = QPointF()
        self._poly: list[QPointF] = []
        self._show_boxes = True
        self._show_masks = True
        self._sam_busy = False
        self._sam_point: QPointF | None = None
        self._history: list[list[Annotation]] = []

    # -- data ---------------------------------------------------------------
    def set_context(self, annotations, class_names, class_colors):
        self._annotations = annotations
        self._class_names = class_names
        self._class_colors = class_colors
        self._selected = -1
        self.update()

    def annotations(self) -> list[Annotation]:
        return self._annotations

    def set_tool(self, tool: str):
        self._tool = tool
        self._poly.clear()
        self._drawing = False
        self.setCursor(Qt.CrossCursor if tool != "select" else Qt.ArrowCursor)
        self.update()

    def set_active_class(self, index: int):
        self._active_cls = index

    def set_visibility(self, boxes: bool, masks: bool):
        self._show_boxes, self._show_masks = boxes, masks
        self.update()

    def _snapshot(self):
        self._history.append([
            Annotation(a.kind, a.cls, [list(p) for p in a.pts], a.score)
            for a in self._annotations
        ])
        self._history = self._history[-30:]

    def undo(self) -> bool:
        if not self._history:
            return False
        previous = self._history.pop()
        self._annotations[:] = previous
        self._selected = -1
        self.changed.emit()
        self.update()
        return True

    def delete_selected(self):
        if 0 <= self._selected < len(self._annotations):
            self._snapshot()
            self._annotations.pop(self._selected)
            self._selected = -1
            self.changed.emit()
            self.update()

    def clear_polygon(self):
        self._poly.clear()
        self.update()

    def finish_polygon(self):
        if len(self._poly) >= 3:
            self._snapshot()
            pts = [[self._to_norm(p).x(), self._to_norm(p).y()] for p in self._poly]
            self._annotations.append(Annotation("polygon", self._active_cls, pts))
            self.changed.emit()
        self._poly.clear()
        self.update()

    # -- image --------------------------------------------------------------
    def load(self, path: str | Path) -> bool:
        import imaging
        # Undo history belongs to one picture: keeping it across images lets a
        # Ctrl+Z on image B splice image A's annotations into B (and the next
        # autosave writes them to disk).
        self._history.clear()
        self._selected = -1
        pix = imaging.read_pixmap(path)
        if pix.isNull():
            self._pixmap = None
            self.update()
            return False
        self._pixmap = pix
        self._image_size = (pix.width(), pix.height())
        self._zoom = 1.0
        self._pan = QPointF(0, 0)
        self.update()
        return True

    # -- geometry helpers ---------------------------------------------------
    def _fit_scale(self) -> float:
        if not self._pixmap:
            return 1.0
        iw, ih = self._image_size
        return min(self.width() / iw, self.height() / ih) * self._zoom

    def _origin(self, scale: float) -> QPointF:
        iw, ih = self._image_size
        return QPointF((self.width() - iw * scale) / 2 + self._pan.x(),
                       (self.height() - ih * scale) / 2 + self._pan.y())

    def _to_image(self, pos: QPointF) -> QPointF:
        scale = self._fit_scale()
        o = self._origin(scale)
        return QPointF((pos.x() - o.x()) / scale, (pos.y() - o.y()) / scale)

    def _to_norm(self, pos: QPointF) -> QPointF:
        p = self._to_image(pos)
        iw, ih = self._image_size
        return QPointF(max(0.0, min(1.0, p.x() / iw)), max(0.0, min(1.0, p.y() / ih)))

    # -- painting -----------------------------------------------------------
    def paintEvent(self, event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#20242B"))
        if not self._pixmap:
            p.setPen(QColor(theme.FAINT))
            p.drawText(self.rect(), Qt.AlignCenter, "尚未选择图像")
            return

        scale = self._fit_scale()
        o = self._origin(scale)
        target = QRectF(o.x(), o.y(), self._image_size[0] * scale, self._image_size[1] * scale)
        p.drawPixmap(target.toRect(), self._pixmap)

        for i, ann in enumerate(self._annotations):
            color = QColor(self._class_colors[ann.cls] if ann.cls < len(self._class_colors) else theme.ACCENT)
            selected = i == self._selected
            self._paint_annotation(p, ann, color, selected, o, scale)

        if self._drawing and self._tool == "rect":
            r = QRectF(self._start, self._current).normalized()
            p.setPen(QPen(QColor(theme.ACCENT), 1.6, Qt.DashLine))
            p.setBrush(QBrush(QColor(44, 107, 237, 40)))
            p.drawRect(r)

        if self._sam_point is not None:
            scale0 = self._fit_scale()
            o0 = self._origin(scale0)
            pt = QPointF(o0.x() + self._sam_point.x() * self._image_size[0] * scale0,
                         o0.y() + self._sam_point.y() * self._image_size[1] * scale0)
            p.setPen(QPen(QColor(theme.ACCENT), 2))
            p.setBrush(QBrush(QColor(44, 107, 237, 90)))
            p.drawEllipse(pt, 7, 7)
            p.setBrush(Qt.NoBrush)

        if self._poly:
            poly = QPolygonF([QPointF(o.x() + pt.x() * self._image_size[0] * scale,
                                      o.y() + pt.y() * self._image_size[1] * scale)
                              for pt in self._poly])
            p.setPen(QPen(QColor(theme.ACCENT), 1.6))
            p.drawPolyline(poly + QPolygonF([self._poly_point_to_screen(self._poly[0], o, scale)]))
            for pt in poly:
                p.setBrush(QColor(theme.ACCENT))
                p.drawEllipse(pt, 3.2, 3.2)
            p.setBrush(Qt.NoBrush)

    def _poly_point_to_screen(self, pt: QPointF, o: QPointF, scale: float) -> QPointF:
        return QPointF(o.x() + pt.x() * self._image_size[0] * scale,
                       o.y() + pt.y() * self._image_size[1] * scale)

    def _paint_annotation(self, p: QPainter, ann: Annotation, color: QColor,
                          selected: bool, o: QPointF, scale: float):
        iw, ih = self._image_size
        width = 2.4 if selected else 1.6
        if selected:
            color = QColor(color)
            color.setAlpha(255)
        pen = QPen(color, width)
        if ann.kind == "rect" and self._show_boxes:
            (x1, y1), (x2, y2) = ann.pts
            rect = QRectF(o.x() + x1 * iw * scale, o.y() + y1 * ih * scale,
                          (x2 - x1) * iw * scale, (y2 - y1) * ih * scale)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawRect(rect)
            self._paint_tag(p, color, QPointF(rect.left(), rect.top()), ann)
        elif ann.kind == "polygon" and self._show_masks:
            poly = QPolygonF([QPointF(o.x() + x * iw * scale, o.y() + y * ih * scale)
                              for x, y in ann.pts])
            fill = QColor(color)
            fill.setAlpha(56)
            p.setPen(pen)
            p.setBrush(fill)
            p.drawPolygon(poly)
            p.setBrush(Qt.NoBrush)
            if ann.pts:
                self._paint_tag(p, color, poly[0], ann)

    def _paint_tag(self, p: QPainter, color: QColor, pt: QPointF, ann: Annotation):
        name = self._class_names[ann.cls] if ann.cls < len(self._class_names) else str(ann.cls)
        text = f"{name} {ann.score:.2f}" if ann.score < 1.0 else name
        f = QFont(self.font())
        f.setPointSizeF(7.5)
        p.setFont(f)
        w = p.fontMetrics().horizontalAdvance(text) + 10
        box = QRectF(pt.x(), pt.y() - 16, w, 15)
        p.fillRect(box, color)
        p.setPen(QColor("white"))
        p.drawText(box, Qt.AlignCenter, text)

    # -- interaction --------------------------------------------------------
    def mousePressEvent(self, event):  # noqa: N802
        if not self._pixmap:
            return
        pos = event.position()
        if event.button() == Qt.MiddleButton:
            self._pan_start = pos - self._pan
            return
        if event.button() != Qt.LeftButton:
            return

        if self._tool == "sam":
            self._sam_point = self._to_norm(pos)
            self._sam_busy = True
            self.update()
            self.sam_requested.emit(self._sam_point)
            return

        if self._tool == "polygon":
            self._poly.append(self._to_norm(pos))
            self.update()
            return

        if self._tool == "rect":
            self._drawing = True
            self._start = pos
            self._current = pos
            return

        # select tool: hit test top-most annotation
        self._selected = self._hit_test(pos)
        self.update()

    def mouseMoveEvent(self, event):  # noqa: N802
        if event.buttons() & Qt.MiddleButton and self._pixmap:
            self._pan = event.position() - self._pan_start
            self.update()
            return
        if self._drawing:
            self._current = event.position()
            self.update()

    def mouseReleaseEvent(self, event):  # noqa: N802
        if not self._pixmap or event.button() != Qt.LeftButton:
            return
        if self._drawing and self._tool == "rect":
            self._drawing = False
            a, b = self._to_norm(self._start), self._to_norm(event.position())
            x1, x2 = sorted((a.x(), b.x()))
            y1, y2 = sorted((a.y(), b.y()))
            if (x2 - x1) > 0.005 and (y2 - y1) > 0.005:
                self._snapshot()
                self._annotations.append(Annotation("rect", self._active_cls,
                                                    [[x1, y1], [x2, y2]]))
                self.changed.emit()
            self.update()

    def mouseDoubleClickEvent(self, event):  # noqa: N802
        if self._tool == "polygon" and self._poly:
            self.finish_polygon()

    def wheelEvent(self, event):  # noqa: N802
        if not self._pixmap:
            return
        step = 1.1 if event.angleDelta().y() > 0 else 1 / 1.1
        self._zoom = max(0.2, min(8.0, self._zoom * step))
        self.update()

    def keyPressEvent(self, event):  # noqa: N802
        if event.key() == Qt.Key_Z and event.modifiers() & Qt.ControlModifier:
            self.undo()
            return
        if event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.delete_selected()
        elif event.key() == Qt.Key_Escape:
            self.clear_polygon()
        elif event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.finish_polygon()
        else:
            super().keyPressEvent(event)

    def sam_done(self):
        self._sam_busy = False
        self._sam_point = None
        self.update()

    def _hit_test(self, pos: QPointF) -> int:
        scale = self._fit_scale()
        o = self._origin(scale)
        iw, ih = self._image_size
        for i in range(len(self._annotations) - 1, -1, -1):
            ann = self._annotations[i]
            if ann.kind == "rect":
                (x1, y1), (x2, y2) = ann.pts
                rect = QRectF(o.x() + x1 * iw * scale, o.y() + y1 * ih * scale,
                              (x2 - x1) * iw * scale, (y2 - y1) * ih * scale)
                if rect.contains(pos):
                    return i
            else:
                poly = QPolygonF([QPointF(o.x() + x * iw * scale, o.y() + y * ih * scale)
                                  for x, y in ann.pts])
                if poly.containsPoint(pos, Qt.OddEvenFill):
                    return i
        return -1
