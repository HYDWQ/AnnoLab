"""Annotation workspace: canvas + class panel + filmstrip."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, QThread, Qt, Signal
from PySide6.QtGui import QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import QMessageBox
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QInputDialog, QLabel,
                               QListWidget, QListWidgetItem, QPushButton,
                               QVBoxLayout, QWidget)

import icons
import imaging
import inference
import store
import theme
import widgets
from canvas import ImageCanvas
from store import Annotation, Project


class ToolButton(QPushButton):
    def __init__(self, icon_name: str, tooltip: str, tool: str):
        super().__init__()
        self.tool = tool
        self.setCheckable(True)
        self.setFixedSize(32, 32)
        self.setToolTip(tooltip)
        self.setIcon(icons.icon(icon_name, theme.INK_2, 16))
        self.setIconSize(QSize(16, 16))
        self.setStyleSheet(
            f"QPushButton{{border:none;border-radius:8px;background:transparent;}}"
            f"QPushButton:hover{{background:#F2F5FA;}}"
            f"QPushButton:checked{{background:{theme.ACCENT_SOFT};}}")


class AnnotatePage(QWidget):
    changed = Signal()

    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self.project = project
        self.dataset = project.datasets[0] if project.datasets else None
        self.index = 0
        self._loading = False
        self._thumb_worker: ThumbWorker | None = None
        self._class_checks: list[QWidget] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = widgets.PageHeader("标注工作台", "")
        self.header = header
        self.dataset_combo = QComboBox()
        self.dataset_combo.setMinimumWidth(210)
        self.dataset_combo.setMaximumWidth(280)
        self.dataset_combo.currentIndexChanged.connect(self._on_dataset_changed)
        header.add_widget(self.dataset_combo)
        self.btn_delete_ds = QPushButton()
        self.btn_delete_ds.setFixedSize(26, 26)
        self.btn_delete_ds.setIcon(icons.icon("trash", theme.MUTED, 17))
        self.btn_delete_ds.setToolTip("删除当前数据集（含其标注和预测）")
        self.btn_delete_ds.setStyleSheet("QPushButton{border:1px solid #E6EAF0;border-radius:7px;background:white;}")
        self.btn_delete_ds.clicked.connect(self._delete_dataset)
        header.add_widget(self.btn_delete_ds)
        self.demo_pill = widgets.Pill("示例项目", "blue")
        header.add_widget(self.demo_pill)
        self.btn_prev = header.add_button("上一张", "", "left")
        self.btn_next = header.add_button("下一张", "", "right")
        self.btn_export = header.add_button("导出", "", "export")
        self.btn_save = header.add_button("保存", "primary", "save")
        self.btn_prev.clicked.connect(lambda: self.step(-1))
        self.btn_next.clicked.connect(lambda: self.step(1))
        self.btn_save.clicked.connect(self.save_current)
        self.btn_export.clicked.connect(self.export_dataset)
        root.addWidget(header)

        body = QWidget()
        lay = QHBoxLayout(body)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(12)

        lay.addWidget(self._toolbar())
        lay.addWidget(self._stage(), 1)
        lay.addWidget(self._panel())
        self._set_tool("rect")
        root.addWidget(body, 1)
        self._bind_shortcuts()

        self.reload()

    # ------------------------------------------------------------------
    def _toolbar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("card")
        bar.setFixedWidth(46)
        lay = QVBoxLayout(bar)
        lay.setContentsMargins(7, 8, 7, 8)
        lay.setSpacing(4)
        self.tools = []
        for icon_name, tip, tool in (("select", "选择", "select"),
                                     ("plus", "矩形", "rect"),
                                     ("polygon", "多边形", "polygon"),
                                     ("wand", "SAM 点选分割", "sam"),
                                     ("trash", "删除选中", "delete")):
            btn = ToolButton(icon_name, tip, tool)
            if tool == "delete":
                btn.setCheckable(False)
                btn.clicked.connect(self._delete)
            else:
                btn.clicked.connect(lambda _=False, t=tool: self._set_tool(t))
                self.tools.append(btn)
            lay.addWidget(btn)
        lay.addStretch(1)
        self.tools[1].setChecked(True)
        return bar

    def _bind_shortcuts(self):
        QShortcut(QKeySequence("R"), self, activated=lambda: self._set_tool("rect"))
        QShortcut(QKeySequence("P"), self, activated=lambda: self._set_tool("polygon"))
        QShortcut(QKeySequence("S"), self, activated=lambda: self._set_tool("select"))
        QShortcut(QKeySequence("M"), self, activated=lambda: self._set_tool("sam"))
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self.step(-1))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self.step(1))
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self._undo)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self.save_current)

    def _undo(self):
        if self.canvas.undo():
            self._update_counts()
            self.status.setText("已撤销上一步")

    def _set_tool(self, tool: str):
        for btn in self.tools:
            btn.setChecked(btn.tool == tool)
        self.canvas.set_tool(tool)

    def _delete(self):
        self.canvas.delete_selected()
        self._update_counts()

    def _stage(self) -> QWidget:
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        bar = QWidget()
        bar.setFixedHeight(40)
        h = QHBoxLayout(bar)
        h.setContentsMargins(12, 0, 12, 0)
        self.name_label = widgets.label("—", bold=True)
        h.addWidget(self.name_label)
        self.count_pill = widgets.Pill("0 个标注", "")
        h.addWidget(self.count_pill)
        self.size_label = widgets.label("—", "faint")
        h.addWidget(self.size_label)
        h.addStretch(1)
        self.zoom_label = widgets.label("缩放 100%", "faint")
        h.addWidget(self.zoom_label)
        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet(f"background:{theme.LINE_SOFT};")
        lay.addWidget(bar)
        lay.addWidget(sep)

        self.canvas = ImageCanvas()
        self.canvas.changed.connect(self._on_canvas_changed)
        self.canvas.sam_requested.connect(self._on_sam_request)
        lay.addWidget(self.canvas, 1)

        self.film = QListWidget()
        self.film.setViewMode(QListWidget.IconMode)
        self.film.setFlow(QListWidget.LeftToRight)
        self.film.setResizeMode(QListWidget.Adjust)
        self.film.setIconSize(QSize(86, 52))
        self.film.setGridSize(QSize(94, 60))
        self.film.setSpacing(2)
        self.film.setFixedHeight(76)
        self.film.setStyleSheet("QListWidget{background:white;border-top:1px solid #EFF2F6;}")
        self.film.currentRowChanged.connect(self._on_film)
        lay.addWidget(self.film)

        self.status = QLabel("")
        self.status.setObjectName("faint")
        self.status.setFixedHeight(28)
        self.status.setStyleSheet(
            f"color:{theme.FAINT}; font-size:11px; padding-left:12px;"
            f"background:#FBFCFE; border-top:1px solid {theme.LINE_SOFT};")
        lay.addWidget(self.status)
        return card

    def _panel(self) -> QWidget:
        card = QFrame()
        card.setObjectName("card")
        card.setFixedWidth(296)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        lay.addWidget(widgets.label("类别", "sectionTitle"))
        self.classList = QVBoxLayout()
        self.classList.setSpacing(2)
        lay.addLayout(self.classList)
        add = QPushButton("  + 新建类别")
        add.setObjectName("ghost")
        add.clicked.connect(self._add_class)
        lay.addWidget(add)

        lay.addWidget(widgets.hline())
        lay.addWidget(widgets.label("当前图层", "sectionTitle"))
        self.layer_list = QVBoxLayout()
        self.layer_list.setSpacing(2)
        lay.addLayout(self.layer_list)

        lay.addWidget(widgets.hline())
        lay.addWidget(widgets.label("工具栏与快捷键", "sectionTitle"))
        grid = QWidget()
        gl = QHBoxLayout(grid)
        gl.setContentsMargins(0, 0, 0, 0)
        for text, key in (("矩形", "R"), ("多边形", "P"), ("删除", "Del"), ("撤销", "Ctrl Z")):
            col = QVBoxLayout()
            col.setSpacing(1)
            col.addWidget(widgets.label(text, "muted"))
            col.addWidget(widgets.label(key, "faint"))
            gl.addLayout(col)
        lay.addWidget(grid)

        lay.addStretch(1)
        lay.addWidget(widgets.hline())
        lay.addWidget(widgets.label("图像信息", "sectionTitle"))
        self.info_source = widgets.KVRow("来源", "—")
        self.info_size = widgets.KVRow("尺寸", "—")
        self.info_count = widgets.KVRow("标注数", "0")
        for w in (self.info_source, self.info_size, self.info_count):
            lay.addWidget(w)
        return card

    # ------------------------------------------------------------------
    def _on_dataset_changed(self, index: int):
        if index < 0 or index >= len(self.project.datasets):
            return
        dataset = self.project.datasets[index]
        if self.dataset is not None and dataset.id == self.dataset.id:
            return
        self.save_current()
        self.dataset = dataset
        self.index = 0
        self.reload()

    def _delete_dataset(self):
        dataset = self.dataset
        if dataset is None:
            return
        answer = QMessageBox.question(
            self, "删除数据集",
            f"删除数据集「{dataset.name}」（{dataset.count} 张图）？\n\n"
            "会同时删除它的标注和预测，且不能撤销。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        prefix = dataset.id + "/"
        for mapping in (self.project.annotations, self.project.predictions):
            for key in [k for k in mapping if k.startswith(prefix)]:
                mapping.pop(key, None)
        self.project.datasets.remove(dataset)
        self.dataset = self.project.datasets[0] if self.project.datasets else None
        self.index = 0
        self.project.save()
        self.reload()
        self.status.setText(f"已删除数据集「{dataset.name}」")
        self.changed.emit()

    def set_dataset_by_id(self, dataset_id: str):
        for dataset in self.project.datasets:
            if dataset.id == dataset_id:
                self.save_current()
                self.dataset = dataset
                self.index = 0
                self.reload()
                return

    def _sync_dataset_combo(self):
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        for dataset in self.project.datasets:
            self.dataset_combo.addItem(f"{dataset.name}（{dataset.count} 张）")
        if self.dataset in self.project.datasets:
            self.dataset_combo.setCurrentIndex(self.project.datasets.index(self.dataset))
        self.dataset_combo.blockSignals(False)
        self.demo_pill.setVisible(bool(self.project.demo) and self.dataset is not None
                                  and self.project.datasets
                                  and self.dataset.id == self.project.datasets[0].id)

    def reload(self):
        if self.dataset not in self.project.datasets:
            self.dataset = self.project.datasets[0] if self.project.datasets else None
        self._sync_dataset_combo()
        self._rebuild_classes()
        self._rebuild_film()
        if self.dataset and self.dataset.images:
            self.index = min(self.index, len(self.dataset.images) - 1)
            self.load_image(self.index)
        else:
            self.canvas.load("")
            self.header.sub.setText("尚未导入数据集")

    def _rebuild_classes(self):
        widgets.clear_layout(self.classList)
        self._class_checks = []
        for i, cls in enumerate(self.project.classes):
            row = QFrame()
            row.setFixedHeight(32)
            row.setStyleSheet(f"QFrame{{border-radius:7px;}}")
            if i == self.canvas._active_cls:
                row.setStyleSheet(f"QFrame{{border-radius:7px;background:{theme.ACCENT_SOFT};}}")
            h = QHBoxLayout(row)
            h.setContentsMargins(8, 0, 8, 0)
            h.setSpacing(9)
            sw = QLabel()
            sw.setFixedSize(10, 10)
            sw.setStyleSheet(f"background:{cls.get('color', '#94A3B8')}; border-radius:3px;")
            h.addWidget(sw)
            name = widgets.label(cls["name"])
            h.addWidget(name)
            h.addStretch(1)
            count = sum(1 for a in self.canvas.annotations() if a.cls == i)
            h.addWidget(widgets.label(str(count), "faint"))
            remove = QPushButton()
            remove.setFixedSize(18, 18)
            remove.setIcon(icons.icon("trash", theme.FAINT, 18))
            remove.setCursor(Qt.PointingHandCursor)
            remove.setStyleSheet("QPushButton{border:none;background:transparent;}")
            remove.setToolTip("删除该类别及其标注")
            remove.clicked.connect(lambda _=False, idx=i: self._delete_class(idx))
            h.addWidget(remove)
            row.mousePressEvent = lambda _e, idx=i: self._pick_class(idx)
            self.classList.addWidget(row)

    def _delete_class(self, index: int):
        if not (0 <= index < len(self.project.classes)):
            return
        if len(self.project.classes) <= 1:
            QMessageBox.information(self, "删除类别",
                                    "至少要保留一个类别。先新建一个再删除这个。")
            return
        name = self.project.classes[index]["name"]
        total = sum(1 for anns in self.project.annotations.values()
                    for a in anns if a.cls == index)
        preds = sum(1 for anns in self.project.predictions.values()
                    for a in anns if a.cls == index)
        message = f"删除类别「{name}」？"
        if total or preds:
            message += f"\n\n会同时删除该类的 {total} 个标注、{preds} 个预测。"
        answer = QMessageBox.question(self, "删除类别", message,
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        for mapping in (self.project.annotations, self.project.predictions):
            for key in list(mapping):
                kept = []
                for ann in mapping[key]:
                    if ann.cls == index:
                        continue
                    if ann.cls > index:
                        ann.cls -= 1
                    kept.append(ann)
                mapping[key] = kept
        self.project.classes.pop(index)
        self.project.save()
        self.canvas._active_cls = max(0, min(self.canvas._active_cls, len(self.project.classes) - 1))
        self.load_image(self.index)
        self._rebuild_classes()
        self.status.setText(f"已删除类别「{name}」")

    def _pick_class(self, index: int):
        self.canvas.set_active_class(index)
        self._rebuild_classes()

    def _add_class(self):
        name, ok = QInputDialog.getText(self, "新建类别", "类别名称")
        if ok and name.strip():
            color = theme.CLASS_COLORS[len(self.project.classes) % 8]
            self.project.classes.append({"name": name.strip(), "color": color})
            self.project.save()
            self.canvas._class_names = [c["name"] for c in self.project.classes]
            self.canvas._class_colors = [c.get("color", "#94A3B8") for c in self.project.classes]
            self._rebuild_classes()

    def _rebuild_film(self):
        self._stop_film_worker()
        self.film.blockSignals(True)
        self.film.clear()
        paths: list[Path] = []
        if self.dataset:
            # 2x the 86x52 icon so the strip stays sharp on HiDPI screens.
            for img in self.dataset.images:
                paths.append(self.project.image_path(self.dataset.id, img))
            for img in self.dataset.images:
                item = QListWidgetItem(QIcon(), "")
                item.setToolTip(img)
                self.film.addItem(item)
        self.film.blockSignals(False)
        if not paths:
            return
        worker = ThumbWorker(paths, 172, 104, self)
        worker.ready.connect(self._on_thumb_ready)
        worker.finished.connect(self._on_thumbs_done)
        worker.finished.connect(worker.deleteLater)
        self._thumb_worker = worker
        worker.start()

    def _on_thumbs_done(self):
        # Drop the reference: ``deleteLater`` destroys the C++ object, and a
        # stale Python handle would make the next isRunning() call raise.
        # Only the *current* worker may clear it — a stopped worker still emits
        # ``finished`` and would otherwise wipe its successor's handle.
        if self.sender() is self._thumb_worker:
            self._thumb_worker = None

    def _on_thumb_ready(self, row: int, image: QImage):
        item = self.film.item(row)
        if item is not None:
            item.setIcon(QIcon(QPixmap.fromImage(image)))

    def _stop_film_worker(self):
        worker = self._thumb_worker
        if worker is None:
            return
        self._thumb_worker = None
        try:
            if worker.isRunning():
                worker.request_stop()
                worker.wait(2000)
        except RuntimeError:
            # Already deleted by deleteLater; nothing left to wait for.
            pass

    def _on_film(self, row: int):
        if row >= 0 and row != self.index:
            self.save_current()
            self.load_image(row)

    def load_image(self, index: int):
        if not self.dataset or not self.dataset.images:
            return
        self.index = max(0, min(index, len(self.dataset.images) - 1))
        image = self.dataset.images[self.index]
        path = self.project.image_path(self.dataset.id, image)
        self._loading = True
        ok = self.canvas.load(path)
        key = self.project.key_for(self.dataset.id, image)
        self.canvas.set_context(self.project.annotations.setdefault(key, []),
                                [c["name"] for c in self.project.classes],
                                [c.get("color", "#94A3B8") for c in self.project.classes])
        self._loading = False
        self.name_label.setText(Path(image).name)
        self.header.sub.setText(f"{self.dataset.name} / {image}")
        self.film.blockSignals(True)
        self.film.setCurrentRow(self.index)
        self.film.blockSignals(False)
        if self.canvas._pixmap:
            w, h = self.canvas._image_size
            self.size_label.setText(f"{w} × {h}")
            self.info_size.layout().itemAt(2).widget().setText(f"{w} × {h}")
        self.info_source.layout().itemAt(2).widget().setText(self.dataset.name)
        self.status.setText(
            f"图像 {self.index + 1} / {len(self.dataset.images)}   ·   "
            f"{'已加载' if ok else '无法读取'}   ·   左键绘制，中键平移，滚轮缩放")
        self._update_counts()

    def _update_counts(self):
        count = len(self.canvas.annotations())
        self.count_pill.setText(f"{count} 个标注")
        self.info_count.layout().itemAt(2).widget().setText(str(count))
        self._rebuild_layers()
        self._rebuild_classes()
        self.zoom_label.setText(f"缩放 {int(self.canvas._zoom * 100)}%")

    def _rebuild_layers(self):
        widgets.clear_layout(self.layer_list)
        for i, ann in enumerate(self.canvas.annotations()[:6]):
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            sw = QLabel()
            sw.setFixedSize(8, 8)
            color = self.project.class_color(ann.cls)
            sw.setStyleSheet(f"background:{color}; border-radius:2px;")
            h.addWidget(sw)
            kind = "矩形" if ann.kind == "rect" else "多边形"
            h.addWidget(widgets.label(f"{self.project.class_name(ann.cls)} · {kind}", "muted"))
            h.addStretch(1)
            self.layer_list.addWidget(row)

    def step(self, delta: int):
        if not self.dataset:
            return
        self.save_current()
        self.load_image(self.index + delta)

    def export_dataset(self):
        if self.dataset is None:
            QMessageBox.information(self, "导出", "还没有可导出的数据集。")
            return
        if getattr(self, "_export_worker", None) is not None:
            return                       # already running
        self.save_current()
        dataset = self.dataset
        # Snapshot the parts/boxes in the UI thread: the worker walks them while
        # the user can still draw boxes, and mutating the project's dicts under
        # a running loop would raise "dictionary changed size during iteration".
        splits = {key: list(names) for key, names in dataset.parts.items() if names}
        if not splits:
            splits = {"all": list(dataset.images)}
        jobs = {}
        for split, names in splits.items():
            jobs[split] = [
                (str(self.project.image_path(dataset.id, name)),
                 [(a.cls, a.bbox()) for a in
                  self.project.annotations.get(self.project.key_for(dataset.id, name), [])])
                for name in names]
        target = self.project.root / "exports" / dataset.name
        categories = [{"name": c["name"]} for c in self.project.classes]
        self.btn_export.setEnabled(False)
        self.status.setText("正在导出 COCO …")
        worker = ExportWorker(jobs, categories, target)
        worker.progress.connect(self._on_export_progress)
        worker.done.connect(self._on_export_done)
        worker.failed.connect(self._on_export_failed)
        worker.finished.connect(self._on_export_finished)
        self._export_worker = worker
        worker.start()

    def _on_export_progress(self, done: int, total: int, label: str):
        if total:
            self.status.setText(f"正在导出 COCO {done}/{total} · {label}")

    def _on_export_done(self, result: dict):
        lines = []
        for split, (path, count, images) in result.items():
            lines.append(f"{split}: {images} 张 / {count} 个框 → {path.name}")
        QMessageBox.information(
            self, "已导出 COCO",
            "按训练/验证/测试拆分导出完成：\n\n" + "\n".join(lines) +
            f"\n\n目录：{next(iter(result.values()))[0].parent}")
        self.status.setText("已导出 COCO（按划分拆分）")

    def _on_export_failed(self, message: str):
        self.status.setText(f"导出失败：{message}")

    def _on_export_finished(self):
        worker = self.sender()
        if worker is self._export_worker:
            self._export_worker = None
        worker.deleteLater()
        if self.btn_export is not None:
            self.btn_export.setEnabled(True)

    def _on_canvas_changed(self):
        # An edit landed in the canvas: the project now differs from disk.
        self.project.touch()
        self._update_counts()

    def save_current(self):
        if not self.dataset or not self.dataset.images:
            return
        # Switching images used to rewrite the whole JSON document even when
        # nothing had changed; the revision counter makes that a no-op.
        if self.project.needs_save():
            self.project.save()
        self.status.setText(self.status.text().split("   ·   ")[0] + "   ·   已保存")

    # -- SAM point prompt ---------------------------------------------------
    def _sam_weights(self) -> str:
        configured = self.project.settings.get("sam_weights", "")
        if configured and Path(configured).exists():
            return configured
        for path in inference.list_weights():
            if inference.is_sam_weight(path):
                return str(path)
        return ""

    def _on_sam_request(self, point):
        if getattr(self, "_sam_thread", None) and self._sam_thread.isRunning():
            return
        weights = self._sam_weights()
        if not weights:
            self.canvas.sam_done()
            QMessageBox.information(
                self, "没有 SAM 权重",
                "请在 models/ 放入 SAM 3 权重（如 sam3.pt），\n"
                "或在「模型与权重」页先选中它。")
            return
        ok, reason = inference.sam_available()
        if not ok:
            self.canvas.sam_done()
            QMessageBox.information(self, "SAM 不可用", reason)
            return
        if self.dataset is None or not self.dataset.images:
            self.canvas.sam_done()
            return
        image = self.project.image_path(self.dataset.id, self.dataset.images[self.index])
        device = "cuda" if inference.probe()["cuda"] else "cpu"
        self.status.setText("SAM 正在分割…（首次加载权重约 10-30 秒）")
        self._sam_thread = SamWorker(weights, str(image), (point.x(), point.y()), device)
        self._sam_thread.ok.connect(self._on_sam_result)
        self._sam_thread.failed.connect(self._on_sam_error)
        self._sam_thread.finished.connect(self._sam_thread.deleteLater)
        self._sam_thread.start()

    def _on_sam_result(self, polygons):
        self.canvas.sam_done()
        if not polygons:
            self.status.setText("SAM 没有分割出区域，换个点再试")
            return
        best = polygons[0]
        self.canvas.annotations().append(
            Annotation("polygon", self.canvas._active_cls, best["points"], best["score"]))
        self.project.save()
        self._update_counts()
        self.status.setText(f"SAM 已添加 1 个掩码（{len(best['points'])} 个顶点，"
                            f"置信度 {best['score']:.2f}）")

    def _on_sam_error(self, message: str):
        self.canvas.sam_done()
        self.status.setText(f"SAM 失败：{message}")
        QMessageBox.information(self, "SAM 分割失败", message)

    def shutdown(self, msec: int = 3000):
        """Wait for a running SAM/export thread so it cannot outlive the window."""
        self._stop_film_worker()
        worker = getattr(self, "_sam_thread", None)
        if worker is not None and worker.isRunning():
            worker.wait(msec)
        worker = getattr(self, "_export_worker", None)
        if worker is not None and worker.isRunning():
            worker.wait(msec)

    def refresh(self):
        self.reload()


class ThumbWorker(QThread):
    """Decodes filmstrip thumbnails off the UI thread.

    Decoding 120 full-size JPEGs takes ~2.4 s; doing it inline froze the whole
    window while a dataset opened.  The strip now shows empty placeholders at
    once and fills them as the worker reports each picture.
    """

    ready = Signal(int, QImage)
    finished_all = Signal()

    def __init__(self, paths: list[Path], width: int, height: int, parent=None):
        super().__init__(parent)
        self._paths = paths
        self._width = width
        self._height = height
        self._stop = False

    def request_stop(self):
        self._stop = True

    def run(self):
        for index, path in enumerate(self._paths):
            if self._stop:
                return
            image = imaging.thumb_image(path, self._width, self._height)
            if image is not None:
                self.ready.emit(index, image)
        self.finished_all.emit()


class ExportWorker(QThread):
    """Writes the per-split COCO files off the UI thread.

    The old export walked the dataset inline: a header read per image plus one
    JSON dump per split, ~2 s of frozen window on 120 images with no feedback at
    all.  It now gets a plain-data snapshot (paths + ``(cls, bbox)`` pairs) and
    reports per-image progress, so nothing on the worker touches the Project.
    """

    progress = Signal(int, int, str)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, jobs: dict, categories: list[dict], target):
        super().__init__()
        self.jobs = jobs
        self.categories = categories
        self.target = target

    def run(self):
        try:
            from pathlib import Path
            import imaging
            target = Path(self.target)
            target.mkdir(parents=True, exist_ok=True)
            total = sum(len(items) for items in self.jobs.values())
            done = 0
            result = {}
            for split, items in self.jobs.items():
                images = [Path(path).name for path, _boxes in items]
                sizes = [imaging.image_size(path) for path, _boxes in items]
                boxes = [boxes for _path, boxes in items]
                done += len(items)
                self.progress.emit(done, total, f"{split}")
                payload = store.coco_payload(images, sizes, boxes, self.categories)
                file = target / f"annotations_{split}.json"
                store.write_coco(payload, file)
                result[split] = (file, len(payload["annotations"]), len(images))
        except Exception as exc:  # noqa: BLE001 - disk errors are user facing
            self.failed.emit(str(exc))
            return
        self.done.emit(result)


class SamWorker(QThread):
    """Runs SAM 3 point-prompt segmentation off the UI thread."""

    ok = Signal(list)
    failed = Signal(str)

    def __init__(self, weights: str, image: str, point: tuple, device: str):
        super().__init__()
        self.weights = weights
        self.image = image
        self.point = point
        self.device = device

    def run(self):
        try:
            self.ok.emit(inference.segment_at_point(
                self.weights, self.image, self.point, self.device))
        except Exception as exc:  # pragma: no cover - user weights / drivers
            self.failed.emit(str(exc))
