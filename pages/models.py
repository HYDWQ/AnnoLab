"""Models & inference page."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QMessageBox, QPushButton,
                               QSizePolicy, QSlider, QVBoxLayout, QWidget)

from store import iou

import icons
import inference
import metrics
import store
import theme
import widgets
from store import Annotation, Project


def preview_pixmap(path: Path, anns, names, colors, size=(196, 132)) -> QPixmap:
    import imaging
    pix = imaging.read_pixmap(path)
    if pix.isNull():
        out = QPixmap(*size)
        out.fill(QColor("#E9EDF3"))
        return out
    target = QSize(*size)
    pix = pix.scaled(target, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
    canvas = QPixmap(*size)
    canvas.fill(QColor("#111"))
    p = QPainter(canvas)
    p.drawPixmap(0, 0, pix)
    w, h = size
    for ann in anns:
        color = QColor(colors[ann.cls] if ann.cls < len(colors) else theme.ACCENT)
        p.setPen(QPen(color, 2))
        p.setBrush(Qt.NoBrush)
        if ann.kind == "polygon" and len(ann.pts) >= 3:
            poly = QPolygonF([QPointF(x * w, y * h) for x, y in ann.pts])
            p.drawPolygon(poly)
            anchor = poly[0]
        else:
            (x1, y1), (x2, y2) = ann.pts[0], ann.pts[1]
            p.drawRect(int(x1 * w), int(y1 * h), int((x2 - x1) * w), int((y2 - y1) * h))
            anchor = QPointF(x1 * w, y1 * h)
        name = names[ann.cls] if ann.cls < len(names) else str(ann.cls)
        p.setFont(QFont("Microsoft YaHei UI", 7))
        p.setBrush(color)
        p.fillRect(int(anchor.x()), max(0, int(anchor.y()) - 13), 44, 13, color)
        p.setPen(QColor("white"))
        p.drawText(int(anchor.x()) + 3, max(9, int(anchor.y()) - 3), name)
    p.end()
    return canvas


class ModelsPage(QWidget):
    changed = Signal()

    # weights the page knows how to label / advertise
    CATALOG = {
        "yolov8n.pt": ("YOLOv8n", "目标检测 · COCO 80 类"),
        "yolov8s-seg.pt": ("YOLOv8s-seg", "实例分割 · 11.8 M 参数"),
        "yolov8m-seg.pt": ("YOLOv8m-seg", "实例分割 · 27.2 M 参数"),
        "sam3.pt": ("SAM 3", "提示式分割 · 848 M 参数"),
    }
    # rows shown when the file is not in models/ yet
    DOWNLOADABLE = (
        ("YOLOv8s-seg", "实例分割 · 11.8 M 参数", "yolov8s-seg.pt"),
        ("YOLOv8m-seg", "实例分割 · 27.2 M 参数", "yolov8m-seg.pt"),
        ("SAM 3", "提示式分割 · 848 M 参数", "sam3.pt"),
    )

    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self.project = project
        self.weights = project.settings.get("weights", "")
        self.last_preds: dict = {}
        self._settings_dirty = False
        self._inference_dataset_id = ""
        self._inference_paths: list[str] = []
        self._inference_auto_convert = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        header = widgets.PageHeader("模型与推理",
                                    "选择模型与权重，对数据集批量推理；权重需自行下载")
        self.btn_browse = header.add_button("导入本地权重", "", "folder")
        header.add_button("模型说明", "ghost")
        self.btn_browse.clicked.connect(self.browse_weights)
        root.addWidget(header)

        body = QWidget()
        lay = QHBoxLayout(body)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(14)
        wrap = QVBoxLayout()
        wrap.setSpacing(14)
        top = QHBoxLayout()
        top.setSpacing(14)
        top.addWidget(self._model_list())
        top.addWidget(self._config(), 1)
        top.addWidget(self._run_panel())
        wrap.addLayout(top, 5)
        wrap.addWidget(self._results(), 4)
        lay.addLayout(wrap)
        root.addWidget(body, 1)
        self.refresh()
        # Probing CUDA imports torch (~seconds), so it happens after the window
        # is up instead of blocking the first paint.
        QTimer.singleShot(0, self._detect_device)

    # ------------------------------------------------------------------
    def _model_list(self) -> QWidget:
        card = widgets.Card("模型库", "权重不随程序分发")
        card.setFixedWidth(338)
        self.model_list = QVBoxLayout()
        self.model_list.setSpacing(8)
        card.body_layout.addLayout(self.model_list)
        card.body_layout.addStretch(1)
        note = widgets.label(
            "模型文件由用户自行放入 models/ 目录，或点击右上角导入；"
            "行尾垃圾桶可删除本地权重。", "faint")
        note.setWordWrap(True)
        card.body_layout.addWidget(note)
        return card

    def _config(self) -> QWidget:
        col = QWidget()
        lay = QVBoxLayout(col)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)

        weight = widgets.Card("权重配置")
        self.weight_status = widgets.Pill("未设置", "warn")
        weight.add_header_widget(self.weight_status)
        weight.body_layout.addWidget(widgets.label("权重文件路径", "muted"))
        self.weight_edit = QLabel(self.weights or "尚未选择 .pt / .onnx 文件")
        self.weight_edit.setStyleSheet(
            "border:1px solid #E6EAF0;border-radius:7px;padding:6px 9px;"
            'font-family:Consolas,"Cascadia Mono",monospace;color:#3B4450;')
        self.weight_edit.setTextInteractionFlags(Qt.TextSelectableByMouse)
        weight.body_layout.addWidget(self.weight_edit)
        chips = QHBoxLayout()
        # The chips used to hard-code "实例分割 · COCO 80 类 · 640×640" even for a
        # detection model; they now describe whatever is actually selected.
        self.weight_chips = chips
        self.chip_widgets: list[QWidget] = []
        self._fill_chips()
        chips.addStretch(1)
        weight.body_layout.addLayout(chips)
        lay.addWidget(weight)
        lay.addWidget(self._params_card(), 1)
        return col

    def _params_card(self) -> QWidget:
        params = widgets.Card("推理参数", "批量作用于所选数据集")

    def _fill_chips(self):
        for widget in getattr(self, "chip_widgets", []):
            widget.setParent(None)
            widget.deleteLater()
        self.chip_widgets = []
        if not hasattr(self, "weight_chips"):
            return
        name = Path(self.weights).name.lower() if self.weights else ""
        info = inference.probe_cached() or {}
        texts = []
        if name in self.CATALOG:
            label, desc = self.CATALOG[name]
            texts.append(label)
            texts.append(desc.split(" · ")[-1])
        elif name:
            texts.append(Path(self.weights).stem)
            texts.append(Path(self.weights).suffix.lstrip(".").upper() or "权重")
        else:
            texts = ["未选择权重"]
        if info.get("cuda"):
            texts.append("CUDA 可用")
        for text in texts:
            pill = widgets.Pill(text, "blue" if text in {"YOLOv8n", "YOLOv8s-seg",
                                                        "YOLOv8m-seg", "SAM 3"} else "")
            self.chip_widgets.append(pill)
            self.weight_chips.addWidget(pill)

    def _detect_device(self):
        """Fill the device combo from the real environment, after startup."""
        info = inference.probe()
        if not info.get("cuda") and self.project.settings.get("device") not in ("cpu",):
            self.device.setCurrentText("cpu")
            self.device.setToolTip("未检测到可用的 CUDA，已切换为 CPU")
            self._store_setting("device", "cpu")
        if hasattr(self, "device_label"):
            self.device_label.setText(
                f"计算设备：{'CUDA · ' + info['gpu'] if info['cuda'] else 'CPU（未检测到 CUDA）'}")
        self._fill_chips()

    def _params_card(self) -> QWidget:
        params = widgets.Card("推理参数", "批量作用于所选数据集")
        grid = QGridLayout()
        grid.setHorizontalSpacing(22)
        grid.setVerticalSpacing(12)
        self.conf = self._slider_row(grid, 0, 0, "置信度阈值",
                                     self._setting_float("conf", 0.35))
        self.iou = self._slider_row(grid, 0, 1, "NMS IoU",
                                    self._setting_float("iou", 0.50))

        grid.addWidget(widgets.label("计算设备", "muted"), 2, 0)
        self.device = QComboBox()
        self.device.addItems(["cuda:0", "cpu"])
        # Defaulting to cuda:0 made every CPU-only machine fail on the first run;
        # honour the saved choice and let _detect_device() fix the rest after the
        # window is up (probing imports torch, so it must not run during build).
        saved = self.project.settings.get("device")
        if saved in ("cuda:0", "cpu"):
            self.device.setCurrentText(saved)
        grid.addWidget(self.device, 3, 0)

        grid.addWidget(widgets.label("批大小", "muted"), 2, 1)
        self.batch = QComboBox()
        self.batch.addItems(["1", "4", "8", "16"])
        self.batch.setCurrentText(str(self.project.settings.get("batch", 8)))
        grid.addWidget(self.batch, 3, 1)

        # remember the choices so the next launch starts where this one ended
        self.conf.valueChanged.connect(lambda v: self._store_setting("conf", v / 100))
        self.iou.valueChanged.connect(lambda v: self._store_setting("iou", v / 100))
        self.device.currentTextChanged.connect(
            lambda text: self._store_setting("device", text))
        self.batch.currentTextChanged.connect(
            lambda text: self._store_setting("batch", int(text)))

        grid.addWidget(widgets.label("数据来源", "muted"), 4, 0, 1, 2)
        self.dataset_combo = QComboBox()
        self.dataset_combo.currentIndexChanged.connect(self._on_dataset_changed)
        grid.addWidget(self.dataset_combo, 5, 0, 1, 2)
        params.body_layout.addLayout(grid)
        return params

    def _on_dataset_changed(self, _index: int):
        dataset = self._current_dataset()
        if dataset is not None and hasattr(self, "estimate_label"):
            self.estimate_label.setText(
                f"所选数据集 {dataset.count} 张 · 约 {max(1, round(dataset.count * 0.2))} 秒")
        self._refresh_previews()

    def _current_dataset(self):
        datasets = self.project.datasets
        if not datasets:
            return None
        index = self.dataset_combo.currentIndex()
        index = index if 0 <= index < len(datasets) else 0
        return datasets[index]

    def _fill_dataset_combo(self):
        self.dataset_combo.blockSignals(True)
        current = self.dataset_combo.currentIndex()
        self.dataset_combo.clear()
        for dataset in self.project.datasets:
            self.dataset_combo.addItem(f"{dataset.name}（{dataset.count} 张）")
        if 0 <= current < self.dataset_combo.count():
            self.dataset_combo.setCurrentIndex(current)
        self.dataset_combo.blockSignals(False)

    def _setting_float(self, key: str, default: float) -> float:
        try:
            return float(self.project.settings.get(key, default))
        except (TypeError, ValueError):
            return default

    def _store_setting(self, key: str, value):
        """Persist a control's value without writing project.json on every tick."""
        if self.project.settings.get(key) == value:
            return
        self.project.settings[key] = value
        self._settings_dirty = True
        if not hasattr(self, "_settings_timer"):
            self._settings_timer = QTimer(self)
            self._settings_timer.setSingleShot(True)
            self._settings_timer.setInterval(400)
            self._settings_timer.timeout.connect(self._flush_settings)
        self._settings_timer.start()

    def _flush_settings(self):
        if not self._settings_dirty:
            return
        self._settings_dirty = False
        try:
            self.project.save()
        except OSError as exc:
            # 保存失败不能把整个界面带崩：把改动标记回去，下次设置变更时重试。
            self._settings_dirty = True
            hint = getattr(self, "run_hint", None)
            if hint is not None:
                hint.setText(f"设置暂时保存不了（{exc}），稍后会自动重试")

    def _slider_row(self, grid, row, col, title, value):
        box = QVBoxLayout()
        box.setSpacing(4)
        head = QHBoxLayout()
        head.addWidget(widgets.label(title, bold=True))
        val = widgets.label(f"{value:.2f}", "faint")
        head.addStretch(1)
        head.addWidget(val)
        box.addLayout(head)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(int(value * 100))
        slider.valueChanged.connect(lambda v, lb=val: lb.setText(f"{v / 100:.2f}"))
        box.addWidget(slider)
        grid.addLayout(box, row, col)
        return slider

    def _run_panel(self) -> QWidget:
        card = widgets.Card("运行")
        card.setFixedWidth(296)
        lay = card.body_layout
        for index, (text, color) in enumerate((("预计 0 张", theme.ACCENT),
                                               ("计算设备：检测中…", theme.OK),
                                               ("低置信结果自动标记", theme.WARN))):
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            dot = QLabel()
            dot.setFixedSize(7, 7)
            dot.setStyleSheet(f"background:{color};border-radius:4px;")
            h.addWidget(dot)
            label_widget = widgets.label(text, "muted")
            if index == 0:
                self.estimate_label = label_widget
            elif index == 1:
                self.device_label = label_widget
            h.addWidget(label_widget)
            h.addStretch(1)
            lay.addWidget(row)
        lay.addWidget(widgets.hline())
        self.btn_run = QPushButton("   开始批量推理")
        self.btn_run.setObjectName("primary")
        self.btn_run.setIcon(icons.icon("play", "#FFFFFF", 14))
        self.btn_run.setFixedHeight(36)
        self.btn_run.clicked.connect(self.run_inference)
        lay.addWidget(self.btn_run)
        self.btn_auto = QPushButton("自动标注（推理后直接写标注）")
        self.btn_auto.setFixedHeight(32)
        self.btn_auto.clicked.connect(lambda _=False: self.run_inference(True))
        lay.addWidget(self.btn_auto)
        self.btn_segment = QPushButton("   自动分割（SAM 3 掩码）")
        self.btn_segment.setFixedHeight(32)
        self.btn_segment.setIcon(icons.icon("wand", theme.INK_2, 13))
        self.btn_segment.setIconSize(QSize(13, 13))
        self.btn_segment.setToolTip(
            "用项目类别名作为文本提示，让 SAM 3 逐张生成多边形并写入标注")
        self.btn_segment.clicked.connect(self.run_auto_segment)
        lay.addWidget(self.btn_segment)
        lay.addStretch(1)
        self.run_hint = widgets.label("", "faint")
        self.run_hint.setWordWrap(True)
        lay.addWidget(self.run_hint)
        return card

    def _results(self) -> QWidget:
        card = widgets.Card("结果预览")
        self.results_summary = widgets.Pill("尚无结果", "")
        card.add_header_widget(self.results_summary)
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(12)
        card.body_layout.addWidget(self.grid_host)
        actions = QHBoxLayout()
        self.convert_hint = widgets.label("", "faint")
        actions.addWidget(self.convert_hint)
        actions.addStretch(1)
        self.btn_convert = QPushButton("把预测转为标注")
        self.btn_convert.setIcon(icons.icon("save", theme.INK_2, 13))
        self.btn_convert.clicked.connect(self.convert_predictions)
        actions.addWidget(self.btn_convert)
        self.btn_export_coco = QPushButton("导出 COCO")
        self.btn_export_coco.setIcon(icons.icon("export", theme.INK_2, 13))
        self.btn_export_coco.clicked.connect(self.export_coco)
        actions.addWidget(self.btn_export_coco)
        card.body_layout.addLayout(actions)
        return card

    # ------------------------------------------------------------------
    def refresh(self):
        # model rows: local files first, then the not-yet-downloaded catalogue
        widgets.clear_layout(self.model_list)
        entries = []
        local = inference.list_weights()
        local.sort(key=lambda p: 0 if self.weights and
                   Path(self.weights).resolve() == p.resolve() else 1)
        present = {p.name.lower() for p in local}
        for path in local:
            name, desc = self.CATALOG.get(path.name.lower(), (path.stem, "本地权重"))
            size = path.stat().st_size / 1024 / 1024
            entries.append((name, f"{desc} · {size:.1f} MB", path.name,
                            "已就绪", "ok", str(path)))
        for name, desc, note in self.DOWNLOADABLE:
            if note.lower() not in present:
                entries.append((name, desc, note, "未下载", "", ""))
        if not entries:
            entries.append(("暂无权重", "点击右上角导入", "", "未设置", "warn", ""))
        # only six rows fit the card, so say so instead of hiding the rest
        shown = entries[:6]
        for entry in shown:
            self.model_list.addWidget(self._model_row(*entry))
        hidden = len(entries) - len(shown)
        if hidden > 0:
            more = widgets.label(
                f"另有 {hidden} 个权重未显示（列表最多 6 项）", "faint")
            more.setWordWrap(True)
            self.model_list.addWidget(more)

        if self.weights:
            exists = Path(self.weights).exists()
            self.weight_edit.setText(self.weights)
            self.weight_status.setText("校验通过" if exists else "文件不存在")
            bg, fg = (theme.OK_SOFT, theme.OK) if exists else (theme.WARN_SOFT, theme.WARN)
            self.weight_status.setStyleSheet(
                f"background:{bg};color:{fg};border-radius:9px;"
                "padding:1px 8px;font-size:11px;font-weight:600;")
        else:
            self.weight_edit.setText("尚未选择 .pt / .onnx 文件")
            self.weight_status.setText("未设置")
            self.weight_status.setStyleSheet(
                f"background:{theme.WARN_SOFT};color:{theme.WARN};border-radius:9px;"
                "padding:1px 8px;font-size:11px;font-weight:600;")
        self.project.settings["weights"] = self.weights
        self._fill_dataset_combo()
        dataset = self._current_dataset()
        if dataset is not None and hasattr(self, "estimate_label"):
            self.estimate_label.setText(
                f"所选数据集 {dataset.count} 张 · 约 {max(1, round(dataset.count * 0.2))} 秒")
        if hasattr(self, "device_label"):
            info = inference.probe_cached()      # never imports torch itself
            if info is None:
                self.device_label.setText("计算设备：检测中…")
            else:
                self.device_label.setText(
                    f"计算设备：{'CUDA · ' + info['gpu'] if info['cuda'] else 'CPU（未检测到 CUDA）'}")
        self._fill_chips()
        self._refresh_previews()

    def _model_row(self, name, desc, note, state, kind, path: str = "") -> QWidget:
        row = QFrame()
        row.setFixedHeight(62)
        row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        active = bool(self.weights and path and Path(self.weights) == Path(path))
        style = (f"QFrame{{border:1px solid {theme.ACCENT_LINE};background:{theme.ACCENT_SOFT};"
                 "border-radius:9px;}") if active else \
                (f"QFrame{{border:1px solid {theme.LINE_SOFT};border-radius:9px;}}")
        row.setStyleSheet(style)
        if path:
            row.setCursor(Qt.PointingHandCursor)
            row.mousePressEvent = lambda _e, p=path: self.select_weight(p)
        h = QHBoxLayout(row)
        h.setContentsMargins(10, 8, 10, 8)
        h.setSpacing(10)
        ic = QLabel()
        ic.setPixmap(icons.pixmap("model", theme.MUTED, 16))
        h.addWidget(ic)
        box = QVBoxLayout()
        box.setSpacing(0)
        box.addWidget(widgets.label(name, bold=True))
        box.addWidget(widgets.label(desc, "faint"))
        h.addLayout(box)
        h.addStretch(1)
        if path:
            h.addWidget(self._delete_button(path, name), 0, Qt.AlignTop)
        pill = widgets.Pill(state, kind)
        h.addWidget(pill, 0, Qt.AlignTop)
        return row

    def _delete_button(self, path: str, name: str) -> QPushButton:
        btn = QPushButton()
        btn.setFixedSize(22, 22)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setToolTip(f"删除本地权重 {Path(path).name}")
        btn.setIcon(icons.icon("trash", theme.MUTED, 13))
        btn.setIconSize(QSize(13, 13))
        btn.setStyleSheet(
            "QPushButton{border:none;background:transparent;border-radius:5px;}"
            f"QPushButton:hover{{background:{theme.BAD_SOFT};}}")
        btn.clicked.connect(lambda _=False, p=path, n=name: self.delete_weight(p, n))
        return btn

    @staticmethod
    def _same_file(left, right) -> bool:
        try:
            return Path(left).resolve() == Path(right).resolve()
        except OSError:
            return str(left).lower() == str(right).lower()

    def delete_weight(self, path: str, name: str = ""):
        """Delete one weight file from disk and forget it if it was selected."""
        target = Path(path)
        display = name or target.name
        answer = QMessageBox.question(
            self, "删除模型",
            f"确定要删除「{display}」吗？\n\n{target}\n\n"
            "文件会从磁盘彻底删除，无法撤销。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        try:
            target.unlink()
        except OSError as exc:
            QMessageBox.warning(self, "删除失败", f"无法删除 {target.name}：\n{exc}")
            return
        settings = self.project.settings
        for key in ("weights", "sam_weights"):
            current = settings.get(key) or ""
            if current and self._same_file(current, target):
                settings[key] = ""
                if key == "weights":
                    self.weights = ""
        self.project.save()
        self.refresh()
        self.changed.emit()

    def browse_weights(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择模型权重", str(inference.MODELS_DIR),
            "模型权重 (*.pt *.onnx *.pth);;所有文件 (*.*)")
        if path:
            self.select_weight(path)

    def select_weight(self, path: str):
        self.weights = path
        self.project.settings["weights"] = path
        if inference.is_sam_weight(path):
            self.project.settings["sam_weights"] = path
        self.project.save()
        self.refresh()

    def run_inference(self, auto_convert: bool = False):
        if not self.project.datasets:
            QMessageBox.information(self, "提示", "还没有导入数据集。")
            return
        if not self.weights:
            QMessageBox.information(self, "提示", "请先选择权重文件（.pt / .onnx）。")
            return
        if inference.is_sam_weight(self.weights):
            QMessageBox.information(
                self, "SAM 权重",
                "SAM 3 是提示式分割模型，不支持按框批量推理。\n\n"
                "• 批量：点下方的「自动分割」，按项目类别自动出掩码；\n"
                "• 单张：到「标注」页选 SAM 工具，在目标上点一下即可生成掩码。")
            return
        dataset = self._current_dataset()
        if dataset is None:
            QMessageBox.information(self, "提示", "还没有导入数据集。")
            return
        if not dataset.images:
            QMessageBox.information(self, "提示", "所选数据集没有图像。")
            return
        if getattr(self, "_run_worker", None) and self._run_worker.isRunning():
            return
        self._inference_dataset_id = dataset.id
        self._inference_paths = [
            str(self.project.image_path(dataset.id, img)) for img in dataset.images]
        # Batch inference over a whole dataset takes minutes, so it must not run
        # on the UI thread — the window would be frozen (and Windows would draw
        # it white) for the entire run.
        self._set_inference_busy(True)
        self.run_hint.setText(f"正在推理 {len(self._inference_paths)} 张…")
        self._inference_auto_convert = auto_convert
        self._run_worker = RunWorker(
            self.weights, self._inference_paths, self.conf.value() / 100,
            self.iou.value() / 100, self.device.currentText(),
            int(self.batch.currentText() or 8))
        # Bound methods (owned by this QWidget) queue the signal onto the UI
        # thread; a bare lambda would run the slot inside the worker thread and
        # touch widgets / dialogs from there.
        self._run_worker.done.connect(self._on_run_done)
        self._run_worker.failed.connect(self._on_run_failed)
        self._run_worker.finished.connect(self._run_worker.deleteLater)
        self._run_worker.start()

    def _on_run_done(self, preds: dict):
        self._finish_inference(preds, getattr(self, "_inference_auto_convert", False))

    def _on_run_failed(self, message: str):
        self._set_inference_busy(False)
        self.run_hint.setText(f"推理失败：{message}")
        QMessageBox.information(self, "无法推理", message)

    def _finish_inference(self, preds: dict, auto_convert: bool):
        """Collect a background run: write predictions, metrics, history."""
        self._set_inference_busy(False)
        weights, paths = self.weights, self._inference_paths
        dataset_id = self._inference_dataset_id
        dataset = next((d for d in self.project.datasets if d.id == dataset_id), None)
        if dataset is None:                    # deleted while the run was going
            self.run_hint.setText("推理完成，但数据集已被删除，结果未写入")
            return
        if not preds:
            self.run_hint.setText("推理完成，但没有得到任何检测框")
            return

        name_to_idx = {c["name"]: i for i, c in enumerate(self.project.classes)}
        detected = sorted({det["name"] for dets in preds.values() for det in dets})
        unknown = [name for name in detected if name not in name_to_idx]
        if unknown:
            answer = QMessageBox.question(
                self, "发现新类别",
                "模型识别到项目里还没有的类别：\n\n    " + "、".join(unknown) +
                "\n\n要加入项目类别吗？加入后这些框才会保存。",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if answer == QMessageBox.Yes:
                for name in unknown:
                    color = theme.CLASS_COLORS[len(self.project.classes) % 8]
                    self.project.classes.append({"name": name, "color": color})
                    name_to_idx[name] = len(self.project.classes) - 1
                self.project.save()
        total = 0
        skipped: dict[str, int] = {}
        for img, path in zip(dataset.images, paths):
            anns = []
            for det in preds.get(path, []):
                idx = name_to_idx.get(det["name"])
                if idx is None:
                    skipped[det["name"]] = skipped.get(det["name"], 0) + 1
                    continue
                anns.append(Annotation("rect", idx, det["box"], det["score"]))
            self.project.predictions[self.project.key_for(dataset.id, img)] = anns
            total += len(anns)

        self.project.predictions_demo = False
        has_gt = any(self.project.annotations.get(
            self.project.key_for(dataset.id, img)) for img in dataset.images)
        # Metrics are a courtesy here: if evaluation blows up we still want the
        # predictions above to reach project.json instead of being thrown away
        # with the exception.
        result = None
        if has_gt and not auto_convert:
            try:
                result = metrics.evaluate(self.project, dataset.id)
            except Exception as exc:  # noqa: BLE001
                self.run_hint.setText(f"推理完成，但指标计算失败：{exc}")
        self.project.runs.insert(0, {
            "name": f"run-{len(self.project.runs) + 1024}",
            "model": Path(weights).stem if weights else "—",
            "mAP50": result["mAP50"] if result else None,
            "P": result["precision"] if result else None,
            "R": result["recall"] if result else None,
            "time": "刚刚", "demo": False,
        })
        self.project.save()
        if auto_convert:
            msg = f"自动标注完成：写入 {total} 个实例"
        else:
            msg = f"推理完成：写入 {total} 个实例"
            if result:
                msg += f"，mAP@50 {result['mAP50']:.3f}"
            else:
                msg += "；该数据集还没有人工标注，暂不计算指标"
        if skipped:
            detail = "、".join(f"{k}×{v}" for k, v in
                               sorted(skipped.items(), key=lambda item: -item[1])[:3])
            msg += f"；跳过 {sum(skipped.values())} 个（{detail} 不在项目类别中）"
        if auto_convert:
            added = self._convert_current()
            self.project.save()
            if added:
                msg += f"；已自动写入标注 {added} 个框，可到「标注」页微调"
            else:
                msg += "；这些框已经在标注里了，没有重复写入"
        self.run_hint.setText(msg)
        self.changed.emit()
        self._refresh_previews()

    # -- SAM 3 auto segmentation -------------------------------------------
    def _set_inference_busy(self, busy: bool):
        for button in (self.btn_run, self.btn_auto, self.btn_segment):
            button.setEnabled(not busy)

    def _find_sam_weight(self) -> str:
        if self.weights and inference.is_sam_weight(self.weights) \
                and Path(self.weights).exists():
            return self.weights
        for path in inference.list_weights():
            if inference.is_sam_weight(path):
                return str(path)
        return ""

    def run_auto_segment(self):
        dataset = self._current_dataset()
        if dataset is None or not dataset.images:
            QMessageBox.information(self, "自动分割", "还没有可用的数据集。")
            return
        if getattr(self, "_segment_worker", None) and self._segment_worker.isRunning():
            return
        weights = self._find_sam_weight()
        if not weights:
            QMessageBox.information(
                self, "自动分割",
                "需要 SAM 3 权重：请先在左侧模型库选中 SAM 3（models/sam3.pt）。")
            return
        prompts = [c["name"] for c in self.project.classes if c.get("name")]
        if not prompts:
            QMessageBox.information(self, "自动分割", "项目还没有类别，无法生成文本提示。")
            return
        answer = QMessageBox.question(
            self, "自动分割",
            f"用 SAM 3 对「{dataset.name}」的 {dataset.count} 张图自动分割？\n\n"
            f"文本提示（项目类别）：{'、'.join(prompts)}\n"
            f"设备 {self.device.currentText()} · 置信度 {self.conf.value() / 100:.2f} · "
            "预计每张 5–10 秒\n\n"
            "分割结果会直接写入标注，可到「标注」页微调。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if answer != QMessageBox.Yes:
            return
        self._segment_dataset_id = dataset.id
        self._set_inference_busy(True)
        self.run_hint.setText("正在准备 SAM 3（首次加载约 20–30 秒）…")
        paths = [(img, str(self.project.image_path(dataset.id, img)))
                 for img in dataset.images]
        self._segment_worker = SegmentWorker(
            weights, paths, prompts, self.device.currentText(), self.conf.value() / 100)
        self._segment_worker.progress.connect(self._on_segment_progress)
        self._segment_worker.done.connect(self._on_segment_done)
        self._segment_worker.failed.connect(self._on_segment_failed)
        self._segment_worker.finished.connect(self._segment_worker.deleteLater)
        self._segment_worker.start()

    def shutdown(self, msec: int = 3000):
        """Stop background workers before the window goes away.

        Without this a QThread outlives its page, and Qt tears the widgets down
        under a running thread — the classic "Internal C++ object already
        deleted" crash on exit.
        """
        worker = getattr(self, "_segment_worker", None)
        if worker is not None and worker.isRunning():
            worker.request_stop()
            worker.wait(msec)
        worker = getattr(self, "_run_worker", None)
        if worker is not None and worker.isRunning():
            worker.wait(msec)
        self._flush_settings()

    def _on_segment_progress(self, index: int, total: int, name: str):
        self.run_hint.setText(f"自动分割 {index}/{total}：{name}")

    def _on_segment_done(self, result: dict):
        self._set_inference_busy(False)
        dataset_id = getattr(self, "_segment_dataset_id", "")
        name_to_idx = {c["name"]: i for i, c in enumerate(self.project.classes)}
        added = skipped = 0
        for image, items in result.items():
            key = self.project.key_for(dataset_id, image)
            bucket = self.project.annotations.setdefault(key, [])
            for item in items:
                index = name_to_idx.get(item["name"])
                if index is None:
                    continue
                pts = item["points"]
                box = [min(p[0] for p in pts), min(p[1] for p in pts),
                       max(p[0] for p in pts), max(p[1] for p in pts)]
                if any(old.cls == index and iou(old.bbox(), box) > 0.75 for old in bucket):
                    skipped += 1
                    continue
                bucket.append(Annotation("polygon", index, pts, item["score"]))
                added += 1
        self.project.save()
        msg = f"自动分割完成：新增 {added} 个掩码"
        if skipped:
            msg += f"，跳过 {skipped} 个与已有标注重叠的"
        self.run_hint.setText(msg)
        self.refresh()
        self.changed.emit()

    def _on_segment_failed(self, message: str):
        self._set_inference_busy(False)
        self.run_hint.setText(f"自动分割失败：{message}")
        QMessageBox.information(self, "自动分割失败", message)

    def _refresh_previews(self):
        widgets.clear_layout(self.grid)
        if not self.project.datasets:
            self.results_summary.setText("尚无结果")
            return
        dataset = self._current_dataset()
        if dataset is None:
            self.results_summary.setText("尚无结果")
            return
        names = [c["name"] for c in self.project.classes]
        colors = [c.get("color", "#94A3B8") for c in self.project.classes]
        preds_total = sum(len(self.project.predictions.get(
            self.project.key_for(dataset.id, img), [])) for img in dataset.images)
        # after 自动分割 there are no predictions, so fall back to the polygons
        # that SAM 3 wrote straight into the annotations
        buckets = self.project.predictions if preds_total else self.project.annotations
        total = sum(len(buckets.get(self.project.key_for(dataset.id, img), []))
                    for img in dataset.images)
        for i, img in enumerate(dataset.images[:4]):
            key = self.project.key_for(dataset.id, img)
            anns = buckets.get(key, [])
            pix = preview_pixmap(self.project.image_path(dataset.id, img),
                                 anns, names, colors)
            lb = QLabel()
            lb.setPixmap(pix)
            lb.setFixedSize(pix.size())
            lb.setStyleSheet("border-radius:8px;")
            box = QVBoxLayout()
            box.addWidget(lb)
            box.addWidget(widgets.label(f"{img} · {len(anns)} 个实例", "faint"))
            self.grid.addWidget(self._wrap(box), 0, i)
        suffix = "" if preds_total else "（标注）"
        self.results_summary.setText(f"共 {total} 个实例{suffix}")

    def _convert_current(self) -> int:
        dataset = self._current_dataset()
        if dataset is None:
            return 0
        added = 0
        for image in dataset.images:
            key = self.project.key_for(dataset.id, image)
            existing = self.project.annotations.setdefault(key, [])
            for pred in self.project.predictions.get(key, []):
                overlap = any(old.cls == pred.cls and iou(old.bbox(), pred.bbox()) > 0.5
                              for old in existing)
                if overlap:
                    continue
                existing.append(Annotation("rect", pred.cls, [list(p) for p in pred.pts],
                                           pred.score))
                added += 1
        return added

    def convert_predictions(self):
        added = self._convert_current()
        self.project.save()
        self.convert_hint.setText(f"已转为标注：新增 {added} 个框，可到「标注」页微调")
        self._refresh_previews()
        self.changed.emit()

    def export_coco(self):
        dataset = self._current_dataset()
        if dataset is None:
            return
        export_dir = self.project.root / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        target = export_dir / f"{dataset.name}_predictions.json"
        images, annotations = [], []
        ann_id = 1
        for image_id, image in enumerate(dataset.images, start=1):
            path = self.project.image_path(dataset.id, image)
            try:
                import imaging
                width, height = imaging.image_size(path)
            except Exception:
                width, height = 0, 0
            images.append({"id": image_id, "file_name": image,
                           "width": width, "height": height})
            key = self.project.key_for(dataset.id, image)
            for pred in self.project.predictions.get(key, []):
                (x1, y1), (x2, y2) = pred.pts[0], pred.pts[1]
                annotations.append({
                    "id": ann_id, "image_id": image_id, "category_id": pred.cls + 1,
                    "bbox": [round(x1 * width, 1), round(y1 * height, 1),
                             round((x2 - x1) * width, 1), round((y2 - y1) * height, 1)],
                    "area": round((x2 - x1) * (y2 - y1) * width * height, 1),
                    "iscrowd": 0, "score": round(pred.score, 4),
                })
                ann_id += 1
        payload = {
            "info": {"description": f"AnnoLab export · {dataset.name}"},
            "images": images,
            "annotations": annotations,
            "categories": [{"id": i + 1, "name": c["name"]}
                           for i, c in enumerate(self.project.classes)],
        }
        import json
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        self.convert_hint.setText(f"已导出：{target}")

    def _wrap(self, layout) -> QWidget:
        w = QWidget()
        w.setLayout(layout)
        return w


class RunWorker(QThread):
    """Runs YOLO batch inference over a dataset off the UI thread."""

    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, weights: str, paths: list[str], conf: float, iou: float,
                 device: str, batch: int):
        super().__init__()
        self.weights = weights
        self.paths = paths
        self.conf = conf
        self.iou = iou
        self.device = device
        self.batch = batch

    def run(self):
        try:
            preds = inference.run_yolo(self.weights, self.paths, conf=self.conf,
                                       iou=self.iou, device=self.device,
                                       batch=self.batch)
        except inference.BackendUnavailable as exc:
            self.failed.emit(str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - depends on user weights
            self.failed.emit(f"推理失败：{exc}")
            return
        self.done.emit(preds)


class SegmentWorker(QThread):
    """Runs SAM 3 text-prompt segmentation over a dataset off the UI thread."""

    progress = Signal(int, int, str)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, weights: str, images: list[tuple[str, str]],
                 prompts: list[str], device: str, conf: float):
        super().__init__()
        self.weights = weights
        self.images = images
        self.prompts = prompts
        self.device = device
        self.conf = conf
        self._stop = False

    def request_stop(self):
        """Ask the loop to bail out after the current image."""
        self._stop = True

    def run(self):
        result: dict[str, list[dict]] = {}
        try:
            for index, (name, path) in enumerate(self.images, start=1):
                if self._stop:
                    return
                self.progress.emit(index, len(self.images), name)
                result[name] = inference.segment_by_text(
                    self.weights, path, self.prompts, self.device, self.conf)
        except Exception as exc:  # noqa: BLE001 - weights / drivers vary
            self.failed.emit(str(exc))
            return
        self.done.emit(result)
