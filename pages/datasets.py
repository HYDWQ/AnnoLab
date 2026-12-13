"""Dataset import page."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QSlider, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

import store
import theme
import widgets
from store import Project


class DropZone(QFrame):
    dropped = Signal(str)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setFixedHeight(96)
        self.setStyleSheet(
            f"border:1.5px dashed #CBD5E1; border-radius:10px; background:#FBFCFE;")
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)
        lay.setSpacing(3)
        title = widgets.label("拖拽文件夹或 .zip 到这里", bold=True)
        sub = widgets.label("或点击右上角选择目录 · 支持 jpg / png / bmp / tif", "faint")
        lay.addWidget(title, 0, Qt.AlignHCenter)
        lay.addWidget(sub, 0, Qt.AlignHCenter)

    def dragEnterEvent(self, event):  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):  # noqa: N802
        urls = event.mimeData().urls()
        if urls:
            self.dropped.emit(urls[0].toLocalFile())


class DatasetsPage(QWidget):
    imported = Signal(str)

    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self.project = project
        self._scan = None
        self._folder = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        header = widgets.PageHeader("导入训练集",
                                    "支持图片文件夹与现有标注；导入后可继续标注或直接推理")
        self.btn_pick = header.add_button("选择文件夹", "", "folder")
        self.btn_import = header.add_button("开始导入", "primary", "upload")
        self.btn_pick.clicked.connect(self.pick_folder)
        self.btn_import.clicked.connect(self.do_import)
        self.btn_import.setEnabled(False)
        root.addWidget(header)

        body = QWidget()
        lay = QHBoxLayout(body)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(22)
        lay.addWidget(self._steps())
        lay.addWidget(self._form(), 1)
        lay.addWidget(self._summary())
        root.addWidget(body, 1)

    # ------------------------------------------------------------------
    def _steps(self) -> QWidget:
        box = QWidget()
        box.setFixedWidth(212)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(2)
        steps = [("选择来源", "文件夹或压缩包", True, False),
                 ("划分与格式", "训练 / 验证 / 测试", False, True),
                 ("类别映射", "从标注中读取", False, False),
                 ("确认并导入", "写入项目目录", False, False)]
        for index, (title, desc, done, current) in enumerate(steps, start=1):
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(6, 7, 6, 7)
            h.setSpacing(11)
            badge = QLabel("✓" if done else str(index))
            badge.setFixedSize(24, 24)
            badge.setAlignment(Qt.AlignCenter)
            if done:
                style = f"background:{theme.OK_SOFT}; color:{theme.OK}; border:1.5px solid #BEE4CE;"
            elif current:
                style = f"background:{theme.ACCENT}; color:white; border:1.5px solid {theme.ACCENT};"
            else:
                style = f"background:white; color:{theme.FAINT}; border:1.5px solid {theme.LINE};"
            badge.setStyleSheet(style + "border-radius:12px; font-size:11px; font-weight:700;")
            h.addWidget(badge)
            texts = QVBoxLayout()
            texts.setSpacing(0)
            texts.addWidget(widgets.label(title, bold=current))
            texts.addWidget(widgets.label(desc, "faint"))
            h.addLayout(texts)
            h.addStretch(1)
            lay.addWidget(row)
        lay.addStretch(1)
        return box

    def _form(self) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)

        source = widgets.Card("数据来源")
        self.source_pill = widgets.Pill("等待选择", "")
        source.add_header_widget(self.source_pill)
        source.body_layout.addWidget(widgets.label("源目录", "muted"))
        self.path_edit = QLineEdit("")
        self.path_edit.setPlaceholderText("尚未选择目录")
        self.path_edit.setReadOnly(True)
        source.body_layout.addWidget(self.path_edit)

        drop = DropZone()
        drop.dropped.connect(self.scan)
        source.body_layout.addWidget(drop)

        self.file_table = QTableWidget(0, 3)
        self.file_table.setShowGrid(False)
        self.file_table.verticalHeader().setVisible(False)
        self.file_table.setSelectionMode(QTableWidget.NoSelection)
        self.file_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.file_table.setHorizontalHeaderLabels(["已识别内容", "数量", "说明"])
        self.file_table.horizontalHeader().setStretchLastSection(True)
        self.file_table.setColumnWidth(0, 260)
        self.file_table.setColumnWidth(1, 90)
        self.file_table.setFixedHeight(150)
        source.body_layout.addWidget(self.file_table)
        lay.addWidget(source)

        split = widgets.Card("划分与格式", "按比例随机划分，可在项目内调整")
        grid = QHBoxLayout()
        grid.setSpacing(26)
        self.sliders = {}
        for key, title in (("train", "训练集"), ("val", "验证集"), ("test", "测试集")):
            col = QVBoxLayout()
            col.setSpacing(4)
            head = QHBoxLayout()
            head.addWidget(widgets.label(title, bold=True))
            val = widgets.label("", "faint")
            head.addStretch(1)
            head.addWidget(val)
            col.addLayout(head)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 100)
            slider.setValue({"train": 80, "val": 15, "test": 5}[key])
            slider.valueChanged.connect(self._on_split)
            col.addWidget(slider)
            self.sliders[key] = (slider, val)
            grid.addLayout(col)
        split.body_layout.addLayout(grid)

        row = QHBoxLayout()
        row.addWidget(widgets.label("标注格式", "muted"))
        self.format_combo = QComboBox()
        self.format_combo.addItems(["自动识别", "COCO", "YOLO", "VOC", "掩码 PNG"])
        self.format_combo.setFixedWidth(150)
        row.addWidget(self.format_combo)
        row.addStretch(1)
        split.body_layout.addLayout(row)
        lay.addWidget(split)
        lay.addStretch(1)
        self._on_split()
        return box

    def _summary(self) -> QWidget:
        box = QWidget()
        box.setFixedWidth(296)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)

        card = widgets.Card("导入摘要")
        card.body_layout.addWidget(widgets.label("0 张图像"))
        self.sum_total = card.body_layout.itemAt(0).widget()
        self.sum_total.setObjectName("hero")
        self.sum_sub = widgets.label("选择目录后显示统计", "faint")
        card.body_layout.addWidget(self.sum_sub)
        card.body_layout.addWidget(widgets.hline())
        self.sum_train = widgets.KVRow("训练集", "0")
        self.sum_val = widgets.KVRow("验证集", "0")
        self.sum_test = widgets.KVRow("测试集", "0")
        for w in (self.sum_train, self.sum_val, self.sum_test):
            card.body_layout.addWidget(w)
        card.body_layout.addWidget(widgets.hline())
        card.body_layout.addWidget(widgets.label("类别", "sectionTitle"))
        self.class_chips = QWidget()
        self.chip_layout = QHBoxLayout(self.class_chips)
        self.chip_layout.setContentsMargins(0, 0, 0, 0)
        self.chip_layout.setSpacing(6)
        card.body_layout.addWidget(self.class_chips)
        card.body_layout.addStretch(1)
        lay.addWidget(card, 1)

        check = widgets.Card("校验结果")
        self.check_host = QVBoxLayout()
        self.check_host.setSpacing(8)
        check.body_layout.addLayout(self.check_host)
        check.body_layout.addStretch(1)
        lay.addWidget(check)
        self._set_checks([])
        return box

    # ------------------------------------------------------------------
    def _set_checks(self, messages: list[tuple[str, str]]):
        widgets.clear_layout(self.check_host)
        if not messages:
            messages = [("", "尚未选择数据")]
        for kind, text in messages:
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(8)
            pill = widgets.Pill({"ok": "通过", "warn": "提示"}.get(kind, "—"), kind)
            h.addWidget(pill, 0, Qt.AlignTop)
            h.addWidget(widgets.label(text, "muted"), 1)
            self.check_host.addWidget(row)

    def _on_split(self):
        total = sum(s.value() for s, _v in self.sliders.values())
        for key, (slider, value_label) in self.sliders.items():
            value_label.setText(f"{slider.value()}%")
        if total != 100:
            for key, (slider, value_label) in self.sliders.items():
                value_label.setStyleSheet(f"color:{theme.WARN};")
        else:
            for key, (slider, value_label) in self.sliders.items():
                value_label.setStyleSheet("")
        if self._scan:
            images = len(self._scan["images"])
            # 与导入时的划分保持一致：复用 store.compute_parts，避免预览丢余数
            split = {k: s.value() for k, (s, _v) in self.sliders.items()}
            parts = store.compute_parts([str(i) for i in range(images)], split)
            self._set_kv(self.sum_train, len(parts.get("train", [])))
            self._set_kv(self.sum_val, len(parts.get("val", [])))
            self._set_kv(self.sum_test, len(parts.get("test", [])))

    def _set_kv(self, row_widget, value: int):
        layout = row_widget.layout()
        layout.itemAt(2).widget().setText(f"{value:,}")

    def pick_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择数据集目录")
        if folder:
            self.scan(folder)

    def scan(self, folder: str):
        self._folder = folder
        self.path_edit.setText(folder)
        scan = store.scan_folder(folder)
        self._scan = scan
        self.file_table.setRowCount(0)
        entries = [
            (f"图像文件（{len(scan['images'])} 张）", len(scan["images"]), "可识别"),
            ("标注 / 类别文件", len(scan["label_files"]), scan["format"]),
            ("推测类别数", len(scan["classes"]), "、".join(scan["classes"][:4]) or "未识别"),
        ]
        for name, count, note in entries:
            r = self.file_table.rowCount()
            self.file_table.insertRow(r)
            self.file_table.setItem(r, 0, QTableWidgetItem(name))
            self.file_table.setItem(r, 1, QTableWidgetItem(str(count)))
            self.file_table.setItem(r, 2, QTableWidgetItem(note))

        total = len(scan["images"])
        self.sum_total.setText(f"{total:,} 张")
        self.sum_sub.setText(f"来源：{Path(folder).name}")
        self._on_split()
        widgets.clear_layout(self.chip_layout)
        names = scan["classes"][:4] or ["未识别类别"]
        for i, name in enumerate(names):
            chip = widgets.Pill(name, "")
            chip.setStyleSheet(
                chip.styleSheet() + f"background:#F2F4F8; color:{theme.MUTED};")
            self.chip_layout.addWidget(chip)
        self.chip_layout.addStretch(1)

        self.btn_import.setEnabled(total > 0)
        if total:
            self.source_pill.setText("已识别")
            self.source_pill.setStyleSheet(
                f"background:{theme.OK_SOFT}; color:{theme.OK}; border-radius:9px;"
                "padding:1px 8px; font-size:11px; font-weight:600;")
            self._set_checks([
                ("ok", f"识别到 {total:,} 张图像"),
                ("ok", f"格式：{scan['format']}，类别 {len(scan['classes'])} 个"),
                ("warn", "如无标注文件，导入后可手动标注"),
            ])
        else:
            self._set_checks([("warn", "目录中没有找到可识别的图像")])

    def refresh(self):
        if not self._scan and self.project.datasets:
            first = self.project.datasets[0]
            if Path(first.path).is_dir():
                self.scan(first.path)

    def _find_pill(self):
        for child in self.findChildren(widgets.Pill):
            if child.parent() is not None:
                return child
        return None

    def do_import(self):
        if not self._scan or not self._scan["images"]:
            return
        folder = Path(self._folder)
        base = folder.name or "dataset"
        generic = {"input", "images", "imgs", "image", "data", "dataset",
                   "train", "val", "test", "src", "raw"}
        name = base if base.lower() not in generic else (folder.parent.name or base)
        dataset = self.project.add_dataset(
            name, self._folder, self._scan["images"])
        dataset.split = {k: s.value() for k, (s, _v) in self.sliders.items()}
        dataset.parts = store.compute_parts(dataset.images, dataset.split, dataset.id)
        if self._scan["classes"]:
            existing = {c["name"] for c in self.project.classes}
            for name in self._scan["classes"]:
                if name in existing:
                    continue
                color = theme.CLASS_COLORS[len(self.project.classes) % 8]
                self.project.classes.append({"name": name, "color": color})
                existing.add(name)
        imported = store.import_annotations(self.project, dataset, self._scan)
        self.project.save()
        self.imported.emit(dataset.id)
        self.btn_import.setEnabled(False)
        detail = f"已导入数据集「{name}」，共 {len(self._scan['images']):,} 张"
        if dataset.parts:
            detail += ("（训练 %d / 验证 %d / 测试 %d）" %
                       (len(dataset.parts.get("train", [])),
                        len(dataset.parts.get("val", [])),
                        len(dataset.parts.get("test", []))))
        if imported:
            detail += f"，同时导入 {imported:,} 个标注"
        self._set_checks([("ok", detail)])
