"""Dashboard page: project at a glance."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import (QGridLayout, QHBoxLayout, QLabel, QProgressBar,
                               QPushButton, QVBoxLayout, QWidget)

import inference
import metrics
import store
import theme
import widgets
from store import Project


class DashboardPage(QWidget):
    def __init__(self, project: Project, navigate=None, parent=None):
        super().__init__(parent)
        self.project = project
        self.navigate = navigate or (lambda index: None)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(widgets.PageHeader(
            "工作台", f"项目：{project.name}"))
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(16)
        lay.addWidget(self._stats())
        lay.addWidget(self._middle(), 3)
        lay.addWidget(self._bottom(), 4)
        root.addWidget(body, 1)
        self.refresh()

    # ------------------------------------------------------------------
    def _stats(self) -> QWidget:
        wrap = QWidget()
        grid = QGridLayout(wrap)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(14)
        self.card_images = widgets.StatCard("dataset", "数据集", "0 张", "")
        self.card_progress = widgets.StatCard("chart", "标注进度", "0%", "")
        self.card_models = widgets.StatCard("model", "模型", "0 个", "")
        self.card_map = widgets.StatCard("inference", "平均 mAP@50", "—", "")
        for i, card in enumerate([self.card_images, self.card_progress,
                                  self.card_models, self.card_map]):
            grid.addWidget(card, 0, i)
            grid.setColumnStretch(i, 1)
        return wrap

    def _middle(self) -> QWidget:
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(16)

        quick = widgets.Card("快速开始")
        quick.setFixedWidth(318)
        ql = quick.body_layout
        for text, icon, target in (("批量导入训练集", "plus", 1),
                                   ("继续上次标注", "save", 2),
                                   ("运行模型推理", "inference", 3)):
            btn = QPushButton("  " + text)
            btn.setIcon(__import__("icons").icon(icon, theme.INK_2, 15))
            btn.setFixedHeight(38)
            btn.setStyleSheet("text-align:left; padding-left:10px;")
            btn.clicked.connect(lambda _=False, t=target: self.navigate(t))
            ql.addWidget(btn)
        ql.addWidget(widgets.hline())
        self.kv_weight = widgets.KVRow("当前权重", "未设置", mono=True)
        self.kv_train = widgets.KVRow("最近运行", "—")
        self.kv_disk = widgets.KVRow("图像数量", "—")
        for w in (self.kv_weight, self.kv_train, self.kv_disk):
            ql.addWidget(w)
        ql.addStretch(1)
        lay.addWidget(quick)

        tasks = widgets.Card("最近任务", "共 %d 条" % max(1, len(self.project.runs)))
        self.task_table = None
        self.task_host = QWidget()
        self.task_host_layout = QVBoxLayout(self.task_host)
        self.task_host_layout.setContentsMargins(0, 0, 0, 0)
        self.task_host_layout.setAlignment(Qt.AlignTop)
        tasks.body_layout.addWidget(self.task_host)
        lay.addWidget(tasks, 1)
        return row

    def _bottom(self) -> QWidget:
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(16)

        overview = widgets.Card("数据集概览")
        overview.add_header_widget(self._ghost("管理数据集", lambda: self.navigate(1)))
        self.overview_host = QWidget()
        self.overview_layout = QVBoxLayout(self.overview_host)
        self.overview_layout.setContentsMargins(0, 0, 0, 0)
        self.overview_layout.setSpacing(10)
        self.overview_layout.setAlignment(Qt.AlignTop)
        overview.body_layout.addWidget(self.overview_host)
        overview.body_layout.addStretch(1)
        lay.addWidget(overview, 13)

        recent = widgets.Card("最近评估")
        self.recent_pill_host = recent._right
        self.recent_body = QWidget()
        self.recent_layout = QVBoxLayout(self.recent_body)
        self.recent_layout.setContentsMargins(0, 0, 0, 0)
        self.recent_layout.setSpacing(8)
        recent.body_layout.addWidget(self.recent_body)
        recent.body_layout.addStretch(1)
        lay.addWidget(recent, 10)
        return row

    def _ghost(self, text: str, slot) -> QPushButton:
        btn = QPushButton(text)
        btn.setObjectName("ghost")
        btn.clicked.connect(slot)
        return btn

    # ------------------------------------------------------------------
    def refresh(self):
        p = self.project
        images = p.image_count()
        annotated = p.annotated_count()
        percent = int(100 * annotated / images) if images else 0

        self.card_images.body_layout.itemAt(1).widget().setText(f"{images:,} 张")
        self.card_images.foot.setText(
            f"{len(p.datasets)} 个数据集 · 已标注 {annotated:,} 张")
        self.card_progress.body_layout.itemAt(1).widget().setText(f"{percent} %")
        self.card_progress.foot.setText(f"{annotated:,} / {images:,}")

        weights = Path(p.settings.get("weights", ""))
        model_name = weights.name if p.settings.get("weights") else "未设置"
        self.card_models.body_layout.itemAt(1).widget().setText(
            f"{len(inference.list_weights())} 个")
        self.card_models.foot.setText(f"当前权重：{model_name}")

        result = metrics.evaluate(p)
        self.card_map.body_layout.itemAt(1).widget().setText(f"{result['mAP50']:.3f}")
        self.card_map.foot.setText(f"P {result['precision']:.3f} · R {result['recall']:.3f}")

        self._set_kv(self.kv_weight, "当前权重", model_name)
        self._set_kv(self.kv_train, "最近运行",
                     p.runs[0]["name"] if p.runs else "—")
        self._set_kv(self.kv_disk, "图像数量", f"{images:,} 张")

        # task table
        widgets.clear_layout(self.task_host_layout)
        rows = []
        for ds in p.datasets:
            rows.append([ds.name, "目标检测", model_name,
                         ("已完成" if ds.count else "待导入")])
        for run in p.runs[:2]:
            rows.append([f"推理 {run['name']}", "模型推理", run.get("model", "—"),
                         run.get("time", "")])
        table = widgets.make_table(["任务", "类型", "模型", "状态"], rows[:4],
                                   widths=[190, 90, 150, 110], row_height=46)
        self.task_host_layout.addWidget(table)

        # dataset overview
        widgets.clear_layout(self.overview_layout)
        for ds in p.datasets:
            self.overview_layout.addWidget(self._dataset_row(ds))
        if p.classes:
            counts = [sum(1 for anns in p.annotations.values()
                          for a in anns if a.cls == i) for i in range(len(p.classes))]
            biggest = max(counts) if counts else 1
            self.overview_layout.addWidget(widgets.label("类别实例分布", "sectionTitle"))
            for i, cls in enumerate(p.classes[:5]):
                self.overview_layout.addWidget(self._class_row(cls, counts[i], biggest))

        # recent evaluation
        widgets.clear_layout(self.recent_layout)
        head = QHBoxLayout()
        num = QVBoxLayout()
        num.setSpacing(0)
        weight = Path(p.settings.get("weights", "") or "").stem or "未指定模型"
        num.addWidget(widgets.label(f"{weight} · 验证集", "faint"))
        big = widgets.label(f"{result['mAP50']:.3f}")
        big.setObjectName("hero")
        num.addWidget(big)
        num.addWidget(widgets.label("mAP@50", "faint"))
        head.addLayout(num)
        head.addStretch(1)
        head.addWidget(self._spark(result["curve"]))
        self.recent_layout.addLayout(head)
        self.recent_layout.addWidget(widgets.hline())
        for row in p.runs[:3]:
            kv = QHBoxLayout()
            kv.addWidget(widgets.label(row["name"], bold=True, size=10))
            kv.addStretch(1)
            score = row.get("mAP50")
            kv.addWidget(widgets.label(f"{score:.3f}" if score is not None else "—",
                                       bold=True, size=10))
            self.recent_layout.addLayout(kv)

    def _set_kv(self, row_widget, key: str, value: str):
        lay = row_widget.layout()
        lay.itemAt(0).widget().setText(key)
        lay.itemAt(2).widget().setText(value)

    def _dataset_row(self, ds) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(5)
        top = QHBoxLayout()
        top.addWidget(widgets.label(ds.name))
        top.addWidget(widgets.label(f"· {len(self.project.classes)} 类", "faint"))
        top.addStretch(1)
        top.addWidget(widgets.label(f"{ds.count:,} 张", bold=True, size=10))
        lay.addLayout(top)
        bar = QProgressBar()
        bar.setFixedHeight(6)
        bar.setTextVisible(False)
        bar.setMaximum(100)
        bar.setValue(100 if ds.count else 4)
        lay.addWidget(bar)
        return w

    def _class_row(self, cls, count: int, biggest: int) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        name = widgets.label(cls["name"], "muted")
        name.setFixedWidth(90)
        lay.addWidget(name)
        bar = QProgressBar()
        bar.setFixedHeight(6)
        bar.setTextVisible(False)
        bar.setMaximum(100)
        bar.setValue(int(100 * count / max(1, biggest)))
        lay.addWidget(bar, 1)
        value = widgets.label(f"{count:,}", "faint")
        value.setFixedWidth(46)
        value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(value)
        return w

    def _spark(self, curve) -> QLabel:
        from PySide6.QtGui import QPainter, QPixmap, QPen, QColor
        w, h = 150, 78
        pm = QPixmap(w * 2, h * 2)
        pm.setDevicePixelRatio(2)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(theme.LINE), 1))
        for y in (0.25, 0.5, 0.75):
            p.drawLine(0, int(h * y), w, int(h * y))
        if curve:
            pen = QPen(QColor(theme.ACCENT), 2)
            p.setPen(pen)
            pts = [(x * w, (1 - y) * h) for x, y in curve]
            for i in range(1, len(pts)):
                p.drawLine(QPointF(*pts[i - 1]), QPointF(*pts[i]))
        p.end()
        lb = QLabel()
        lb.setPixmap(pm)
        return lb
