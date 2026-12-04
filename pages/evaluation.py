"""Evaluation report: metrics, PR curve, confusion matrix, per-class table."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QComboBox, QFileDialog, QGridLayout, QHBoxLayout,
                               QLabel, QSlider, QVBoxLayout, QWidget)

import metrics
import theme
import widgets
from store import Project


class CurveWidget(QWidget):
    def __init__(self, points: list[tuple[float, float]]):
        super().__init__()
        self.points = points
        self.setMinimumHeight(190)

    def set_points(self, points):
        self.points = points
        self.update()

    def paintEvent(self, event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        left, right, top, bottom = 42, 12, 12, 30
        plot = QRectF(left, top, w - left - right, h - top - bottom)

        p.setPen(QPen(QColor(theme.LINE), 1))
        for i in range(5):
            y = plot.top() + plot.height() * i / 4
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        for i in range(5):
            x = plot.left() + plot.width() * i / 4
            p.setPen(QPen(QColor("#F4F6FA"), 1))
            p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))

        p.setPen(QPen(QColor(theme.FAINT), 1))
        p.drawLine(QPointF(plot.left(), plot.top()), QPointF(plot.left(), plot.bottom()))
        p.drawLine(QPointF(plot.left(), plot.bottom()), QPointF(plot.right(), plot.bottom()))

        f = QFont(self.font())
        f.setPointSizeF(7.5)
        p.setFont(f)
        p.setPen(QColor(theme.FAINT))
        for i in range(5):
            x = plot.left() + plot.width() * i / 4
            p.drawText(QPointF(x - 6, plot.bottom() + 14), f"{i * 0.25:g}")
            y = plot.bottom() - plot.height() * i / 4
            p.drawText(QPointF(8, y + 3), f"{i * 0.25:g}")
        p.drawText(QPointF(plot.center().x() - 16, h - 4), "Recall")

        if self.points:
            pen = QPen(QColor(theme.ACCENT), 2.2)
            p.setPen(pen)
            prev = None
            for r, pr in self.points:
                pt = QPointF(plot.left() + r * plot.width(),
                             plot.bottom() - pr * plot.height())
                if prev:
                    p.drawLine(prev, pt)
                prev = pt
        p.end()


class EvaluationPage(QWidget):
    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self.project = project
        self.threshold = 0.5

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        header = widgets.PageHeader("评估报告", "")
        self.header = header
        self.pred_pill = widgets.Pill("演示预测", "warn")
        header.add_widget(self.pred_pill)
        header.add_widget(widgets.label("评估范围", "faint"))
        self.scope = QComboBox()
        self.scope.setMinimumWidth(180)
        self.scope.currentIndexChanged.connect(lambda _i: self.refresh())
        header.add_widget(self.scope)
        self.split_combo = QComboBox()
        self.split_combo.addItems(["全部图像", "训练集", "验证集", "测试集"])
        self.split_combo.currentIndexChanged.connect(lambda _i: self.refresh())
        header.add_widget(self.split_combo)
        self.btn_pdf = header.add_button("导出 PDF", "ghost")
        self.btn_reeval = header.add_button("重新评估", "primary")
        self.btn_reeval.clicked.connect(self.refresh)
        self.btn_pdf.clicked.connect(self.export_pdf)
        root.addWidget(header)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(14)

        self.metrics_row = QWidget()
        mg = QHBoxLayout(self.metrics_row)
        mg.setContentsMargins(0, 0, 0, 0)
        mg.setSpacing(14)
        self.metric_cards = {}
        for key, title in (("mAP50", "mAP@50"), ("map5095", "mAP@50-95"),
                           ("precision", "Precision"), ("recall", "Recall")):
            card = widgets.Card()
            card.body_layout.setSpacing(2)
            card.body_layout.addWidget(widgets.label(title, "muted"))
            value = widgets.label("—")
            value.setObjectName("statValue")
            card.body_layout.addWidget(value)
            self.metric_cards[key] = value
            mg.addWidget(card)
        lay.addWidget(self.metrics_row)

        row = QWidget()
        rh = QHBoxLayout(row)
        rh.setContentsMargins(0, 0, 0, 0)
        rh.setSpacing(14)
        curve_card = widgets.Card("Precision–Recall 曲线", "IoU = 0.50")
        self.curve = CurveWidget([])
        curve_card.body_layout.addWidget(self.curve)
        rh.addWidget(curve_card, 7)

        cm_card = widgets.Card("混淆矩阵", "按实例数归一化")
        self.cm_host = QWidget()
        self.cm_layout = QGridLayout(self.cm_host)
        self.cm_layout.setContentsMargins(0, 0, 0, 0)
        self.cm_layout.setSpacing(3)
        cm_card.body_layout.addWidget(self.cm_host)
        cm_card.body_layout.addStretch(1)
        rh.addWidget(cm_card, 5)
        lay.addWidget(row, 1)

        table_card = widgets.Card("各类别指标")
        slider_box = QWidget()
        sl = QHBoxLayout(slider_box)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(8)
        sl.addWidget(widgets.label("IoU 阈值", "faint"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setFixedWidth(100)
        self.slider.setRange(30, 90)
        self.slider.setValue(50)
        self.slider.valueChanged.connect(self._on_threshold)
        sl.addWidget(self.slider)
        self.slider_label = widgets.label("0.50", "faint")
        sl.addWidget(self.slider_label)
        table_card.add_header_widget(slider_box)
        self.table_host = QWidget()
        self.table_layout = QVBoxLayout(self.table_host)
        self.table_layout.setContentsMargins(0, 0, 0, 0)
        table_card.body_layout.addWidget(self.table_host)
        table_card.body_layout.addStretch(1)
        lay.addWidget(table_card, 2)
        root.addWidget(body, 1)

        self.refresh()

    def _on_threshold(self, value: int):
        self.threshold = value / 100
        self.slider_label.setText(f"{self.threshold:.2f}")
        self.refresh()

    def _split_value(self):
        return {0: None, 1: "train", 2: "val", 3: "test"}.get(self.split_combo.currentIndex())

    def _scope_id(self):
        index = self.scope.currentIndex()
        if index <= 0 or index - 1 >= len(self.project.datasets):
            return None
        return self.project.datasets[index - 1].id

    def _sync_scope(self):
        self.scope.blockSignals(True)
        current = self.scope.currentIndex()
        self.scope.clear()
        self.scope.addItem("全部数据集")
        for dataset in self.project.datasets:
            self.scope.addItem(f"{dataset.name}（{dataset.count} 张）")
        if 0 <= current < self.scope.count():
            self.scope.setCurrentIndex(current)
        self.scope.blockSignals(False)

    def refresh(self):
        self._sync_scope()
        scope_id = self._scope_id()
        demo = getattr(self.project, "predictions_demo", True)
        self.pred_pill.setText("演示预测" if demo else "真实预测")
        self.pred_pill.setStyleSheet(
            "background:#FDF3E4;color:#C97A12;border-radius:9px;padding:1px 8px;"
            "font-size:11px;font-weight:600;" if demo else
            "background:#E8F6EE;color:#18A058;border-radius:9px;padding:1px 8px;"
            "font-size:11px;font-weight:600;")
        split = self._split_value()
        result = metrics.evaluate(self.project, scope_id, iou_thr=self.threshold, split=split)
        scope_name = (self.project.dataset(scope_id).name
                      if scope_id and self.project.dataset(scope_id) else "全部数据集")
        split_name = {None: "全部图像", "train": "训练集", "val": "验证集",
                      "test": "测试集"}[split]
        self.header.sub.setText(
            f"{scope_name} · {split_name} · {result['images']} 张图像 · "
            f"GT {result['gt_total']} · 预测 {result['pred_total']}")
        self.metric_cards["mAP50"].setText(f"{result['mAP50']:.3f}")
        self.metric_cards["map5095"].setText(
            f"{metrics.ap_range(self.project, scope_id, split):.3f}")
        self.metric_cards["precision"].setText(f"{result['precision']:.3f}")
        self.metric_cards["recall"].setText(f"{result['recall']:.3f}")
        self.curve.set_points(result["curve"])
        self._fill_confusion(scope_id, split)
        self._fill_table(result)

    def _fill_confusion(self, scope_id=None, split=None):
        widgets.clear_layout(self.cm_layout)
        matrix, indices = metrics.confusion(self.project, scope_id,
                                            iou_thr=self.threshold, size=4, split=split)
        names = [self.project.classes[i]["name"] for i in indices]
        for i, name in enumerate(names):
            head = widgets.label(name, "faint")
            head.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.cm_layout.addWidget(head, i + 1, 0)
            top = widgets.label(name, "faint")
            top.setAlignment(Qt.AlignCenter)
            self.cm_layout.addWidget(top, 0, i + 1)
        for r, row in enumerate(matrix):
            for c, value in enumerate(row):
                cell = QLabel(f"{value:.2f}" if value >= 0.005 else "0")
                cell.setAlignment(Qt.AlignCenter)
                cell.setFixedHeight(34)
                alpha = 30 + int(210 * min(1.0, value))
                color = QColor(theme.ACCENT)
                color.setAlpha(alpha)
                fg = "white" if value > 0.55 else theme.INK
                cell.setStyleSheet(
                    f"background:rgba({color.red()},{color.green()},{color.blue()},{alpha / 255:.3f});"
                    f"color:{fg};border-radius:5px;font-size:11px;font-weight:600;")
                self.cm_layout.addWidget(cell, r + 1, c + 1)
        self.cm_layout.setColumnStretch(0, 0)

    def export_pdf(self):
        scope_id = self._scope_id()
        split = self._split_value()
        result = metrics.evaluate(self.project, scope_id, iou_thr=self.threshold, split=split)
        default = str(self.project.root / "exports" / "evaluation_report.pdf")
        path, _ = QFileDialog.getSaveFileName(self, "导出评估报告", default, "PDF (*.pdf)")
        if not path:
            return
        rows = "".join(
            f"<tr><td>{item['name']}</td><td align='right'>{item['gt']}</td>"
            f"<td align='right'>{item['ap50']:.3f}</td>"
            f"<td align='right'>{item['precision']:.3f}</td>"
            f"<td align='right'>{item['recall']:.3f}</td>"
            f"<td align='right'>{item['f1']:.3f}</td></tr>"
            for item in result["per_class"])
        html = f"""
        <html><body style="font-family:'Microsoft YaHei'; font-size:10pt; color:#1F2937">
        <h2>AnnoLab 评估报告</h2>
        <p>项目：{self.project.name}<br/>
        图像：{result['images']} 张 · GT {result['gt_total']} · 预测 {result['pred_total']} ·
        IoU {self.threshold:.2f}</p>
        <table cellspacing="0" cellpadding="6" width="100%">
          <tr><td><b>mAP@50</b></td><td><b>mAP@50-95</b></td>
              <td><b>Precision</b></td><td><b>Recall</b></td></tr>
          <tr><td>{result['mAP50']:.3f}</td>
              <td>{metrics.ap_range(self.project, scope_id, split):.3f}</td>
              <td>{result['precision']:.3f}</td><td>{result['recall']:.3f}</td></tr>
        </table>
        <h3>各类别指标</h3>
        <table cellspacing="0" cellpadding="5" border="1" width="100%">
          <tr bgcolor="#EDF3FE"><th>类别</th><th>实例数</th><th>AP@50</th>
              <th>Precision</th><th>Recall</th><th>F1</th></tr>
          {rows}
        </table>
        <p style="color:#6B7280">由 AnnoLab 导出 · 指标基于当前项目的标注与预测</p>
        </body></html>"""
        from pathlib import Path as _Path
        _Path(path).parent.mkdir(parents=True, exist_ok=True)
        from PySide6.QtGui import QTextDocument
        from PySide6.QtPrintSupport import QPrinter
        document = QTextDocument()
        document.setHtml(html)
        printer = QPrinter(QPrinter.HighResolution)
        printer.setOutputFormat(QPrinter.PdfFormat)
        printer.setOutputFileName(path)
        document.print_(printer)
        self.pred_pill.setText("已导出 PDF")
        self.pred_pill.setStyleSheet(
            "background:#E8F6EE;color:#18A058;border-radius:9px;padding:1px 8px;"
            "font-size:11px;font-weight:600;")

    def _fill_table(self, result):
        widgets.clear_layout(self.table_layout)
        rows = []
        for item in result["per_class"]:
            rows.append([item["name"], f"{item['gt']:,}", f"{item['ap50']:.3f}",
                         f"{item['precision']:.3f}", f"{item['recall']:.3f}",
                         f"{item['f1']:.3f}"])
        rows.append(["全部类别", f"{result['gt_total']:,}", f"{result['mAP50']:.3f}",
                     f"{result['precision']:.3f}", f"{result['recall']:.3f}",
                     f"{result['f1']:.3f}"])
        table = widgets.make_table(
            ["类别", "实例数", "AP@50", "Precision", "Recall", "F1"], rows,
            widths=[170, 90, 90, 100, 90, 80], row_height=34)
        self.table_layout.addWidget(table)
