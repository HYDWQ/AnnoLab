"""Reusable Qt widgets that implement the AnnoLab visual language."""

import os
import sys
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QHeaderView, QLabel,
                               QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

import icons
import theme


def _env_name_version() -> tuple[str, str]:
    """Interpreter identity for the sidebar, taken from the running process.

    Importing torch here would cost seconds, so the CUDA label is filled later by
    :meth:`Sidebar.refresh_env` from the cached probe.
    """
    if getattr(sys, "frozen", False):
        # 打包版跑在 PyInstaller 解包目录里，sys.prefix 叫 "_internal"，
        # 直接显示出来像没做完，换成用户能看懂的说法。
        name = "内置运行时"
    else:
        name = os.environ.get("CONDA_DEFAULT_ENV") or Path(sys.prefix).name or "python"
    return name, f"{sys.version_info.major}.{sys.version_info.minor}"



def label(text: str, kind: str = "", bold: bool = False, size: int | None = None) -> QLabel:
    lb = QLabel(text)
    if kind:
        lb.setObjectName(kind)
    if bold:
        f = lb.font()
        f.setWeight(QFont.DemiBold)
        lb.setFont(f)
    if size:
        f = lb.font()
        f.setPointSize(size)
        lb.setFont(f)
    return lb


def hline() -> QFrame:
    line = QFrame()
    line.setFixedHeight(1)
    line.setStyleSheet(f"background:{theme.LINE_SOFT}; border:none;")
    return line


class Pill(QLabel):
    STYLES = {
        "": (theme.BG, theme.MUTED),
        "ok": (theme.OK_SOFT, theme.OK),
        "warn": (theme.WARN_SOFT, theme.WARN),
        "bad": (theme.BAD_SOFT, theme.BAD),
        "blue": (theme.ACCENT_SOFT, theme.ACCENT),
    }

    def __init__(self, text: str, kind: str = ""):
        super().__init__(text)
        bg, fg = self.STYLES.get(kind, self.STYLES[""])
        self.setStyleSheet(
            f"background:{bg}; color:{fg}; border-radius:9px; padding:1px 8px;"
            f"font-size:11px; font-weight:600;")
        self.setAlignment(Qt.AlignCenter)
        self.setFixedHeight(20)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)


class Card(QFrame):
    def __init__(self, title: str = "", subtitle: str = "", parent=None,
                 padding: int = 14):
        super().__init__(parent)
        self.setObjectName("card")
        self._v = QVBoxLayout(self)
        self._v.setContentsMargins(0, 0, 0, 0)
        self._v.setSpacing(0)
        self._header = None
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(padding, padding, padding, padding)
        self.body_layout.setSpacing(10)
        if title:
            self.set_header(title, subtitle)
        self._v.addWidget(self.body, 1)

    def set_header(self, title: str, subtitle: str = ""):
        bar = QWidget()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 12, 16, 10)
        lay.setSpacing(8)
        lay.addWidget(label(title, "cardTitle"))
        self._subtitle_label = None
        if subtitle:
            self._subtitle_label = label(subtitle, "faint")
            lay.addWidget(self._subtitle_label)
        lay.addStretch(1)
        self._right = lay
        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet(f"background:{theme.LINE_SOFT};")
        self._v.insertWidget(0, bar)
        self._v.insertWidget(1, sep)
        return lay

    def set_subtitle(self, text: str):
        """Update the faint subtitle created by ``set_header`` (no-op if none)."""
        if self._subtitle_label is not None:
            self._subtitle_label.setText(text)

    def add_header_widget(self, widget: QWidget):
        self._right.addWidget(widget)


class StatCard(Card):
    def __init__(self, icon_name: str, caption: str, value: str,
                 foot: str = "", parent=None):
        super().__init__(parent=parent)
        lay = self.body_layout
        lay.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(7)
        ic = QLabel()
        ic.setPixmap(icons.pixmap(icon_name, theme.MUTED, 15))
        top.addWidget(ic)
        top.addWidget(label(caption, "statLabel"))
        top.addStretch(1)
        lay.addLayout(top)
        lay.addWidget(label(value, "statValue"))
        self.foot = label(foot, "faint")
        lay.addWidget(self.foot)
        self.body.layout().setContentsMargins(16, 12, 16, 12)


class PageHeader(QWidget):
    def __init__(self, title: str, subtitle: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("topbar")
        self.setFixedHeight(58)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(22, 8, 22, 8)
        lay.setSpacing(10)
        box = QVBoxLayout()
        box.setSpacing(0)
        self.title = label(title, "pageTitle")
        box.addWidget(self.title)
        self.sub = label(subtitle, "pageSub")
        box.addWidget(self.sub)
        lay.addLayout(box)
        lay.addStretch(1)
        self.actions = lay

    def add_button(self, text: str, kind: str = "", icon_name: str | None = None) -> QPushButton:
        btn = QPushButton(text)
        if kind:
            btn.setObjectName(kind)
        if icon_name:
            btn.setIcon(icons.icon(icon_name, theme.INK_2 if kind != "primary" else "#FFFFFF", 14))
            btn.setIconSize(QSize(14, 14))
        self.actions.addWidget(btn)
        return btn

    def add_widget(self, widget: QWidget):
        self.actions.addWidget(widget)


class NavButton(QPushButton):
    def __init__(self, text: str, icon_name: str, parent=None):
        super().__init__("  " + text, parent)
        self.setObjectName("nav")
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setIcon(icons.icon(icon_name, theme.INK_2, 17))
        self.setIconSize(QSize(17, 17))
        self.setFixedHeight(36)


class Sidebar(QWidget):
    page_changed = Signal(int)

    ITEMS = [
        ("工作台", "dashboard"),
        ("数据集", "dataset"),
        ("标注", "pen"),
        ("模型与权重", "model"),
        ("评估报告", "chart"),
        ("设置", "settings"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("sidebar")
        self.setFixedWidth(216)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 14, 12, 12)
        lay.setSpacing(2)

        brand = QHBoxLayout()
        brand.setSpacing(10)
        mark = QLabel("A")
        mark.setFixedSize(30, 30)
        mark.setAlignment(Qt.AlignCenter)
        mark.setStyleSheet(
            "background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #2C6BED, stop:1 #5B8FF9);"
            "color:white; font-size:14px; font-weight:700; border-radius:9px;")
        brand.addWidget(mark)
        bt = QVBoxLayout()
        bt.setSpacing(0)
        bt.addWidget(label("AnnoLab", bold=True, size=11))
        bt.addWidget(label("标注 · 分割 · 评估", "faint"))
        brand.addLayout(bt)
        brand.addStretch(1)
        wrap = QWidget()
        wrap.setLayout(brand)
        brand.setContentsMargins(6, 0, 4, 14)
        lay.addWidget(wrap)

        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        lay.addWidget(label("工作区", "sectionTitle"))
        for index, (text, icon_name) in enumerate(self.ITEMS):
            if index == 5:
                lay.addSpacing(6)
                lay.addWidget(label("系统", "sectionTitle"))
            btn = NavButton(text, icon_name)
            self.group.addButton(btn, index)
            lay.addWidget(btn)
        self.group.idClicked.connect(self.page_changed)
        self.group.button(0).setChecked(True)
        lay.addStretch(1)

        env = QFrame()
        env.setObjectName("softPanel")
        el = QVBoxLayout(env)
        el.setContentsMargins(10, 8, 10, 8)
        el.setSpacing(3)
        # These rows used to hard-code "conda · annolab 3.10 / RTX 4060 8 GB",
        # which outlived the environment it described.  They now start from the
        # interpreter actually running the app and are refreshed once the
        # deferred probe has looked at CUDA.
        env_name, py_version = _env_name_version()
        self.env_python = self._env_row(env_name, py_version, theme.OK)
        self.env_gpu = self._env_row("计算设备", "检测中", theme.ACCENT)
        el.addWidget(self.env_python)
        el.addWidget(self.env_gpu)
        lay.addWidget(env)

        user = QHBoxLayout()
        user.setSpacing(9)
        avatar = QLabel("HYD")
        avatar.setFixedSize(26, 26)
        avatar.setAlignment(Qt.AlignCenter)
        avatar.setStyleSheet("background:#DCE6F8; color:#2C6BED; border-radius:13px; font-size:9px; font-weight:700;")
        user.addWidget(avatar)
        ub = QVBoxLayout()
        ub.setSpacing(0)
        ub.addWidget(label("本地用户", bold=True, size=10))
        ub.addWidget(label("本地工作区", "faint"))
        user.addLayout(ub)
        user.addStretch(1)
        uw = QWidget()
        uw.setLayout(user)
        user.setContentsMargins(4, 10, 4, 0)
        lay.addSpacing(6)
        lay.addWidget(uw)

    def _env_row(self, text: str, right: str, color: str) -> QWidget:
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(7)
        dot = QLabel()
        dot.setFixedSize(6, 6)
        dot.setStyleSheet(f"background:{color}; border-radius:3px;")
        h.addWidget(dot)
        left = label(text, "faint")
        h.addWidget(left)
        r = label(right, "faint")
        h.addStretch(1)
        h.addWidget(r)
        # Kept so refresh_env() can rewrite them in place.
        row.left_label = left
        row.right_label = r
        return row

    def refresh_env(self):
        """Fill the two environment rows from the deferred probe (never probes)."""
        try:
            import inference
            info = inference.probe_cached() or {}
        except Exception:                       # noqa: BLE001 - sidebar is cosmetic
            info = {}
        gpu = str(info.get("gpu") or "").replace("NVIDIA GeForce ", "").strip()
        if info.get("cuda") and gpu:
            right, color = gpu, theme.ACCENT
        elif info:
            right, color = "仅 CPU", theme.FAINT
        else:
            right, color = "检测中", theme.ACCENT
        self.env_gpu.left_label.setText("计算设备")
        self.env_gpu.right_label.setText(right)
        dot = self.env_gpu.findChild(QLabel)
        if dot is not None:
            dot.setStyleSheet(f"background:{color}; border-radius:3px;")

    def set_page(self, index: int):
        btn = self.group.button(index)
        if btn:
            btn.setChecked(True)


class KVRow(QWidget):
    def __init__(self, key: str, value: str, mono: bool = False):
        super().__init__()
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 2, 0, 2)
        h.setSpacing(8)
        h.addWidget(label(key, "muted"))
        h.addStretch(1)
        v = label(value, bold=True, size=10)
        if mono:
            v.setStyleSheet('font-family: Consolas, "Cascadia Mono", monospace; font-size:11px;')
        h.addWidget(v)


def clear_layout(layout):
    """Remove every child of a layout immediately (deleteLater alone leaves ghosts)."""
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.setParent(None)
            widget.deleteLater()
        elif item.layout() is not None:
            clear_layout(item.layout())


def make_table(headers: list[str], rows: list[list], widths: list[int] | None = None,
               row_height: int = 40) -> QTableWidget:
    """Lightweight table matching the mockups (no grid, muted header)."""
    table = QTableWidget(len(rows), len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().setVisible(False)
    table.setShowGrid(False)
    table.setSelectionMode(QTableWidget.NoSelection)
    table.setEditTriggers(QTableWidget.NoEditTriggers)
    table.setFocusPolicy(Qt.NoFocus)
    table.setWordWrap(False)
    table.verticalHeader().setDefaultSectionSize(row_height)
    header = table.horizontalHeader()
    header.setHighlightSections(False)
    header.setStretchLastSection(False)
    if widths:
        for i, width in enumerate(widths):
            table.setColumnWidth(i, width)
        header.setSectionResizeMode(0, QHeaderView.Fixed)
        for i in range(1, len(widths)):
            header.setSectionResizeMode(i, QHeaderView.Stretch)
    else:
        header.setSectionResizeMode(QHeaderView.Stretch)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            if isinstance(value, QWidget):
                cell = QWidget()
                lay = QHBoxLayout(cell)
                lay.setContentsMargins(4, 0, 4, 0)
                lay.addWidget(value)
                table.setCellWidget(r, c, cell)
            else:
                item = QTableWidgetItem(str(value))
                if c > 0:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if str(value).startswith("+"):
                    item.setForeground(QColor(theme.OK))
                elif str(value).startswith("-"):
                    item.setForeground(QColor(theme.BAD))
                table.setItem(r, c, item)
    table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    table.setFixedHeight(30 + row_height * len(rows))
    return table
