"""Environment & packaging page (conda, CUDA, deployment)."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QComboBox, QGridLayout, QHBoxLayout, QLabel,
                               QPushButton, QVBoxLayout, QWidget)

import inference
import theme
import widgets
from PySide6.QtWidgets import QMessageBox
from store import Project


class EnvironmentPage(QWidget):
    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self.project = project
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = widgets.PageHeader("环境与部署", "Anaconda 虚拟环境、依赖检查与离线分发")
        self.status_pill = widgets.Pill("检测中", "")
        header.add_widget(self.status_pill)
        self.btn_probe = header.add_button("重新检测", "", "refresh")
        self.btn_export = header.add_button("导出 environment.yml", "primary", "export")
        self.btn_probe.clicked.connect(lambda: self.refresh(force=True))
        self.btn_export.clicked.connect(self.export_env)
        root.addWidget(header)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(14)

        top = QHBoxLayout()
        top.setSpacing(14)
        self.card_env = self._info_card("conda", "Conda 环境", "")
        self.card_gpu = self._info_card("model", "GPU / CUDA", "")
        self.card_deps = self._info_card("chart", "依赖检查", "")
        for card in (self.card_env, self.card_gpu, self.card_deps):
            top.addWidget(card)
        lay.addLayout(top)

        row = QHBoxLayout()
        row.setSpacing(14)
        row.addWidget(self._deps_card(), 1)
        row.addWidget(self._package_card())
        lay.addLayout(row, 1)

        lay.addWidget(self._deploy_strip())
        root.addWidget(body, 1)
        # Probing imports torch and shells out to conda (up to 20 s), so it must
        # not run while the window is still being built: schedule it for right
        # after the event loop starts and only when the page is first shown.
        self._probed = False
        self._probe_timer = QTimer(self)
        self._probe_timer.setSingleShot(True)
        self._probe_timer.setInterval(0)
        self._probe_timer.timeout.connect(self.refresh)
        QTimer.singleShot(0, self._probe_if_visible)

    def _probe_if_visible(self):
        # Not shown yet: leave the "检测中" placeholder and let showEvent do the
        # work.  Probing here would be exactly the start-up stall we are fixing.
        if self.isVisible():
            self._probe_timer.start()

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        if not self._probed:
            self._probe_timer.start()

    # ------------------------------------------------------------------
    def _info_card(self, icon_name, title, subtitle) -> QWidget:
        card = widgets.Card()
        lay = card.body_layout
        lay.setSpacing(6)
        head = QHBoxLayout()
        ic = QLabel()
        ic.setPixmap(__import__("icons").pixmap(icon_name, theme.ACCENT, 17))
        ic.setFixedSize(34, 34)
        ic.setAlignment(Qt.AlignCenter)
        ic.setStyleSheet(f"background:{theme.ACCENT_SOFT};border-radius:9px;")
        head.addWidget(ic)
        box = QVBoxLayout()
        box.setSpacing(0)
        title_label = widgets.label(title, bold=True)
        box.addWidget(title_label)
        self._sub_labels = getattr(self, "_sub_labels", {})
        sub = widgets.label(subtitle, "faint")
        box.addWidget(sub)
        head.addLayout(box)
        head.addStretch(1)
        pill = widgets.Pill("", "")
        head.addWidget(pill, 0, Qt.AlignTop)
        lay.addLayout(head)
        detail = QWidget()
        dl = QHBoxLayout(detail)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(16)
        lay.addWidget(detail)
        card._pill = pill
        card._sub = sub
        card._title = title_label
        card._detail = dl
        return card

    def _deps_card(self) -> QWidget:
        card = widgets.Card("关键依赖", "推理与标注所需")
        card.add_header_widget(widgets.Pill("自动检测", ""))
        self.deps_host = QWidget()
        self.deps_layout = QVBoxLayout(self.deps_host)
        self.deps_layout.setContentsMargins(0, 0, 0, 0)
        card.body_layout.addWidget(self.deps_host)
        card.body_layout.addWidget(widgets.hline())
        card.body_layout.addWidget(widgets.label("环境创建命令", "sectionTitle"))
        code = QLabel(
            "conda create -n annolab python=3.10 -y\n"
            "conda activate annolab\n"
            'pip install PySide6 opencv-python numpy\n'
            "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121\n"
            "pip install ultralytics")
        code.setTextInteractionFlags(Qt.TextSelectableByMouse)
        code.setStyleSheet(
            "background:#F7F9FC;border:1px solid #EFF2F6;border-radius:7px;"
            'padding:10px 12px;font-family:Consolas,"Cascadia Mono",monospace;'
            "font-size:11.5px;color:#3B4450;line-height:1.6;")
        card.body_layout.addWidget(code)
        card.body_layout.addStretch(1)
        return card

    def _package_card(self) -> QWidget:
        card = widgets.Card("打包分发")
        card.setFixedWidth(372)
        card.add_header_widget(widgets.Pill("Windows x64", ""))
        lay = card.body_layout
        lay.addWidget(widgets.label("打包方式", "muted"))
        combo = QComboBox()
        combo.addItems(["PyInstaller · 单目录", "PyInstaller · 单文件"])
        lay.addWidget(combo)
        lay.addWidget(widgets.label("输出目录", "muted"))
        out = QLabel("dist\\AnnoLab\\AnnoLab.exe")
        out.setStyleSheet(
            "border:1px solid #E6EAF0;border-radius:7px;padding:6px 9px;"
            'font-family:Consolas,"Cascadia Mono",monospace;font-size:11.5px;')
        lay.addWidget(out)
        lay.addWidget(widgets.hline())
        # 体积以前写死成"约 60 MB"，跟实际产物（zip 98.6 MB / 解压 248 MB）
        # 差了一倍多；现在量 dist 和 release 里的真实文件，量不到才退回"未打包"。
        for key, value in (("上次打包", self._last_build_text()),
                           ("包体积", self._package_size_text()),
                           ("目标机器", "Win10/11 · 8 GB RAM")):
            lay.addWidget(widgets.KVRow(key, value))
        lay.addStretch(1)
        btn = QPushButton("  生成分发包")
        btn.setObjectName("primary")
        btn.setFixedHeight(36)
        btn.clicked.connect(lambda: QMessageBox.information(
            self, "打包", "请在项目目录执行：\n\npowershell -ExecutionPolicy Bypass -File build_exe.ps1"))
        lay.addWidget(btn)
        return card

    # -- 打包信息：量真实产物，不写死数字 ------------------------------
    def _source_root(self) -> Path:
        """Project root as laid out in a source checkout.

        Frozen, ``__file__`` lives in ``_internal``, so ``dist/`` and ``release/``
        are simply not there; :meth:`_package_dir` handles that case separately.
        """
        return Path(__file__).resolve().parent.parent

    def _release_dir(self) -> Path:
        return self._source_root() / "release"

    def _package_dir(self) -> Path:
        if getattr(sys, "frozen", False):
            return Path(sys.executable).resolve().parent
        return self._source_root() / "dist" / "AnnoLab"

    def _last_build_text(self) -> str:
        exe = self._package_dir() / "AnnoLab.exe"
        try:
            return datetime.fromtimestamp(exe.stat().st_mtime).strftime("%m-%d %H:%M")
        except OSError:
            return "—"

    def _package_size_text(self) -> str:
        """``解压 248 MB · zip 98.6 MB``, measured; ``未打包`` when absent."""
        parts = []
        folder = self._package_dir()
        if folder.is_dir():
            total = 0
            for path in folder.rglob("*"):
                try:
                    if path.is_file():
                        total += path.stat().st_size
                except OSError:      # a file vanished mid-scan
                    continue
            if total:
                parts.append(f"解压 {total / 1024 / 1024:.0f} MB")
        zips = sorted(self._release_dir().glob("*.zip")) if self._release_dir().is_dir() else []
        if zips:
            parts.append(f"zip {zips[0].stat().st_size / 1024 / 1024:.1f} MB")
        return " · ".join(parts) if parts else "未打包"

    def _deploy_strip(self) -> QWidget:
        card = widgets.Card()
        card.setFixedHeight(96)
        h = QHBoxLayout()
        h.setContentsMargins(4, 4, 4, 4)
        h.setSpacing(22)
        card.body_layout.addLayout(h)
        h.addWidget(widgets.label("部署到其他电脑", bold=True))
        steps = [("1", "拷贝 dist\\AnnoLab 整个目录"),
                 ("2", "目标机安装 VC++ 运行库（如缺失）"),
                 ("3", "首次启动选择数据与权重目录")]
        for num, text in steps:
            row = QHBoxLayout()
            row.setSpacing(7)
            badge = QLabel(num)
            badge.setFixedSize(20, 20)
            badge.setAlignment(Qt.AlignCenter)
            badge.setStyleSheet(
                f"background:{theme.ACCENT_SOFT};color:{theme.ACCENT};border-radius:10px;"
                "font-size:10.5px;font-weight:700;")
            row.addWidget(badge)
            row.addWidget(widgets.label(text, "muted"))
            h.addLayout(row)
        h.addStretch(1)
        btn = QPushButton("查看部署文档")
        btn.setObjectName("ghost")
        btn.setToolTip("打开项目内的部署说明")
        btn.clicked.connect(self.show_deploy_doc)
        h.addWidget(btn)
        return card

    def show_deploy_doc(self):
        """Open README's deployment section, or explain where it lives."""
        for name in ("README.md", "docs/部署说明.md", "DEPLOY.md"):
            path = Path(__file__).resolve().parent.parent / name
            if path.exists():
                QMessageBox.information(
                    self, "部署文档",
                    f"部署步骤见：\n{path}\n\n"
                    "要点：\n"
                    "1. 拷贝 dist\\AnnoLab 整个目录到目标机；\n"
                    "2. 目标机需要 VC++ 运行库；\n"
                    "3. 首次启动后在「模型与推理」页指定权重目录。")
                return
        QMessageBox.information(
            self, "部署文档",
            "项目里没有找到 README.md / DEPLOY.md。\n\n"
            "基础步骤：拷贝 dist\\AnnoLab 整个目录，"
            "目标机安装 VC++ 运行库，首次启动后指定数据与权重目录。")

    # ------------------------------------------------------------------
    def refresh(self, force: bool = False):
        # ``force`` is what the "重新检测" button asks for: without it the
        # memoised probe / conda list would make the button a no-op.
        info = inference.probe(refresh=force)
        envs = inference.conda_envs(refresh=force)
        env_name = inference.runtime_env_name()
        # 打包版没有可激活的环境，"_internal" 只会让人以为坏了：换成 exe 所在
        # 目录，标题也改叫"内置运行时"，跟侧边栏保持一个说法。
        frozen = getattr(sys, "frozen", False)
        self.card_env._title.setText("内置运行时" if frozen else "Conda 环境")
        self.card_env._sub.setText(
            str(inference.APP_HOME) if frozen else info["prefix"])
        self.card_env._pill.setText("运行中" if env_name else "未知")
        self.card_env._pill.setStyleSheet(
            f"background:{theme.OK_SOFT};color:{theme.OK};border-radius:9px;"
            "padding:1px 8px;font-size:11px;font-weight:600;")
        self._set_details(self.card_env, [
            ("Python", info["python"]),
            ("PyTorch", info["torch"] or "未安装"),
            ("conda 环境", ", ".join(envs) if envs else "未检测到")])

        self.card_gpu._sub.setText(info["gpu"] or "未检测到 NVIDIA GPU")
        self.card_gpu._pill.setText("CUDA" if info["cuda"] else "CPU")
        self._set_details(self.card_gpu, [
            ("CUDA", "可用" if info["cuda"] else "不可用"),
            ("ultralytics", info["ultralytics"] or "未安装"),
            ("SAM", info["sam"] or "未安装")])

        missing = [k for k in ("torch", "ultralytics") if not info[k]]
        self.card_deps._sub.setText("pip / conda 混合环境")
        self.card_deps._pill.setText("全部满足" if not missing else "缺少依赖")
        self._set_details(self.card_deps, [
            ("conda 环境数", str(len(envs))), ("缺失依赖", str(len(missing))),
            ("OpenCV", info["opencv"] or "未安装")])

        self.status_pill.setText("环境就绪" if not missing else "待配置")
        self._fill_deps(info)
        self._probed = True

    def _set_details(self, card, pairs):
        widgets.clear_layout(card._detail)
        for key, value in pairs:
            box = QVBoxLayout()
            box.setSpacing(0)
            box.addWidget(widgets.label(key, "faint"))
            box.addWidget(widgets.label(str(value), bold=True, size=10))
            card._detail.addLayout(box)

    def _fill_deps(self, info):
        widgets.clear_layout(self.deps_layout)
        rows = [
            ("PySide6", "6.9.2", "桌面界面", "OK"),
            ("opencv-python", info["opencv"] or "—", "图像处理", "OK" if info["opencv"] else "缺失"),
            ("torch", info["torch"] or "—", "推理后端", "OK" if info["torch"] else "缺失"),
            ("ultralytics", info["ultralytics"] or "—", "YOLO 推理", "OK" if info["ultralytics"] else "缺失"),
            ("numpy", "2.x", "数值计算", "OK"),
        ]
        table = widgets.make_table(["包", "版本", "用途", "状态"], rows,
                                   widths=[180, 130, 160, 70], row_height=32)
        self.deps_layout.addWidget(table)

    def export_env(self):
        target = inference.export_environment(self.project.root)
        QMessageBox.information(self, "已导出", f"已写入：\n{target}")
