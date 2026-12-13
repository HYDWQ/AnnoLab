"""AnnoLab — image annotation & segmentation toolkit (PySide6 desktop app)."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPalette, QPixmap
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QMainWindow, QStackedWidget,
                               QWidget)

import inference
import store
import theme
import widgets
from pages.annotate import AnnotatePage
from pages.dashboard import DashboardPage
from pages.datasets import DatasetsPage
from pages.environment import EnvironmentPage
from pages.evaluation import EvaluationPage
from pages.models import ModelsPage


def make_icon() -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(QColor(theme.ACCENT))
    from PySide6.QtGui import QPainter
    p = QPainter(pm)
    p.setPen(QColor("white"))
    f = QFont(theme.FONT_FAMILY, 34)
    f.setBold(True)
    p.setFont(f)
    p.drawText(pm.rect(), Qt.AlignCenter, "A")
    p.end()
    return QIcon(pm)


class MainWindow(QMainWindow):
    def __init__(self, project: store.Project):
        super().__init__()
        self.project = project
        self.setWindowTitle("AnnoLab · 图像标注与分割")
        self.setWindowIcon(make_icon())
        self.resize(1440, 900)
        self.setMinimumSize(1180, 720)

        root = QWidget()
        root.setObjectName("root")
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.sidebar = widgets.Sidebar()
        layout.addWidget(self.sidebar)

        self.stack = QStackedWidget()
        self.pages = [
            DashboardPage(project, self.navigate),
            DatasetsPage(project),
            AnnotatePage(project),
            ModelsPage(project),
            EvaluationPage(project),
            EnvironmentPage(project),
        ]
        for page in self.pages:
            self.stack.addWidget(page)
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(root)

        self.sidebar.page_changed.connect(self.navigate)
        self.pages[1].imported.connect(self._on_imported)
        self.pages[3].changed.connect(self._on_models_changed)
        self.navigate(0)
        # Queued after ModelsPage's own probe, so the cached result is ready and
        # the sidebar can show the real device without importing torch here.
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, self.sidebar.refresh_env)

    def navigate(self, index: int):
        index = max(0, min(index, self.stack.count() - 1))
        self.stack.setCurrentIndex(index)
        self.sidebar.set_page(index)
        page = self.pages[index]
        if hasattr(page, "refresh"):
            page.refresh()

    def _on_imported(self, dataset_id: str = ""):
        self.pages[0].refresh()
        if dataset_id:
            self.pages[2].set_dataset_by_id(dataset_id)
        self.pages[4].refresh()
        self.navigate(2)

    def _on_models_changed(self):
        self.pages[0].refresh()
        self.pages[4].refresh()

    def closeEvent(self, event):
        # Workers run on QThreads owned by the pages; if the window goes first,
        # Qt deletes widgets while a thread is still touching them.
        for page in getattr(self, "pages", []):
            shutdown = getattr(page, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:      # noqa: BLE001 - never block closing
                    pass
        super().closeEvent(event)


def create_app() -> QApplication:
    # Must be set before the QApplication exists: on a 125%/150% Windows scaling
    # this keeps pixmaps crisp and the layout at the sizes we actually designed.
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    inference.prepare_environment()
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont(theme.FONT_FAMILY, 9))
    pal = app.palette()
    pal.setColor(QPalette.Window, QColor(theme.BG))
    pal.setColor(QPalette.Base, QColor(theme.SURFACE))
    pal.setColor(QPalette.Text, QColor(theme.INK))
    pal.setColor(QPalette.WindowText, QColor(theme.INK))
    pal.setColor(QPalette.Highlight, QColor(theme.ACCENT))
    pal.setColor(QPalette.HighlightedText, QColor("white"))
    app.setPalette(pal)
    app.setStyleSheet(theme.QSS)
    return app


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv
    app = create_app()
    project = store.open_or_create_demo()
    window = MainWindow(project)
    window.show()

    if "--screenshot" in argv:
        from PySide6.QtCore import QTimer
        target = Path(argv[argv.index("--screenshot") + 1])
        page = int(argv[argv.index("--page") + 1]) if "--page" in argv else 0

        def capture():
            window.navigate(page)
            app.processEvents()
            window.grab().save(str(target))
            app.quit()

        window.navigate(page)
        QTimer.singleShot(900, capture)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
