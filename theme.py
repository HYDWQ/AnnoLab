"""AnnoLab visual theme: palette, fonts and the global stylesheet."""

from PySide6.QtGui import QColor, QFont

# ----------------------------------------------------------------------------
# palette (matches the design mockups)
# ----------------------------------------------------------------------------
BG = "#F5F7FA"
SURFACE = "#FFFFFF"
LINE = "#E6EAF0"
LINE_SOFT = "#EFF2F6"
INK = "#161B22"
INK_2 = "#3B4450"
MUTED = "#6E7885"
FAINT = "#9AA3AF"
ACCENT = "#2C6BED"
ACCENT_SOFT = "#EDF3FE"
ACCENT_LINE = "#C9DBFB"
OK = "#18A058"
OK_SOFT = "#E8F6EE"
WARN = "#C97A12"
WARN_SOFT = "#FDF3E4"
BAD = "#D64545"
BAD_SOFT = "#FCECEC"

CLASS_COLORS = ["#22C55E", "#3B82F6", "#F59E0B", "#8B5CF6",
                "#EF4444", "#14B8A6", "#EC4899", "#94A3B8"]

FONT_FAMILY = "Microsoft YaHei UI"


def qcolor(value: str, alpha: int | None = None) -> QColor:
    c = QColor(value)
    if alpha is not None:
        c.setAlpha(alpha)
    return c


def font(size: int = 13, weight: QFont.Weight = QFont.Normal) -> QFont:
    f = QFont(FONT_FAMILY, size)
    f.setWeight(weight)
    return f


QSS = f"""
* {{
    font-family: "{FONT_FAMILY}", "Segoe UI", sans-serif;
    font-size: 13px;
    color: {INK};
}}
QMainWindow, QWidget#root {{ background: {BG}; }}
QWidget#sidebar {{ background: {SURFACE}; border-right: 1px solid {LINE}; }}
QWidget#topbar {{ background: {SURFACE}; border-bottom: 1px solid {LINE}; }}

QFrame#card {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 10px;
}}
QFrame#softPanel {{
    background: #FBFCFE;
    border: 1px solid {LINE};
    border-radius: 10px;
}}

QLabel#pageTitle {{ font-size: 16px; font-weight: 700; }}
QLabel#pageSub {{ font-size: 11.5px; color: {FAINT}; }}
QLabel#cardTitle {{ font-size: 13px; font-weight: 600; }}
QLabel#muted {{ color: {MUTED}; font-size: 12px; }}
QLabel#faint {{ color: {FAINT}; font-size: 11.5px; }}
QLabel#statValue {{ font-size: 26px; font-weight: 700; }}
QLabel#statLabel {{ color: {MUTED}; font-size: 12px; }}
QLabel#hero {{ font-size: 30px; font-weight: 700; }}
QLabel#sectionTitle {{ color: {FAINT}; font-size: 11px; font-weight: 600; letter-spacing: 1px; }}

QPushButton {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 7px;
    padding: 5px 12px;
    font-size: 12.5px;
    color: {INK_2};
}}
QPushButton:hover {{ border-color: #CBD5E1; background: #FAFBFD; }}
QPushButton:pressed {{ background: #F2F5FA; }}
QPushButton:disabled {{ color: {FAINT}; background: #FAFBFC; }}
QPushButton#primary {{
    background: {ACCENT}; border: 1px solid {ACCENT}; color: white; font-weight: 600;
}}
QPushButton#primary:hover {{ background: #2A63D8; }}
QPushButton#primary:disabled {{ background: #9DB8F2; border-color: #9DB8F2; }}
QPushButton#ghost {{ border-color: transparent; background: transparent; color: {MUTED}; }}
QPushButton#ghost:hover {{ background: #F2F5FA; color: {INK_2}; }}
QPushButton#nav {{
    border: none; background: transparent; text-align: left;
    padding: 8px 10px; border-radius: 8px; color: {INK_2}; font-size: 13px;
}}
QPushButton#nav:hover {{ background: #F6F8FB; }}
QPushButton#nav:checked {{ background: {ACCENT_SOFT}; color: {ACCENT}; font-weight: 600; }}

QFrame#statIcon {{ background: #F2F5FA; border-radius: 8px; }}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {SURFACE}; border: 1px solid {LINE}; border-radius: 7px;
    padding: 5px 9px; min-height: 20px; selection-background-color: {ACCENT_SOFT};
    selection-color: {INK};
}}
QLineEdit:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{
    background: {SURFACE}; border: 1px solid {LINE}; selection-background-color: {ACCENT_SOFT};
    selection-color: {INK}; outline: none;
}}

QTableWidget {{
    background: {SURFACE}; border: none; gridline-color: {LINE_SOFT};
    selection-background-color: {ACCENT_SOFT}; selection-color: {INK};
}}
QTableWidget::item {{ padding: 6px 4px; border-bottom: 1px solid {LINE_SOFT}; }}
QHeaderView::section {{
    background: {SURFACE}; border: none; border-bottom: 1px solid {LINE_SOFT};
    color: {FAINT}; font-size: 10.5px; font-weight: 600; padding: 4px;
    text-align: left;
}}
QTableCornerButton::section {{ background: {SURFACE}; border: none; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #D5DBE4; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: #BFC7D3; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #D5DBE4; border-radius: 4px; min-width: 30px; }}

QSlider::groove:horizontal {{ height: 4px; background: #E8ECF3; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    width: 12px; height: 12px; margin: -5px 0; border-radius: 6px;
    background: white; border: 2px solid {ACCENT};
}}

QProgressBar {{
    border: none; background: #EDF0F5; border-radius: 3px; height: 6px; text-align: center;
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}

QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget::item {{ border-radius: 7px; padding: 4px; }}
QListWidget::item:selected {{ background: {ACCENT_SOFT}; color: {INK}; }}

QToolTip {{
    background: {INK}; color: white; border: none; padding: 5px 8px; border-radius: 5px;
}}
QMenu {{ background: {SURFACE}; border: 1px solid {LINE}; padding: 4px; }}
QMenu::item {{ padding: 6px 18px; border-radius: 5px; }}
QMenu::item:selected {{ background: {ACCENT_SOFT}; }}
"""
