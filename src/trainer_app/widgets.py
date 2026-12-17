from pathlib import Path

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QPainter, QPixmap, QIcon
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
                               QScrollArea, QFrame, QGridLayout, QSizePolicy, QComboBox, QSpinBox)

from .brand import CYAN, ICE

from .icons import ICONS

STYLE = """
* {font-family:"Manrope","Segoe UI"; font-size:15px; color:ICE_COLOR; outline:none;}
QMainWindow,QDialog,QWidget#page,QScrollArea,QScrollArea>QWidget>QWidget {background:#080B15;}
QWidget#top {background:#0E1424; border-bottom:1px solid #24304A;}
QWidget#side {background:#0E1424;border-right:1px solid #24304A;}
QWidget#summary {background:#0E1424;border-left:1px solid #24304A;}
QLabel {background:transparent;}
QLabel#wordmark {font-size:46px;font-weight:600;letter-spacing:-1px;}
QLabel#catalogHeading {font-size:22px;font-weight:600;}
QFrame#catalogCard {background:rgba(16,24,44,242);border:1px solid #2D405F;border-radius:16px;}
QFrame#catalogCard QPushButton#primary {padding:11px 19px;border-radius:9px;}
QLabel#title {font-size:25px;font-weight:600;}
QLabel#brand {font-size:21px;font-weight:600;}
QLabel#h2 {font-size:17px; font-weight:600;}
QLabel#small {font-size:13px;color:#A2B1CB;}
QLabel#subtitle {color:#B1BED6;font-size:14px;}
QLabel#good {color:CYAN_COLOR;font-size:14px;font-weight:600;}
QLabel#warn {color:#ffc464;font-size:14px;}
QLabel#value {font-weight:600;}
QLabel#kicker {font-size:12px;font-weight:600;color:#95A6C5;letter-spacing:1px;}
QLabel#summarySection {font-size:12px;font-weight:600;letter-spacing:1px;color:#74C6E2;}
QLabel#summaryTitle {font-size:20px;font-weight:600;}
QLabel#stat {color:ICE_COLOR;font-size:14px;font-weight:600;}
QLabel#caption {font-size:14px;color:#CFDAF0;font-weight:500;}
QLabel#method {font-weight:600;color:#74C6E2;border:1px solid #225370;
    border-radius:5px;background:#0C2C43;padding:3px 9px;}
QLabel#plan {color:#C3EBFF;font-size:14px;background:#10273E;border-radius:6px;padding:9px 12px;}
QFrame#telemetry {background:#0A0F1D;border:1px solid #273550;border-radius:10px;}
QFrame#divider {background:#293550;}
QLabel#sensor {font-size:12px;font-weight:600;color:#B8C6E0;}
QLabel#reading {font-size:13px;font-weight:600;color:ICE_COLOR;}
QLabel#device {font-size:15px;font-weight:600;color:ICE_COLOR;}
QPushButton#refreshDevice {min-height:16px;padding:2px;border-color:transparent;background:transparent;}
QPushButton#refreshDevice:hover {background:#1D2C47;}
QPushButton#refreshDevice:focus {border-color:CYAN_COLOR;}
QFrame#rule {background:#24304A;max-height:1px;}
QFrame#panel {background:#121A2D;border:1px solid #24304A;border-radius:10px;}
QFrame#modelArt {background:#102C48;border:1px solid #225370;border-radius:14px;}
QFrame#tabs {background:#121A2D;border:1px solid #24304A;border-radius:9px;}
QLineEdit,QComboBox,QSpinBox,QPlainTextEdit,QListWidget,QListView {background:#080B15;padding:7px 10px; border:1px solid #425270; border-radius:6px; selection-background-color:#214F7D;}
QComboBox,QLineEdit,QSpinBox {min-height:23px;max-height:23px;}
QSpinBox {padding:7px 10px;}
QLineEdit:focus,QComboBox:focus,QSpinBox:focus,QPlainTextEdit:focus,QListView:focus {border-color:CYAN_COLOR;}
QComboBox QAbstractItemView {background:#151F35;selection-background-color:#204E77;selection-color:white;padding:6px;}
QListView#issues::item {padding:8px 3px; border-bottom:1px solid #24304A; color:#ffc464;}
QPushButton#nav:disabled {color:#8897B4;}
QComboBox::drop-down {width:28px; border:0;}
QComboBox::down-arrow {image:url("ASSETS/arrow.svg");width:14px;height:14px;}
QSpinBox::up-button, QSpinBox::down-button {width:22px; background:#1E2941; border:none;}
QSpinBox::up-button:hover,QSpinBox::down-button:hover {background:#303D5E;}
QSpinBox::up-arrow {image:url("ASSETS/plus.svg");width:12px;height:12px;}
QSpinBox::down-arrow {image:url("ASSETS/minus.svg");width:12px;height:12px;}
QScrollArea {border:none;}
QScrollBar:vertical {width:9px; background:transparent;}
QScrollBar::handle:vertical {background:#405073;min-height:36px;border-radius:4px;}
QScrollBar::handle:vertical:hover {background:#7287AE;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {background:transparent;}
QPushButton {padding:7px 12px; min-height:23px; border:1px solid #3D4E6E;border-radius:6px;background:#1B263E;font-weight:500;}
QPushButton:hover {background:#25334F;border-color:#718BB8;}
QPushButton:pressed {background:#111B2E;}
QPushButton#nav {padding:4px 11px;text-align:left;border:1px solid transparent;background:transparent;font-weight:500;}
QPushButton#nav:hover {background:#17233B;}
QPushButton#nav:checked {background:#0E2C47;border:1px solid #20577A;color:#78CAE5;font-weight:600;}
QPushButton#primary {font-size:15px;padding:10px 7px;background:CYAN_COLOR;border:1px solid CYAN_COLOR;color:#041224;font-weight:600;}
QPushButton#primary:hover {background:#67C5E4;}
QPushButton#primary:pressed {background:#329FC5;}
QPushButton#tab {padding:5px 8px;border:1px solid transparent;background:transparent;color:#B6C5DE;}
QPushButton#tab:hover {background:#17233B;}
QPushButton#tab:checked {background:#112F4B;border:1px solid #265879;color:#78CAE5;font-weight:600;}
QPushButton#mini {padding:7px 9px;}
QPushButton#info {padding:0;min-height:20px;border-color:transparent;background:transparent;}
QPushButton#info:hover {background:#223553;}
QPushButton#stop:hover {border-color:#ff977e;color:#ffae99;}
QPushButton:disabled,QPushButton#primary:disabled,QComboBox:disabled,QSpinBox:disabled,QLineEdit:disabled {
    color:#90A1BF;background:#141E33;border-color:#273654;}
QPushButton:focus,QPushButton#nav:focus,QPushButton#tab:focus,QPushButton#info:focus {border-color:CYAN_COLOR;}
QPushButton#primary:focus {border-color:white;}
QTreeWidget#log {background:#0B1120;alternate-background-color:#10192C;
    color:#DCE5FC;border:1px solid #293A58;border-radius:7px;font-size:14px;}
QTreeWidget#log:focus {border-color:CYAN_COLOR;}
QTreeWidget#log::item {padding:6px 8px;}
QTreeWidget#log::item:hover {background:#172842;}
QTreeWidget#log::item:selected {background:#174566;color:white;}
QTreeWidget#log QHeaderView::section {background:#19243A;color:#CAD8EF;
    font-size:13px;font-weight:600;padding:7px 0;border:none;border-bottom:1px solid #293A58;}
QCheckBox#events_only {font-size:14px;padding:2px 0;}
QToolTip {background:#17233B; color:white; border:1px solid #52678D; padding:6px;}
QCheckBox {spacing:8px;padding:5px 0;}
QCheckBox::indicator {width:17px;height:17px;border:1px solid #647B9E;border-radius:4px;}
QCheckBox:focus {color:#83CFE8;}
QCheckBox::indicator:checked {background:CYAN_COLOR;border-color:CYAN_COLOR;image:url("ASSETS/check.svg");}
QProgressBar {border:none;border-radius:5px;background:#273651;min-height:10px;max-height:10px;}
QProgressBar::chunk {border-radius:5px;background:CYAN_COLOR;}
QListWidget::item {padding:9px;}
QListWidget::item:selected {background:#194465;color:white;border-radius:5px;}
""".replace("ASSETS", Path(__file__).parent.as_posix()).replace("ICE_COLOR", ICE).replace("CYAN_COLOR", CYAN)


def icon(name, color="#D9E5FA", size=22):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
           f'<path d="{ICONS[name]}" fill="none" stroke="{color}" stroke-width="1.8" '
           'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    pix = QPixmap(size * 2, size * 2)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


def label(text="", kind="", wrap=False):
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setWordWrap(wrap)
    w.setObjectName(kind)
    if wrap:
        w.setMinimumWidth(10)
        w.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    return w


def button(text, callback=None, kind="", symbol=None, hint=""):
    b = QPushButton(text)
    b.setObjectName(kind)
    b.setCursor(Qt.PointingHandCursor)
    if symbol:
        b.setIcon(icon(symbol))
        b.setIconSize(QSize(19, 19))
    if hint:
        b.setToolTip(hint)
        b.setAccessibleName(hint)
    if callback:
        b.clicked.connect(lambda checked=False: callback())
    return b


def layout(horizontal=False, gap=12, margin=0):
    box = QHBoxLayout() if horizontal else QVBoxLayout()
    box.setContentsMargins(margin, margin, margin, margin)
    box.setSpacing(gap)
    return box


def box(name="", horizontal=False, gap=12, margin=0):
    w = QFrame()
    w.setObjectName(name)
    w.setLayout(layout(horizontal, gap, margin))
    return w


def row(*widgets, gap=12):
    r = box(horizontal=True, gap=gap)
    for w in widgets:
        if w is None:
            r.layout().addStretch()
        else:
            r.layout().addWidget(w, 1 if w.objectName() == "field" else 0)
    return r


def rule():
    w = QFrame()
    w.setObjectName("rule")
    w.setFixedHeight(1)
    return w


def field(name, widget):
    f = box("field", gap=5)
    caption = label(name, "caption", True)
    f.layout().addWidget(caption)
    f.layout().addWidget(widget)
    target = widget.layout().itemAt(0).widget() if widget.objectName() == "path" else widget
    caption.setBuddy(target)
    target.setAccessibleName(name)
    f.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    return f


def panel(*widgets, gap=12):
    group = box("panel", gap=gap, margin=16)
    for widget in widgets:
        group.layout().addWidget(widget)
    return group


class ComboBox(QComboBox):
    def wheelEvent(self, event):
        event.ignore()


class SpinBox(QSpinBox):
    def wheelEvent(self, event):
        event.ignore()


class Panels(QFrame):

    CARD_WIDTH = 540
    MONITOR_WIDTH = 1680

    def __init__(self, *cards, monitor=False):
        super().__init__()
        self.cards = cards
        self.monitor = monitor
        self.columns = 0
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(14)
        self.arrange(0)

    def arrange(self, width, *, refresh=False):
        if self.monitor:
            columns = 2 if width >= self.MONITOR_WIDTH else 1
        else:
            columns = min(len(self.cards), max(1, width // self.CARD_WIDTH))
        if columns == self.columns and not refresh:
            return
        self.columns = columns
        grid = self.layout()
        while grid.count():
            grid.takeAt(0)
        for i, card in enumerate(self.cards):
            row, col = divmod(i, columns)
            span = columns - col if i == len(self.cards) - 1 else 1
            grid.addWidget(card, row, col, 1, span)
            if not self.monitor:
                grid.setAlignment(card, Qt.AlignTop)
            grid.setColumnStretch(i, int(i < columns))
        if self.monitor:
            grid.setColumnStretch(0, 2)
            grid.setRowStretch(0, 2)
            grid.setRowStretch(1, int(columns == 1))
        self.updateGeometry()


class PageScroll(QScrollArea):
    def __init__(self, page):
        super().__init__()
        self.groups = page.findChildren(Panels)
        margins = page.layout().contentsMargins()
        self.insets = margins.left() + margins.right()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setWidget(page)

    def resizeEvent(self, event):
        for group in self.groups:
            group.arrange(self.width() - self.insets)
        super().resizeEvent(event)
