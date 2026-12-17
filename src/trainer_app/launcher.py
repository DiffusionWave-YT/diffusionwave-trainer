import sys

from PySide6.QtCore import QLockFile, Qt
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QFrame, QMainWindow, QMessageBox

from . import LOCAL
from .catalog import MODELS
from .language import language, load_language, set_language
from .brand import ASSETS, CYAN, NAME, NIGHT, configure_app, logo
from .widgets import STYLE, ComboBox, PageScroll, box, button, icon, label, layout, row


def text(es, en):
    return en if language() == "en" else es


class CatalogCanvas(QFrame):
    def __init__(self):
        super().__init__()
        self.waves = QPixmap(str(ASSETS / "waves.png"))
        self.setLayout(layout(margin=26, gap=0))

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.drawPixmap(self.rect(), self.waves)
        painter.end()


class Launcher(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowIcon(logo())
        self.setMinimumSize(1030, 645)
        self.trainer = None
        load_language(LOCAL)
        self.show_catalog()

    def show_catalog(self):
        if self.trainer is not None:
            if not self.trainer.close():
                return
            self.trainer = None
        self.setWindowTitle(NAME)
        canvas = CatalogCanvas()
        lang = ComboBox()
        lang.setAccessibleName(text("Idioma", "Language"))
        lang.addItems(["Español", "English"])
        lang.setFixedWidth(126)
        lang.setCurrentIndex(int(language() == "en"))
        lang.currentIndexChanged.connect(self.switch_language)
        canvas.layout().addWidget(lang, 0, Qt.AlignRight)
        canvas.layout().addStretch(4)
        cards = box(gap=12)
        cards.setMaximumWidth(820)
        wordmark = box(horizontal=True, gap=8)
        spiral = label()
        spiral.setPixmap(logo().pixmap(100, 100))
        wordmark.layout().addWidget(spiral)
        title = label(NAME, "wordmark")
        title.setTextFormat(Qt.RichText)
        title.setText(f'Diffusion Wave <span style="color:{CYAN}">Trainer</span>')
        title.setAccessibleName(NAME)
        wordmark.layout().addWidget(title)
        cards.layout().addWidget(wordmark, 0, Qt.AlignHCenter)
        cards.layout().addSpacing(40)
        cards.layout().addWidget(label(text("Modelos compatibles", "Supported models"), "catalogHeading"))
        for model in MODELS:
            cards.layout().addWidget(self.model_card(model))
        band = box(horizontal=True)
        band.layout().addWidget(cards)
        canvas.layout().addWidget(band)
        canvas.layout().addStretch(6)
        page = box("page", gap=0)
        page.layout().addWidget(PageScroll(canvas))
        self.setCentralWidget(page)

    def model_card(self, model):
        card = box("catalogCard", horizontal=True, margin=26, gap=22)
        art = box("modelArt")
        art.setFixedSize(86, 86)
        symbol = label()
        symbol.setPixmap(icon("image", CYAN, 40).pixmap(40, 40))
        art.layout().addWidget(symbol, 0, Qt.AlignCenter)
        card.layout().addWidget(art)
        details = box(gap=9)
        details.layout().addWidget(label(model.name, "brand"))
        details.layout().addWidget(row(label(model.desktop, "method"), label(text("Escritorio", "Desktop"), "subtitle"), None))
        if model.server:
            details.layout().addWidget(label(model.server + text(" · Servidor (CLI)", " · Server (CLI)"), "subtitle"))
        card.layout().addWidget(details, 1)
        action = button(text("Abrir entrenador", "Open trainer"), lambda: self.open_model(model), "primary", "right")
        action.setIcon(icon("right", NIGHT))
        action.setLayoutDirection(Qt.RightToLeft)
        action.setAccessibleName(f"{action.text()} · {model.name}")
        action.setAutoDefault(True)
        card.layout().addWidget(action)
        return card

    def switch_language(self, index):
        set_language(("es", "en")[index])
        try:
            LOCAL.mkdir(parents=True, exist_ok=True)
            (LOCAL / "language.txt").write_text(language(), encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, NAME, str(exc))
        self.show_catalog()

    def open_model(self, model):
        if self.trainer is not None:
            return
        try:
            trainer = model.create_window(self.show_catalog)
        except (ImportError, OSError, RuntimeError) as exc:
            QMessageBox.warning(self, model.name, str(exc))
            return
        self.trainer = trainer
        self.setWindowTitle(trainer.windowTitle())
        self.setCentralWidget(trainer)

    def closeEvent(self, event):
        if self.trainer is not None and not self.trainer.close():
            event.ignore()
            return
        event.accept()


def main():
    app = QApplication(sys.argv)
    configure_app(app)
    app.setStyleSheet(STYLE)
    LOCAL.mkdir(exist_ok=True, parents=True)
    lock = QLockFile(str(LOCAL / "gui.lock"))
    if not lock.tryLock(100):
        load_language(LOCAL)
        QMessageBox.information(None, NAME, text("La interfaz ya está abierta.", "The interface is already open."))
        return
    window = Launcher()
    screen = app.primaryScreen().availableGeometry()
    window.resize(min(screen.width()-40, 1350), min(screen.height()-60, 865))
    window.show()
    app.exec()


if __name__ == "__main__":
    main()
