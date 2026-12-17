from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPalette

NAME = "Diffusion Wave Trainer"
ASSETS = Path(__file__).resolve().parent / "brand"
CYAN = "#42B5DB"
NIGHT = "#080B15"
ICE = "#F5F7FF"


def logo():
    return QIcon(str(ASSETS / "spiral.svg"))


def configure_app(app):
    if not app.property("manropeRegistered"):
        for weight in ("Regular", "SemiBold"):
            QFontDatabase.addApplicationFont(str(ASSETS / f"Manrope-{weight}.ttf"))
        app.setProperty("manropeRegistered", True)
    app.setApplicationName(NAME)
    app.setApplicationDisplayName(NAME)
    app.setWindowIcon(logo())
    app.setStyle("Fusion")
    font = QFont("Manrope")
    font.setPixelSize(15)
    app.setFont(font)
    palette = app.palette()
    for role, color in [(QPalette.Window, NIGHT), (QPalette.Base, NIGHT),
                        (QPalette.Button, "#1B243A"), (QPalette.Highlight, CYAN),
                        (QPalette.HighlightedText, NIGHT), (QPalette.ButtonText, ICE),
                        (QPalette.Text, ICE), (QPalette.WindowText, ICE),
                        (QPalette.PlaceholderText, "#95A6C2")]:
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
