from contextvars import ContextVar

_current = ContextVar("language", default="es")


def language():
    return _current.get()


def set_language(code):
    _current.set("en" if code == "en" else "es")


def load_language(folder):
    try:
        set_language((folder / "language.txt").read_text(encoding="utf-8").strip())
    except (OSError, UnicodeError):
        set_language("es")
