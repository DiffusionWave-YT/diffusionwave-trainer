from PySide6.QtCore import QThread, Signal

from . import project as pr
from .i18n import t, language, set_language


class Review(QThread):
    progress = Signal(int, int)

    def __init__(self, parent, action, cfg, previous):
        super().__init__(parent)
        self.lang = language()
        self.action, self.cfg, self.previous = action, cfg.copy(), previous
        self.report = self.command = self.error = None
        self.cached = self.cancelled = False

    def run(self):
        set_language(self.lang)
        try:
            pr.validate_models(self.cfg)
            self.report = pr.inspect_data(self.cfg, self.progress.emit, self.isInterruptionRequested)
            if self.report is None or self.report.issues or self.action == "data":
                return
            items = self.report.items
            if items != self.previous:
                self.report.issues.append(t("Los archivos cambiaron después de la revisión"))
                return
            run = pr.validate_settings(self.cfg, len(items))
            self.cached = pr.validate_cache(self.cfg, items, run if self.action == "train" else None,
                                            self.isInterruptionRequested)
            if self.action == "prepare" and not self.cached and not self.isInterruptionRequested():
                self.command = pr.prepare_command(self.cfg, items)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
