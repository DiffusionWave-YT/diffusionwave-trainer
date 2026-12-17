import json
import math
import re
from pathlib import PureWindowsPath

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QKeySequence, QPainter
from PySide6.QtWidgets import QAbstractItemView, QApplication, QHeaderView, QTreeWidget, QTreeWidgetItem

from .i18n import language, t
from trainer_app.brand import CYAN

PROCESS_MESSAGES = (
    (r"Checkpoint eliminado · paso (\d+)", "Checkpoint eliminado · paso {}", None),
    (r"Advertencia de limpieza de checkpoints · (.+)", "Advertencia de limpieza de checkpoints · {}", "#ffc464"),
    (r"Checkpoint guardado · paso (\d+)", "Checkpoint guardado · paso {}", CYAN),
    (r"Caché preparada · (\d+) ejemplos", "Caché preparada · {} ejemplos", CYAN),
    (r"text · (\d+) pendientes de (\d+)", "Textos · {} pendientes de {}", None),
    (r"images · (\d+) pendientes de (\d+)", "Imágenes · {} pendientes de {}", None),
    (r"Qwen · texto (.+)", "Qwen · texto {}", None),
    (r"VAE · imagen (.+)", "VAE · imagen {}", None),
    (r"Comparando (.+)…", "Comparando {}…", None),
)


def decode_line(line):
    if line.startswith("{"):
        try:
            data = json.loads(line)
            if isinstance(data, dict):
                return data
        except ValueError:
            pass
    return line


def is_step(data):
    return isinstance(data, dict) and "step" in data and "loss" in data


def epoch_progress(record):
    if not record.get("epoch_size") or not record.get("position"):
        return ""
    epoch, index = divmod(record["position"] - 1, record["epoch_size"])
    base = record.get("epoch_base", 0)
    total = f" / {base + record['epochs']}" if record.get("epochs") else ""
    return t("Época {}{} · {} / {} imágenes", base + epoch + 1, total, index + 1, record["epoch_size"])


def training_progress(metrics, done, total, running):
    if not total:
        return ""
    done = min(done, total)
    tenths = 1000 * done // total
    percent = f"{tenths // 10}"
    if tenths % 10:
        percent += ("," if language() == "es" else ".") + str(tenths % 10)
    percent += " %"
    if not running:
        return percent
    if done == total:
        return percent + "   ·   " + t("Finalizando…")
    times = [m.get("seconds") for m in metrics[-50:]]
    times = [s for s in times if isinstance(s, (int, float)) and math.isfinite(s) and s > 0]
    eta = t("Calculando…")
    if len(times) >= 3:
        seconds = math.ceil((total - done) * sum(times) / len(times))
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            eta = f"{hours} h {minutes} min"
        elif minutes:
            eta = f"{minutes} min {seconds} s"
        else:
            eta = f"{seconds} s"
    return percent + "   ·   " + t("Tiempo restante estimado") + " · " + eta


def step_cells(data):
    def number(value, fmt):
        return format(value, fmt) if isinstance(value, (int, float)) else "—"

    size, position = data.get("epoch_size"), data.get("position")
    epoch = data.get("epoch_base", 0) + (position - 1) // size + 1 if size and position else None
    seconds = data.get("seconds")
    speed = data.get("batch", 1) / seconds if seconds and seconds > 0 else None
    return [str(data["step"]), str(epoch) if epoch else "—", number(data["loss"], ".5g"),
            number(data.get("lr"), ".4g"), number(seconds, ".2f"), number(speed, ".2f"),
            number(data.get("grad_norm"), ".4g"), number(data.get("batch"), "g"),
            number(data.get("vram"), ".2f"), number(data.get("shift"), ".5g")]


def event_text(data):
    if isinstance(data, dict):
        names = {"parameters": t("Parámetros"), "blocks": t("Bloques del DiT"), "tensors": t("Tensores"),
                 "cached_examples": t("Ejemplos en caché"), "world": "GPU", "device": t("Dispositivo"),
                 "batch": t("Lote efectivo"), "microbatch": t("Microlote"), "profile": t("Perfil")}
        parts = []
        for key, value in data.items():
            name = names.get(key, key.replace("_", " "))
            if isinstance(value, int):
                value = f"{value:,}".replace(",", " ")
            parts.append(f"{name}  {value}")
        return "   ·   ".join(parts), "\n".join(parts), None
    for prefix, title in (("LoRA · ", t("LoRA guardado")),
                          ("Candidato pendiente de verificación local: ", t("Validación opcional disponible"))):
        if data.startswith(prefix):
            path = data[len(prefix):]
            return f"{title}   ·   {PureWindowsPath(path).name}", f"{title}\n{path}", CYAN
    for pattern, template, color in PROCESS_MESSAGES:
        if match := re.fullmatch(pattern, data):
            text = t(template, *match.groups())
            return text, text, color
    messages = {"PAUSED": "En pausa · checkpoint guardado", "STOPPED": "Detenido con checkpoint",
                "PAUSED_MEMORY": "En pausa · solo en memoria", "STOPPED_WITHOUT_CHECKPOINT": "Detenido sin checkpoint",
                "Generando candidato y controles de paridad…": "Preparando validación…"}
    text = t(messages.get(data, data))
    color = "#ffc464" if re.search(r"error|warning|traceback|exception|advertencia", text, re.I) else None
    return text, text, color


class ActivityLog(QTreeWidget):

    def __init__(self, lines, events_only):
        super().__init__()
        self.setObjectName("log")
        self.setAccessibleName(t("Registro de actividad"))
        self.setMinimumHeight(165)
        self.setRootIsDecorated(False)
        self.setUniformRowHeights(True)
        self.setAlternatingRowColors(True)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.headers = [t("Paso"), t("Época"), t("Pérdida"), "LR", t("s/paso"), "img/s",
                        t("Norma"), t("Lote"), "VRAM (GiB)", "Shift"]
        self.setHeaderLabels(self.headers)
        self.header().setStretchLastSection(False)
        self.header().setSectionResizeMode(QHeaderView.Stretch)
        self.header().setDefaultAlignment(Qt.AlignCenter)
        self.events_only = events_only
        self.steps = 0
        self.follow = True
        bar = self.verticalScrollBar()
        bar.valueChanged.connect(self._track_position)
        bar.rangeChanged.connect(self._follow_tail)
        for line in lines:
            self._insert(decode_line(line))
        self._update_header()
        self.events_only.toggled.connect(self.filter_events)

    def _track_position(self, value):
        self.follow = value == self.verticalScrollBar().maximum()

    def _follow_tail(self, minimum, maximum):
        if self.follow:
            self.verticalScrollBar().setValue(maximum)

    def _insert(self, data):
        metric = is_step(data)
        if metric:
            cells = step_cells(data)
            item = QTreeWidgetItem(cells)
            detail = "\n".join(f"{key}  {value}" for key, value in zip(self.headers, cells))
            if progress := epoch_progress(data):
                detail += "\n" + progress
            if "microbatch" in data:
                detail += "\n" + t("Microlote") + f"  {data['microbatch']}"
            for i in range(len(cells)):
                item.setTextAlignment(i, Qt.AlignCenter)
                item.setToolTip(i, detail)
            item.setForeground(2, QColor(CYAN))
            self.steps += 1
        else:
            text, detail, color = event_text(data)
            item = QTreeWidgetItem([text])
            if color:
                item.setForeground(0, QColor(color))
            item.setToolTip(0, detail)
        self.addTopLevelItem(item)
        item.setFirstColumnSpanned(not metric)
        item.setHidden(metric and self.events_only.isChecked())
        if self.topLevelItemCount() > 1000:
            removed = self.takeTopLevelItem(0)
            if removed.columnCount() > 1:
                self.steps -= 1

    def append_entry(self, data):
        self._insert(data)
        self._update_header()

    def _update_header(self):
        self.setHeaderHidden(not self.steps or self.events_only.isChecked())
        self.events_only.setVisible(self.events_only.isChecked() or 0 < self.steps < self.topLevelItemCount())

    def filter_events(self, enabled):
        self.follow = True
        for i in range(self.topLevelItemCount()):
            item = self.topLevelItem(i)
            item.setHidden(enabled and not item.isFirstColumnSpanned())
        self._update_header()
        self.scrollToBottom()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        count = max(4, self.viewport().width() // 94)
        for i in range(4, self.columnCount()):
            self.setColumnHidden(i, i >= count)

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.topLevelItemCount() or (self.events_only.isChecked() and self.steps == self.topLevelItemCount()):
            painter = QPainter(self.viewport())
            painter.setPen(QColor("#AABAD8"))
            painter.drawText(self.viewport().rect(), Qt.AlignCenter, t("Aquí aparecerán los mensajes del proceso."))
            painter.end()

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.Copy):
            rows = sorted(self.selectedItems(), key=self.indexOfTopLevelItem)
            if rows:
                QApplication.clipboard().setText("\n".join(item.toolTip(0).replace("\n", " · ") for item in rows))
            return
        super().keyPressEvent(event)
