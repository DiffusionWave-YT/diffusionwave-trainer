from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QScrollArea, QSizePolicy

from trainer_app.widgets import box, label, row, rule
from . import project as pr
from ..optimization import DW_SHAPES, SAMPLERS
from .i18n import language, t
from .pages import CURVE_LABELS, SHIFT_LABELS


def duration(amount, epochs):
    if epochs:
        unit = t("Época") if amount == 1 else t("Épocas")
    else:
        unit = t("Paso") if amount == 1 else t("Pasos")
    return f"{amount} {unit.lower()}"


def number(value):
    text = f"{value:.10f}".rstrip("0").rstrip(".") if 1e-8 <= value < 1 else f"{value:g}"
    return text.replace(".", ",") if language() == "es" else text


class SummaryValue(QLabel):
    def __init__(self, name):
        super().__init__()
        self.setObjectName("stat")
        self.setAccessibleName(name)
        self.setTextFormat(Qt.PlainText)
        self.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.full = ""

    def display(self, value):
        self.full = str(value)
        self.setAccessibleDescription(self.full)
        self.fit()

    def fit(self):
        text = self.fontMetrics().elidedText(self.full, Qt.ElideMiddle, self.width())
        self.setText(text)
        self.setToolTip(self.full if text != self.full else "")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()


class SummaryPanel(QScrollArea):
    sections = (
        ("", ("Modelo", "Dataset", "Ejemplos", "Resolución")),
        ("Entrenamiento", ("Duración", "Repeticiones", "Lote × acumulación", "Lote efectivo",
                           "Actualizaciones", "Reanudar desde", "Nueva etapa", "Épocas acumuladas", "Pasos acumulados", "Semilla")),
        ("LoRA y memoria", ("Rango / Alfa", "Bloques", "Proyecciones", "Parámetros", "Training Adapter",
                             "Gradient Checkpointing", "VRAM base")),
        ("Optimización", ("Optimizador", "Tasa de aprendizaje", "Curva de LR", "LR final", "Warmup", "Curva de Shift", "Shift de ruido (σ)")),
        ("Muestreo de ruido", ("Distribución del ruido", "Forma DW", "Pesos DW", "Posición (σ)", "Mezcla uniforme", "Descarte de captions", "EMA")),
        ("Guardado", ("LoRA cada", "LoRA previstos", "Copias EMA", "Checkpoint cada", "Conservar últimos")),
    )

    def __init__(self):
        super().__init__()
        self.setAccessibleName(t("Resumen"))
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setStyleSheet("QScrollArea, QScrollArea>QWidget>QWidget {background:#0E1424;}"
                           "QScrollBar:vertical {width:14px;margin-left:7px;}")
        self.values = {}
        self.groups = []
        content = box(gap=10)
        for title, names in self.sections:
            if title:
                line = row(label(t(title).upper(), "summarySection"), rule(), gap=9)
                line.layout().setStretch(1, 1)
                content.layout().addWidget(line)
            group = box(gap=4)
            self.groups.append(group)
            for name in names:
                caption = label(t(name), "subtitle")
                value = SummaryValue(t(name))
                self.values[t(name)] = value
                line = row(caption, value, gap=6)
                line.layout().setStretch(1, 1)
                group.layout().addWidget(line)
            content.layout().addWidget(group)
        content.layout().addStretch(1)
        self.setWidget(content)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        gap = max(2, min(6, (self.height() - 470) // 60))
        self.widget().layout().setSpacing(4 + gap)
        for group in self.groups:
            group.layout().setSpacing(gap)

    def display(self, c, items, run):
        def show(name, value):
            cell = self.values[t(name)]
            cell.parentWidget().setVisible(value is not None)
            if value is not None:
                cell.display(value)

        show("Modelo", "Ideogram 4.6")
        show("Dataset", pr.dataset_name(c, items) if c["data"] else "—")
        show("Ejemplos", len(items))
        show("Resolución", t("Nativa"))
        show("Duración", duration(c["steps"], c["epochs"]))
        show("Repeticiones", c["repeats"])
        show("Lote × acumulación", f"{c['batch_size']} × {c['accumulate']}")
        show("Lote efectivo", c["batch_size"] * c["accumulate"])
        show("Actualizaciones", run.steps if run else "—")
        show("Reanudar desde", t("Paso {}", run.base.steps + run.start) if run and c["resume"] else None)
        show("Épocas acumuladas", f"{run.base.epochs + 1} – {run.base.epochs + c['steps']}"
             if run and run.base.epochs and c["epochs"] else None)
        show("Pasos acumulados", f"{run.base.steps + 1} – {run.base.steps + run.steps}"
             if run and run.base.steps else None)
        show("Nueva etapa", t("Optimizador conservado" if c["keep_optimizer"] else "Optimizador nuevo")
             if c["stage_source"] else None)
        show("Semilla", c["seed"])
        show("Rango / Alfa", f"{c['rank']} / {number(c['alpha'])}")
        show("Bloques", f"{len(c['blocks'])} / 34")
        show("Proyecciones", len(c["blocks"]) * len(c["projections"]))
        show("Parámetros", f"{pr.parameters(c):,}".replace(",", " "))
        adapter = pr.ADAPTER_LABELS[c["adapter"]]
        show("Training Adapter", f"{adapter} × {number(c['strength'])}" if adapter else None)
        show("Gradient Checkpointing", t("Sí") if c["recompute"] else "No")
        show("VRAM base", f"{pr.resident(c):.2f} GiB")
        show("Optimizador", pr.OPTIMIZERS[c["optimizer"]])
        show("Tasa de aprendizaje", number(c["lr"]))
        show("Curva de LR", t(CURVE_LABELS[c["lr_curve"]]))
        show("LR final", number(c["lr_final"]) if c["lr_curve"] == "exponential" else
             f"{c['lr_end_percent']} %" if c["lr_curve"] != "constant" else None)
        show("Warmup", duration(c["warmup"], False) if c["warmup"] else None)
        show("Curva de Shift", t(SHIFT_LABELS[c["shift_curve"]]))
        shift = number(c["shift"])
        if c["shift_curve"] != "constant":
            shift += " → " + number(c["shift_stages"][-1][1] if c["shift_curve"] == "staged" else c["shift_final"])
        show("Shift de ruido (σ)", shift)
        show("Distribución del ruido", t(SAMPLERS[c["timestep_sampling"]]))
        dw = c["timestep_sampling"] == "dw_exp"
        shape = t(DW_SHAPES[c["dw_shape"]])
        if c["dw_shape"] == "peak":
            shape += " · " + number(c["dw_peak"])
        show("Forma DW", shape if dw else None)
        bell = dw and c["dw_shape"] == "bell"
        show("Pesos DW", " → ".join(number(c[k]) for k in ("dw_start", "dw_height", "dw_end")) if bell else None)
        show("Posición (σ)", number(c["dw_center"]) if bell else None)
        show("Mezcla uniforme", number(c["dw_uniform"]) + " %" if dw and not bell else None)
        show("Descarte de captions", number(c["caption_dropout"] * 100) + " %")
        show("EMA", number(c["ema_decay"]) + (" · RAM" if c["ema_cpu"] else " · GPU") if c["ema"] else t("Desactivado"))
        show("LoRA cada", duration(c["lora_every"], c["lora_by_epoch"]) if c["lora_every"] else t("Desactivado"))
        saves = len(run.lora_saves) if run else "—"
        show("LoRA previstos", t("Ninguno") if saves == 0 else saves)
        show("Copias EMA", saves if c["ema"] else None)
        forecast = self.values[t("LoRA previstos")]
        style = "color:#ffc464" if saves == 0 else ""
        if forecast.styleSheet() != style:
            forecast.setStyleSheet(style)
        show("Checkpoint cada", duration(c["save"], c["save_epochs"]) if c["save_checkpoints"] else t("Desactivado"))
        show("Conservar últimos", c["keep_checkpoints"] if c["save_checkpoints"] and c["prune_checkpoints"] else None)
