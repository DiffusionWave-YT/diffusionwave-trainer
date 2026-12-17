from PySide6.QtCore import Qt, QSize, QRect
from PySide6.QtGui import QPainter, QPainterPath, QColor, QPen
from PySide6.QtWidgets import QWidget, QFrame, QProgressBar, QSizePolicy

from trainer_app.brand import CYAN
from trainer_app.widgets import box, button, icon, label, layout, row, rule
from .i18n import t


class ResourcePanel(QFrame):
    fields = (
        ("GPU", CYAN, "Uso de la GPU"),
        ("VRAM", "#CD85FF", "Memoria de vídeo en uso"),
        ("TEMP", "#ff9458", "Temperatura de la GPU en °C"),
        ("CPU", "#75A1FF", "Uso total del procesador"),
        ("RAM", "#AA8BFF", "Memoria física en uso"),
    )

    def __init__(self, refresh):
        super().__init__()
        self.setObjectName("telemetry")
        self.setLayout(layout(margin=13, gap=9))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName(t("Recursos del sistema"))
        device_icon = label()
        device_icon.setPixmap(icon("gpu", CYAN, 20).pixmap(20, 20))
        self.device = label("", "device")
        self.device.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.refresh = button("", refresh, "refreshDevice", "refresh", t("Actualizar lectura"))
        self.refresh.setFixedSize(26, 26)
        self.refresh.setIconSize(QSize(16, 16))
        self.memory = label("", "small")
        heading = box(gap=2)
        device_row = row(device_icon, self.device, self.refresh, gap=7)
        device_row.layout().setStretch(1, 1)
        heading.layout().addWidget(device_row)
        heading.layout().addWidget(self.memory)
        self.layout().addWidget(heading)
        self.layout().addWidget(rule())
        self.meters = {}
        for name, color, hint in self.fields:
            if name == "CPU":
                self.layout().addWidget(rule())
            sensor = label(name, "sensor")
            sensor.setFixedWidth(38)
            value = label("—", "reading")
            value.setFixedWidth(45)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            bar = QProgressBar()
            bar.setTextVisible(False)
            bar.setRange(0, 100)
            bar.setAccessibleName(t(hint))
            bar.setStyleSheet("QProgressBar {min-height:5px;max-height:5px;border-radius:2px;background:#273653;}"
                              "QProgressBar::chunk {border-radius:2px;background:" + color + ";}")
            bar.setValue(0)
            line = row(sensor, bar, value, gap=6)
            line.layout().setStretch(1, 1)
            line.setToolTip(t(hint))
            self.layout().addWidget(line)
            self.meters[name] = value, bar

    def display(self, cpu, ram, gpu):
        name = gpu.name or t("GPU sin lectura")
        self.device.setText(self.device.fontMetrics().elidedText(name, Qt.ElideRight, 112))
        self.device.setToolTip(name)
        if gpu.free is not None and gpu.total:
            self.memory.setText(t("{:.1f} / {:.1f} GiB libres", gpu.free, gpu.total))
        else:
            self.memory.setText(t("Revisar nvidia-smi") if not gpu.name else "—")
        readings = (gpu.utilization, gpu.vram_percent, gpu.temperature, cpu, ram)
        for name, reading in zip(self.meters, readings, strict=True):
            value, bar = self.meters[name]
            unit = "°C" if name == "TEMP" else "%"
            text = "—" if reading is None else f"{reading:.0f}{unit}"
            value.setText(text)
            bar.setAccessibleDescription(text)
            bar.setValue(0 if reading is None else min(100, round(reading)))


class Chart(QWidget):
    def __init__(self):
        super().__init__()
        self.values = []
        self.positions = None
        self.histogram = False
        self.steps = None
        self.setMinimumHeight(156)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        muted = QColor("#AABAD8")
        font = p.font()
        font.setPixelSize(13)
        p.setFont(font)
        p.setPen(muted)
        if not self.values:
            p.drawText(self.rect(), Qt.AlignCenter, t("Sin métricas registradas"))
            p.end()
            return
        low, high = min(self.values), max(self.values)
        if self.histogram:
            low = 0
        span = high - low
        top, bottom = 12, h - 32
        left, right = 4, w - 94
        for i in range(5):
            y = top + i * (bottom - top) // 4
            p.setPen(QPen(QColor("#283756"), 1))
            p.drawLine(left, y, right, y)
            if (span and i % 2 == 0) or (not span and i == 2):
                p.setPen(muted)
                p.drawText(QRect(right + 8, y - 10, 84, 20), Qt.AlignVCenter | Qt.AlignRight,
                           f"{high - span * i / 4:.4g}" + (" %" if self.histogram else ""))
        if self.histogram:
            width = (right - left) / len(self.values)
            for i, value in enumerate(self.values):
                height = round((bottom - top) * value / high) if high else 0
                p.fillRect(left + round(i * width), bottom - height, max(1, round(width) - 1), height, QColor(CYAN))
            p.setPen(muted)
            p.drawText(left, bottom + 20, "σ 0")
            p.drawText(right - 8, bottom + 20, "1")
            p.end()
            return
        if self.steps:
            p.setPen(muted)
            start, end = self.steps
            axis = QRect(left, bottom + 5, right - left, 24)
            p.drawText(axis, Qt.AlignLeft | Qt.AlignVCenter, t("Paso {}", start))
            if start != end:
                p.drawText(axis, Qt.AlignRight | Qt.AlignVCenter, t("Paso {}", end))
        path = QPainterPath()
        for i, value in enumerate(self.values):
            fraction = self.positions[i] if self.positions is not None else i / max(1, len(self.values) - 1)
            x = left + (right - left) * fraction
            y = top + (bottom - top) * ((high - value) / span if span else 0.5)
            if i:
                path.lineTo(x, y)
            else:
                path.moveTo(x, y)
        p.setPen(QPen(QColor(CYAN), 2))
        p.drawPath(path)
        p.setBrush(QColor(CYAN))
        p.drawEllipse(path.currentPosition(), 3, 3)
        p.end()
