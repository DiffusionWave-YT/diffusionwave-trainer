import json
from pathlib import Path

from PySide6.QtCore import Qt, Slot, QProcess, QProcessEnvironment, QTimer
from PySide6.QtWidgets import (QApplication, QMainWindow, QDialog, QFileDialog,
                               QMessageBox)

from .i18n import t, language, set_language, load_language
from . import project as pr
from .telemetry import GPU, cpu_percent, memory_status, parse_gpu, system_times
from .review import Review
from .activity import decode_line, epoch_progress, is_step, training_progress
from .pages import CURVE_LABELS, SHIFT_LABELS, Pages, combo
from ..schedule import ceil_div
from trainer_app.brand import CYAN, NAME, logo
from trainer_app.presets import initial_profile
from trainer_app.widgets import STYLE as STYLE, PageScroll, box, row, label, button, rule, icon, layout
from .widgets import ResourcePanel
from .summary import SummaryPanel

NAV = [("Modelos", "folder"), ("Dataset", "data"), ("Configuración", "chip"),
       ("Caché", "save"), ("Validación", "check"), ("Salida", "image"),
       ("Gráfica", "monitor"), ("Historial", "clock"), ("Entrenar", "play")]
FLOW = (0, 1, 2, 3, 8, 6)
ERRORS = (ValueError, OSError, KeyError, TypeError, IndexError, OverflowError)


class Window(QMainWindow, Pages):
    def __init__(self, on_back=None):
        super().__init__()
        self.on_back = on_back
        load_language(pr.LOCAL)
        self.setWindowTitle(f"{NAME} · Ideogram 4.6")
        self.setWindowIcon(logo())
        self.resize(1330, 865)
        self.setMinimumSize(1030, 645)
        self.page = 0
        self.tab = {}
        self.cfg = initial_profile(pr)
        self.profile_path = pr.new_profile_path()
        self.dirty = self.validated = self.cached = False
        self.models_ok = False
        self.job = None
        self.job_checkpoints = True
        self.start_step = self.target_steps = 0
        self.lines, self.metrics = [], []
        self.job_state = "Sin procesos activos"
        self.paused = self.pending = self.stopped = False
        self.active_run, self.profile_copy = None, None
        self.gpu_name, self.gpu_total, self.gpu_free = "Consultando GPU", 0, None
        self.cpu_times = system_times()
        self.cpu_usage = self.ram_usage = None
        self.gpu = GPU(name=t("Consultando GPU"))
        self.gpu_process = None
        self.scan_task = None
        self.clear_report()
        self.build_ui()
        self.poll = QTimer(self)
        self.poll.timeout.connect(self.refresh_gpu)
        self.poll.start(2000)
        self.refresh_gpu()

    def switch_language(self, index):
        code = ("es", "en")[index]
        if language() == code:
            return
        set_language(code)
        try:
            pr.atomic(pr.LOCAL / "language.txt", code.encode())
        except OSError:
            self.message(t("No se pudo guardar el idioma."))
        self.build_ui()
        if self.page == 1 and self.issues and self.models_ok:
            self.validate_data()

    def build_ui(self):
        self.body = box("page", gap=0)
        self.setCentralWidget(self.body)
        top = self.toolbar = box("top", horizontal=True, gap=10)
        top.layout().setContentsMargins(18, 10, 18, 10)
        if self.on_back:
            top.layout().addWidget(button("", self.on_back, "mini", "left", t("Cambiar de modelo")))
        brand = label()
        brand.setPixmap(logo().pixmap(42, 42))
        self.profile_name = label("", "subtitle")
        self.brand_title = label(NAME, "brand")
        for w in (brand, self.brand_title):
            top.layout().addWidget(w)
        divider = box("divider")
        divider.setFixedSize(1, 22)
        top.layout().addWidget(divider)
        top.layout().addWidget(self.profile_name)
        top.layout().addStretch()
        self.lang = combo(["Español", "English"], int(language() == "en"), lambda i: self.switch_language(i))
        self.lang.setFixedWidth(126)
        self.lang.setAccessibleName(t("Idioma"))
        self.open_button = button(t("Abrir"), self.open_profile, symbol="folder", hint=t("Abrir perfil"))
        for w in (self.lang, self.open_button, button(t("Guardar perfil"), self.save_profile, symbol="save"),
                  button(t("Guardar como"), self.save_as)):
            top.layout().addWidget(w)
        self.body.layout().addWidget(top)
        wrap = box(horizontal=True, gap=0)
        self.body.layout().addWidget(wrap, 1)
        side = self.sidebar = box("side", gap=5)
        side.setFixedWidth(226)
        side.layout().setContentsMargins(12, 14, 12, 14)
        self.nav = [None] * len(NAV)
        self.nav_heading = label(t("Entrenamiento").upper(), "kicker")
        self.nav_heading.setIndent(12)
        side.layout().addWidget(self.nav_heading)
        for i in (*FLOW, 5, 4, 7):
            name, sym = NAV[i]
            if i == 5:
                self.tools_rule = rule()
                side.layout().addWidget(self.tools_rule)
                self.tools_heading = label(t("Herramientas").upper(), "kicker")
                self.tools_heading.setContentsMargins(12, 8, 0, 0)
                side.layout().addWidget(self.tools_heading)
            prefix = f"  {FLOW.index(i) + 1}   " if i in FLOW else "  "
            btn = button(prefix + t(name), lambda idx=i: self.go(idx), "nav", sym)
            btn.setCheckable(True)
            self.nav[i] = btn
            side.layout().addWidget(btn)
        side.layout().addStretch(1)
        self.resources = ResourcePanel(self.refresh_gpu)
        self.resources.display(self.cpu_usage, self.ram_usage, self.gpu)
        side.layout().addWidget(self.resources)
        wrap.layout().addWidget(side)
        self.center = box(gap=0)
        wrap.layout().addWidget(self.center, 1)
        right = box("summary", gap=10)
        right.setFixedWidth(292)
        right.layout().setContentsMargins(18, 23, 18, 18)
        server = button("", lambda: self.message(
            t("El ajuste completo se ejecuta mediante torchrun en el servidor de ocho B300. "
              "Este perfil está preparado para LoRA local.")), "info", "info",
            "Full Fine-Tuning · " + t("Solo en el servidor · 8 × B300"))
        server.setFixedSize(26, 26)
        right.layout().addWidget(row(label(t("Resumen"), "summaryTitle"), None,
                                     label("LoRA", "method"), server, gap=6))
        right.layout().addWidget(rule())
        self.overview = SummaryPanel()
        self.values = self.overview.values
        right.layout().addWidget(self.overview, 1)
        right.layout().addWidget(rule())
        self.state = label("", "good", True)
        self.note = label("", "subtitle", True)
        status = box(gap=5)
        status.layout().addWidget(self.state)
        status.layout().addWidget(self.note)
        right.layout().addWidget(status)
        self.primary = button("", self.advance, "primary")
        right.layout().addWidget(self.primary)
        wrap.layout().addWidget(right)
        self.fit_sidebar()
        self.go(self.page)

    def fit_toolbar(self):
        name = self.profile_path.stem
        limit = min(380, max(65, self.width() - 948))
        text = self.profile_name.fontMetrics().elidedText(name, Qt.ElideMiddle, limit)
        self.profile_name.setText(text + ("  •" if self.dirty else ""))
        try:
            self.profile_name.setToolTip(pr.relative(self.profile_path))
        except ValueError:
            self.profile_name.setToolTip(self.profile_path.name)

    def fit_sidebar(self):
        compact = self.height() < 730
        self.nav_heading.setVisible(not compact)
        self.tools_heading.setVisible(not compact)
        self.tools_rule.setVisible(compact)
        if compact:
            gap, panel_gap, button_height = 3, 6, 34
        elif self.height() < 795:
            gap, panel_gap, button_height = 4, 7, 37
        else:
            gap, panel_gap, button_height = 5, 9, min(46, (self.height() - 425) // len(self.nav))
        self.sidebar.layout().setSpacing(gap)
        self.resources.layout().setSpacing(panel_gap)
        for btn in self.nav:
            btn.setFixedHeight(button_height)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "resources"):
            self.fit_toolbar()
            self.fit_sidebar()

    def message(self, text):
        QMessageBox.information(self, NAME, text)

    def confirm(self, title, prompt, action):
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.setLayout(layout(margin=20, gap=16))
        dlg.layout().addWidget(label(title, "summaryTitle"))
        content = box("page", gap=12)
        content.layout().setContentsMargins(0, 0, 12, 0)
        for block in prompt.split("\n\n"):
            text = label(block, "caption", True)
            text.setTextInteractionFlags(Qt.TextSelectableByMouse)
            content.layout().addWidget(text)
        content.layout().addStretch()
        dlg.layout().addWidget(PageScroll(content), 1)
        cancel = button(t("Cancelar"), dlg.reject)
        cancel.setDefault(True)
        accept = button(action, dlg.accept, "primary")
        accept.setAutoDefault(False)
        dlg.layout().addWidget(row(None, cancel, accept))
        width = 640 if len(prompt) > 240 else 500
        height = content.layout().heightForWidth(width - 64) + 136
        dlg.resize(width, min(self.height() - 70, max(172, height)))
        cancel.setFocus()
        accepted = dlg.exec() == QDialog.Accepted
        dlg.deleteLater()
        return accepted

    def clear_report(self):
        self.validated = self.configured = self.cached = False
        self.items, self.issues, self.groups, self.checked = [], [], {}, 0

    def resolution_text(self):
        return t("Nativa")

    def bucket_summary(self):
        if not self.groups:
            return self.resolution_text()
        peak = max(map(pr.tokens, self.groups))
        if len(self.groups) == 1:
            return t("1 bucket · hasta {} tokens de imagen", peak)
        return t("{} buckets · hasta {} tokens de imagen", len(self.groups), peak)

    def resolution_review(self):
        return "\n".join([t("Resolución nativa estricta"), self.bucket_summary(),
                          t("La VRAM base excluye las activaciones. Las resoluciones grandes pueden superar la memoria disponible.")])

    def accessible(self, i):
        if self.scan_task:
            return False
        if self.job:
            return i == (3 if self.job == "cache" else 6)
        if i == 1:
            return self.models_ok
        if i == 3:
            return self.validated and self.configured
        if i in (2, 5):
            return self.validated
        if i == 8:
            return self.validated and self.cached
        return True

    def update_navigation(self):
        for i, btn in enumerate(self.nav):
            enabled = self.accessible(i)
            btn.setEnabled(enabled)
            if enabled:
                hint = ""
            elif self.job or self.scan_task:
                hint = t("Espera a que termine el proceso actual.")
            elif not self.models_ok:
                hint = t("Comprueba primero los modelos.")
            elif not self.validated:
                hint = t("Revisa el dataset y corrige las incidencias.")
            elif not self.configured:
                hint = t("Completa la configuración del entrenamiento.")
            else:
                hint = t("Prepara la caché para continuar.")
            btn.setToolTip(hint)

    def job_text(self):
        if self.job_state == "Paso {} de {}":
            return t(self.job_state, self.metrics[-1]["step"], self.metrics[-1].get("step_base", 0) + self.target_steps)
        return t(self.job_state)

    def go(self, i):
        if not self.accessible(i):
            return
        self.page = i
        self.plan_note = None
        self.lr_preview = None
        for idx, b in enumerate(self.nav):
            b.setChecked(i == idx)
            b.setIcon(icon(NAV[idx][1], CYAN if idx == i else "#BDCCE8"))
        body = self.center.layout()
        if body.count():
            old = body.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        column = box("content", gap=14)
        column.layout().setContentsMargins(22, 19, 22, 22)
        add = column.layout().addWidget
        title = {1: "Datos de entrenamiento", 3: "Memoria y caché", 6: "Gráfica de entrenamiento",
                 8: "Entrenamiento LoRA"}.get(i, NAV[i][0])
        add(label(t(title), "title"))
        try:
            (self.project_page, self.data_page, self.training_page, self.memory_page,
             self.validation_page, self.output_page, self.monitor_page, self.history_page, self.run_page)[i](add)
        except ERRORS as err:
            add(label(str(err), "warn", True))
            add(button(t("Revisar proyecto"), lambda: self.go(0)))
        if not any(column.layout().stretch(n) for n in range(column.layout().count())):
            column.layout().addStretch()
        body.addWidget(PageScroll(column))
        self.summary()

    def schedule_text(self, run):
        if run.steps <= run.start:
            return t("La duración debe superar el paso guardado ({}).", run.start)
        lines = [t("Imágenes por época {} · Total {} · Checkpoints {}",
                   run.epoch_size, run.total, run.checkpoints)]
        if run.split:
            lines.append(t("Actualizaciones por época {} · Último lote {} imágenes",
                           ceil_div(run.epoch_size, run.batch), (run.epoch_size - 1) % run.batch + 1))
        else:
            lines.append(t("La acumulación puede continuar en la época siguiente."))
        if run.lora_every:
            if run.lora_saves:
                if run.lora_by_epoch:
                    unit = t("Época") if run.lora_every == 1 else t("Épocas")
                else:
                    unit = t("Paso") if run.lora_every == 1 else t("Pasos")
                lines.append(t("LoRA programados · {} · Intervalo · {} {}", len(run.lora_saves),
                               run.lora_every, unit.lower()))
            else:
                warning = ("El plan termina antes del próximo LoRA (época {})." if run.lora_by_epoch else
                           "El plan termina antes del próximo LoRA (paso {}).")
                lines.append(t(warning, run.lora_saves.start))
        return "\n".join(lines)

    def optimization_text(self, c):
        desc = t("{} · LR {:g} · {} · Warmup {} · Shift {:g}", pr.OPTIMIZERS[c["optimizer"]],
                 c["lr"], t(CURVE_LABELS[c["lr_curve"]]), c["warmup"], c["shift"])
        if c["lr_curve"] == "exponential":
            desc += " · " + t("LR final") + f" {c['lr_final']:g}"
        elif c["lr_curve"] != "constant":
            desc += " · " + t("LR final (%)") + f" {c['lr_end_percent']}"
        if c["shift_curve"] != "constant":
            final = c["shift_stages"][-1][1] if c["shift_curve"] == "staged" else c["shift_final"]
            desc += "\n" + t("Curva de Shift") + " · " + t(SHIFT_LABELS[c["shift_curve"]]) + f" · {c['shift']:g} → {final:g}"
        return desc

    def summary(self):
        c = self.cfg
        count = len(self.items)
        self.fit_toolbar()
        path = None
        try:
            run = pr.run_schedule(c, count)
            steps, total = run.steps, run.total
            note = self.schedule_text(run)
            if self.plan_note is not None and run.lora_saves:
                output = pr.lora_output(c, self.items)
                path = output.file(run.lora_saves.start)
                tooltip = pr.relative(path)
                if c["ema"]:
                    tooltip += "\n" + pr.relative(output.averaged().file(run.lora_saves.start))
        except ERRORS as err:
            run = None
            steps, total = "—", "—"
            note = str(err) if count else t("No hay ejemplos válidos en la selección.")
        if self.plan_note is not None:
            self.plan_note.setText(note)
            if path is not None:
                self.lora_preview.setText(path.name)
                self.lora_preview.setToolTip(tooltip)
                self.lora_preview.setCursorPosition(0)
            else:
                self.lora_preview.setText(t("Sin guardados previstos"))
                self.lora_preview.setToolTip(note)
        if self.lr_preview is not None:
            self.update_lr_preview(steps, run.base.steps if run else 0)
        self.overview.display(c, self.items, run)
        self.update_navigation()
        self.open_button.setEnabled(not self.job)
        if self.scan_task:
            status, note, title = t("Revisando archivos"), t("La revisión se ejecuta en segundo plano."), t("Cancelar")
        elif self.job == "cache":
            status, note, title = t("Preparando caché"), self.bucket_summary(), t("En curso")
        elif self.job:
            status, note, title = t("En curso"), self.cfg["name"], t("En curso")
        elif self.page == 0 or not self.models_ok:
            status, note, title = t("Modelos"), t("Comprueba las rutas y los pesos originales."), t("Comprobar modelos")
        elif not self.validated:
            status = t("Incidencias · {}", len(self.issues)) if self.issues else t("Datos por validar")
            note, title = t("La caché y el entrenamiento requieren una revisión sin incidencias."), t("Revisar dataset")
        elif self.page == 1:
            status, note, title = t("Datos validados"), self.bucket_summary(), t("Configurar entrenamiento")
        elif self.page in (2, 5):
            status, note, title = t("Configuración"), self.bucket_summary(), t("Continuar a caché")
        elif not self.cached:
            status, note, title = t("Datos validados"), self.bucket_summary(), t("Preparar caché")
        elif self.page != 8:
            status, note, title = t("Caché disponible"), self.bucket_summary(), t("Ir a entrenamiento")
        else:
            status, note, title = t("Caché disponible"), t("{} imágenes procesadas al completar el plan. Se requiere confirmación.", total), t("Revisar ejecución")
        self.state.setText(status)
        self.state.setStyleSheet("color:#ffc464" if self.issues and not self.scan_task and self.page == 1 else "")
        self.note.setText(note)
        self.primary.setText(title)
        self.primary.setEnabled(not self.job)
        self.primary.setVisible(not self.job)

    def hardware(self):
        if self.gpu_free is None:
            return t("No hay lectura de memoria disponible.")
        return t("{}   ·   {:.2f} GiB libres de {:.2f} GiB", self.gpu_name, self.gpu_free, self.gpu_total)

    def refresh_gpu(self):
        times = system_times()
        usage = cpu_percent(self.cpu_times, times)
        if usage is not None or times is None:
            self.cpu_usage = usage
        self.cpu_times = times
        ram = memory_status()
        self.ram_usage = 100 * (ram.total - ram.available) / ram.total if ram else None
        self.resources.display(self.cpu_usage, self.ram_usage, self.gpu)
        if self.gpu_process is not None:
            return
        proc = self.gpu_process = QProcess(self)
        timeout = QTimer(proc)
        timeout.setSingleShot(True)
        timeout.timeout.connect(proc.kill)
        def finished(*_):
            if self.gpu_process is not proc:
                return
            timeout.stop()
            self.gpu = parse_gpu(bytes(proc.readAllStandardOutput()).decode("utf-8", "replace"))
            self.gpu_name = self.gpu.name or "GPU sin lectura"
            self.gpu_total, self.gpu_free = self.gpu.total or 0, self.gpu.free
            self.resources.display(self.cpu_usage, self.ram_usage, self.gpu)
            if self.page == 3 and self.job != "cache" and not self.scan_task and hasattr(self, "ram_text"):
                self.ram_text.setText(pr.resources())
                if self.gpu_total:
                    self.budget_bar.setValue(min(1000, round(pr.resident(self.cfg) * 1000 / self.gpu_total)))
            self.gpu_process = None
            proc.deleteLater()
        proc.finished.connect(finished)
        proc.errorOccurred.connect(finished)
        timeout.start(5000)
        proc.start("nvidia-smi", [
            "--query-gpu=name,memory.total,memory.free,memory.used,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits"])

    def apply_config(self, cfg):
        self.cfg = cfg
        self.validated = self.cached = self.dirty = False
        self.models_ok = False
        self.clear_report()
        self.go(0)

    def reset_profile(self):
        if self.confirm(t("Restaurar perfil"), t("Se perderán los cambios sin guardar."), t("Restaurar")):
            self.profile_path = pr.new_profile_path()
            self.apply_config(initial_profile(pr))

    def open_profile(self):
        if self.job:
            return self.go(6)
        try:
            pr.PROFILES.mkdir(parents=True, exist_ok=True)
            name = QFileDialog.getOpenFileName(self, t("Abrir perfil"), str(pr.PROFILES),
                                               t("Perfil TOML (*.toml)"))[0]
            if not name:
                return
            path = Path(name)
            cfg = pr.read(path)
            self.profile_path = path if path.is_relative_to(pr.PROFILES) else pr.new_profile_path(path.stem)
            self.apply_config(cfg)
        except ERRORS as e:
            self.message(str(e))

    def save_as(self):
        try:
            pr.PROFILES.mkdir(parents=True, exist_ok=True)
            name = QFileDialog.getSaveFileName(self, t("Guardar perfil"), str(pr.new_profile_path("perfil")),
                                               t("Perfil TOML (*.toml)"))[0]
            if name:
                self.save_profile(Path(name))
        except ERRORS as e:
            self.message(str(e))

    def save_profile(self, destination=None):
        try:
            path = destination or self.profile_path
            if not path.resolve().is_relative_to(pr.PROFILES.resolve()):
                self.message(t("Guarda los perfiles de Ideogram 4.6 en {}.", pr.relative(pr.PROFILES)))
                return
            pr.save(path, self.cfg)
            self.profile_path = path
            self.dirty = False
            self.summary()
            self.state.setText(t("Perfil guardado"))
            self.note.setText(self.profile_path.name)
        except ERRORS as e:
            self.message(str(e))

    def validate_data(self):
        self.start_scan("data")

    def copy_issues(self):
        QApplication.clipboard().setText("\n".join(self.issues))

    def start_scan(self, action, cfg=None):
        if self.job or self.scan_task or not self.models_ok:
            return
        if action != "data" and not self.validated:
            return
        task = self.scan_task = Review(self, action, cfg or self.cfg, self.items)
        self.center.setEnabled(False)
        self.toolbar.setEnabled(False)
        if self.page == 1 and hasattr(self, "scan_progress"):
            self.scan_progress.setRange(0, 0)
            self.scan_progress.show()
            task.progress.connect(self.show_progress, Qt.QueuedConnection)
        task.finished.connect(self.scan_finished, Qt.QueuedConnection)
        self.summary()
        task.start()

    @Slot(int, int)
    def show_progress(self, done, total):
        if self.scan_task and self.page == 1:
            self.scan_progress.setRange(0, max(1, total))
            self.scan_progress.setValue(done)

    @Slot()
    def scan_finished(self):
        task, self.scan_task = self.scan_task, None
        task.deleteLater()
        self.center.setEnabled(True)
        self.toolbar.setEnabled(True)
        if task.cancelled:
            self.clear_report()
            self.go(1)
            return
        if task.report is None or task.report.issues:
            self.clear_report()
            self.issues = task.report.issues if task.report else [task.error or t("Revisar dataset")]
            self.go(1)
            return
        self.items, self.issues = task.report.items, []
        self.groups, self.checked = task.report.groups, task.report.checked
        self.validated, self.cached = True, task.cached
        if task.error:
            self.go(3 if task.action == "train" else self.page)
            self.message(task.error)
        elif task.action == "data":
            self.configured = False
            self.go(1)
        elif task.action == "train":
            self.start_training(task.cfg)
        elif task.command:
            self.launch("cache", task.command)
        else:
            self.configured = True
            self.go(3)
            if task.action == "verify_cache" and not self.cached:
                self.message(t("Caché pendiente de revisión"))

    def advance(self):
        if self.scan_task:
            self.scan_task.cancelled = True
            self.scan_task.requestInterruption()
        elif self.job:
            return
        elif self.page == 0 or not self.models_ok:
            try:
                pr.validate_models(self.cfg)
                self.models_ok = True
                self.go(1)
            except ERRORS as err:
                self.models_ok = False
                self.clear_report()
                self.go(0)
                self.message(str(err))
        elif not self.validated:
            if self.page != 1:
                self.go(1)
            else:
                self.validate_data()
        elif self.page == 1:
            self.go(2)
        elif self.page in (2, 5):
            self.tab["memory"] = 0
            self.start_scan("settings")
        elif not self.cached:
            if self.page == 3:
                self.prepare()
            else:
                self.go(3)
        elif self.page != 8:
            self.go(8)
        else:
            self.review()

    def inspect(self):
        self.launch("inspect", [pr.ENGINE, "-u", "-m", "ideogram46_trainer.cli",
                               "inspect", "--weights", pr.relative(Path(self.cfg["models"]) / self.cfg["dit_file"])])

    def prepare(self):
        if self.job or self.scan_task or not self.validated or not self.configured or self.page != 3:
            return
        if self.cached:
            self.message(t("La caché ya está disponible para esta selección."))
            return
        prompt = t("{} ejemplos · {}\nEl entrenador ejecutará Qwen y el VAE por separado.\nEl entrenamiento se inicia en una acción posterior.",
                   len(self.items), self.resolution_text())
        if not self.confirm(t("Preparar caché"), prompt + "\n\n" + self.resolution_review(), t("Preparar caché")):
            return
        self.start_scan("prepare")

    def review(self):
        if self.job or self.scan_task or not self.validated or not self.cached or self.page != 8:
            return
        c = self.cfg.copy()
        try:
            run = pr.validate_settings(c, len(self.items))
            start, steps, total = run.start, run.steps, run.total
            if self.gpu_free is not None and self.gpu_free < pr.resident(c):
                self.refresh_gpu()
                self.message(t("{}\nSolo los tensores persistentes necesitan {:.2f} GiB. Libera VRAM antes de iniciar.", self.hardware(), pr.resident(c)))
                return
            ident = pr.run_id(c)
            title = t("Entrenamiento LoRA")
            resume = t("\nReanudar en el paso {}", run.base.steps + start) if start else ""
            if c["stage_source"]:
                resume = "\n" + t("Nueva etapa") + " · " + c["stage_source"] + "\n" + t(
                    "Optimizador conservado" if c["keep_optimizer"] else "Optimizador nuevo")
            desc = t("{} · {}\n\n{}\nBase estimada {:.2f} GiB más activaciones y temporales.\n\n"
                     "{} ejemplos · {} · {} imágenes en total\nRango {} · Alfa {:g} · Tasa {:g}\n"
                     "Semilla {}\nAdaptador · {}\n{} actualizaciones pendientes{}\n\n"
                     "Esta acción inicia el entrenamiento. El historial se guardará en runs.",
                     title, ident, self.hardware(), pr.resident(c), len(self.items), self.resolution_text(),
                     total, c["rank"], c["alpha"], c["lr"], c["seed"],
                     pr.adapter_name(c) or t("Desactivado"), steps - start, resume)
            unit = t("Épocas") if c["epochs"] else t("Actualizaciones")
            save_unit = t("Épocas") if c["save_epochs"] else t("Actualizaciones")
            desc += "\n\n" + t("Lote por GPU {} · Acumulación {} · Lote efectivo {}",
                               c["batch_size"], c["accumulate"], run.batch)
            if run.save_checkpoints:
                desc += "\n" + t("Duración · {} {} · Checkpoint cada {} {}", c["steps"], unit.lower(),
                                   c["save"], save_unit.lower())
                if c["prune_checkpoints"]:
                    desc += "\n" + t("Eliminación automática · Solo se conservan los últimos {} de esta ejecución.",
                                       c["keep_checkpoints"])
            else:
                desc += "\n" + t("Duración · {} {} · Sin checkpoints de reanudación", c["steps"], unit.lower())
            desc += "\n" + self.schedule_text(run) + "\n\n" + self.resolution_review()
            desc += "\n\n" + self.optimization_text(c)
            if run.lora_saves:
                output = pr.lora_output(c, self.items)
                conflict = output.conflict(run.lora_saves, include_ema=c["ema"])
                if conflict:
                    raise ValueError(t("Ya existe {}. Mueve los LoRA anteriores antes de entrenar.", pr.relative(conflict)))
                desc += "\n\n" + t("Salida LoRA · {}", pr.relative(output.file(run.lora_saves.start)))
                if c["ema"]:
                    desc += "\n" + t("Copias EMA") + " · " + pr.relative(output.averaged().folder)
            if c["stage_final"]:
                desc += "\n\n" + t("Preparar validación al finalizar")
                if run.save_checkpoints and c["stage_every_save"]:
                    desc += "\n" + t("También en cada checkpoint programado")
            if not self.confirm(title, desc, t("Iniciar entrenamiento")):
                return
            if self.gpu_free is not None and self.gpu_free < pr.resident(c):
                self.message(t("La VRAM disponible cambió durante la revisión. Revisa los recursos."))
                return
            self.pending_ident = ident
            self.start_scan("train", c)
        except ERRORS as e:
            self.message(str(e))

    def start_training(self, c):
        try:
            self.summary()
            if not self.validated or not self.cached or self.job:
                return
            if self.gpu_free is not None and self.gpu_free < pr.resident(c):
                self.message(t("La VRAM disponible cambió durante la revisión. Revisa los recursos."))
                return
            ident = self.pending_ident
            directory = pr.LOCAL / "jobs" / ident
            control = directory / "control"
            command = pr.train_command(c, self.items, ident, control)
            plan = pr.run_schedule(c, len(self.items))
            pr.save(directory / "profile.toml", c)
            self.profile_copy = directory / "profile.toml"
            self.active_run = pr.RUNS / ident
            self.control_file = control
            self.target_steps, self.start_step = plan.steps, plan.start
            self.job_checkpoints = c["save_checkpoints"]
            self.launch("train", command)
        except ERRORS as e:
            self.message(str(e))

    def verify(self):
        try:
            candidate = self.candidates[self.candidate.currentIndex()]
            cmd = pr.verify_command(self.cfg, candidate)
            if self.confirm(t("Verificar y publicar"), t("{}\n\nSe verificará el LoRA con el DiT local. Si supera las comprobaciones se copiará el candidato a exports.", pr.relative(candidate)),
                            t("Verificar y publicar")):
                self.launch("verify", cmd)
        except ERRORS as err:
            self.message(t("Revisa el candidato y ambas tolerancias.\n") + str(err))

    def launch(self, kind, cmd):
        if self.job or self.scan_task:
            return
        if kind in ("cache", "train") and not (self.models_ok and self.validated and self.configured):
            return
        if kind == "train" and not self.cached:
            return
        self.job = kind
        self.job_state = {"cache": "Preparando caché", "inspect": "Inspección de pesos",
                          "train": "Entrenando LoRA", "verify": "Verificando exportación local"}[kind]
        self.paused = self.pending = self.stopped = False
        self.lines, self.metrics = [], []
        self.remaining = ""
        self.go(3 if kind == "cache" else 6)
        process = self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONPATH", "src")
        env.insert("PYTHONUTF8", "1")
        env.insert("PYTHONDONTWRITEBYTECODE", "1")
        process.setProcessEnvironment(env)
        process.setWorkingDirectory(str(pr.ROOT))
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(self.read_output)
        process.finished.connect(self.finish)
        process.errorOccurred.connect(self.process_error)
        process.start(cmd[0], cmd[1:])

    def process_error(self, error):
        if error == QProcess.FailedToStart and self.job:
            self.record(self.proc.errorString())
            self.finish(-1)

    def read_output(self):
        if not self.job:
            return
        text = self.remaining + bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        *lines, self.remaining = text.replace("\r", "\n").split("\n")
        for line in lines:
            if line.strip():
                self.record(line)

    def record(self, line):
        self.lines.append(line)
        self.lines = self.lines[-1000:]
        data = decode_line(line)
        if self.page == 6 or self.job == "cache":
            self.log.append_entry(data)
        if self.job == "train":
            if line in ("PAUSED", "PAUSED_MEMORY"):
                self.paused, self.pending = True, False
                self.job_state = "En pausa · checkpoint guardado" if line == "PAUSED" else "En pausa · solo en memoria"
            if line in ("STOPPED", "STOPPED_WITHOUT_CHECKPOINT"):
                self.stopped = True
            if line.startswith("Checkpoint guardado"):
                self.pending = False
            if is_step(data):
                self.metrics.append(data)
                self.job_state = "Paso {} de {}"
                self.copy_profile()
        if self.page == 6:
            self.update_monitor()

    def copy_profile(self):
        if self.active_run and self.active_run.is_dir():
            target = self.active_run / "profile.toml"
            if not target.exists():
                try:
                    pr.atomic(target, self.profile_copy.read_bytes())
                except OSError as err:
                    self.log.append_entry(str(err))

    def finish(self, code, status=QProcess.NormalExit):
        if not self.job:
            return
        self.read_output()
        if self.remaining.strip():
            self.record(self.remaining)
        kind, self.job = self.job, None
        for b in self.nav:
            b.setEnabled(True)
        self.proc.deleteLater()
        if kind == "train":
            self.copy_profile()
        if code or status != QProcess.NormalExit:
            self.job_state = "Error · revisa el registro"
            if kind == "cache":
                self.cached = False
                self.go(6)
        elif kind == "cache":
            self.cfg["refresh"] = 0
            self.job_state = "Caché preparada"
            self.start_scan("verify_cache")
        elif kind == "train":
            self.job_state = "Entrenamiento finalizado"
            if self.stopped:
                self.job_state = "Detenido con checkpoint" if self.job_checkpoints else "Detenido sin checkpoint"
        elif kind == "verify":
            self.job_state = "Verificado y publicado"
        else:
            self.job_state = "Inspección completada"
        self.paused = self.pending = False
        self.update_monitor()
        self.summary()
        self.refresh_gpu()

    def control(self, cmd):
        if self.job != "train" or self.pending:
            return
        if self.paused and cmd == "pause":
            cmd = "continue"
        if cmd == "save" and not self.job_checkpoints:
            return
        if cmd == "stop":
            message = (t("Se conservará el último paso completo.") if self.job_checkpoints else
                       t("No podrás reanudar desde este paso. Se conservarán los LoRA ya guardados y el historial."))
            if not self.confirm(t("Detener"), message, t("Detener y guardar") if self.job_checkpoints else t("Detener")):
                return
        try:
            pr.atomic(self.control_file, cmd.encode())
            self.pending = cmd != "continue"
            if cmd == "continue":
                self.paused = False
                self.job_state = "Reanudando"
            self.update_monitor()
        except OSError as e:
            self.message(str(e))

    def update_monitor(self):
        if self.page != 6:
            return
        self.jobtitle.setText(self.job_text() if not self.pending else t("Acción pendiente al cerrar el paso"))
        for idx, btn in enumerate(self.action_buttons):
            btn.setEnabled(self.job == "train" and not self.pending and (not self.paused or idx != 0))
        self.action_buttons[0].setVisible(self.job_checkpoints)
        self.action_buttons[2].setText(t("Detener y guardar") if self.job_checkpoints else t("Detener"))
        self.action_buttons[1].setText(t("Continuar") if self.paused else t("Pausar"))
        if self.action_buttons[1].property("paused") != self.paused:
            self.action_buttons[1].setIcon(icon("play" if self.paused else "pause"))
            self.action_buttons[1].setProperty("paused", self.paused)
        self.history_button.setEnabled(not self.job)
        self.stats.setVisible(bool(self.metrics))
        self.progress.setVisible(bool(self.metrics or self.job))
        self.controls.setVisible(self.job == "train")
        if self.metrics:
            last = self.metrics[-1]
            self.progress.setRange(0, 10000)
            local_step = last["step"] - last.get("step_base", 0)
            self.progress.setValue(10000 * local_step // max(1, self.target_steps, local_step))
            speed = (last.get("batch", 1) / last["seconds"]) if last.get("seconds", 0) > 0 else None
            readings = (f"{last['loss']:.5g}", f"{last['lr']:.4g}" if "lr" in last else "—",
                        f"{last['shift']:.5g}" if "shift" in last else "—",
                        f"{last['grad_norm']:.4g}", f"{speed:.2f}" if speed is not None else "—",
                        f"{last['vram']:.2f} GiB" if "vram" in last else "—")
            for value, text in zip(self.stat_values, readings, strict=True):
                value.setText(text)
            step = "" if self.job_state == "Paso {} de {}" and not self.pending else t("Paso {}", last["step"])
            status = training_progress(self.metrics, local_step, self.target_steps,
                                       self.job == "train" and not self.paused and not self.stopped)
            self.meter.setText("   ·   ".join(filter(None, (step, epoch_progress(last), status))))
            self.meter.setVisible(bool(self.meter.text()))
        elif self.job == "train":
            self.progress.setRange(0, self.target_steps)
            self.progress.setValue(self.start_step)
            self.meter.setText(training_progress([], self.start_step, self.target_steps, True))
            self.meter.show()
        else:
            self.progress.setRange(0, 0 if self.job else 1)
            self.progress.setValue(0)
            self.meter.clear()
            self.meter.hide()
        metric = ("loss", "lr", "shift")[self.tab.get("metric", 0)]
        points = [m for m in self.metrics[-2000:] if metric in m]
        self.chart.setAccessibleName(t({"loss": "Pérdida", "lr": "Tasa de aprendizaje", "shift": "Shift"}[metric]))
        self.chart.setAccessibleDescription(self.meter.text() if self.metrics else t("Sin métricas registradas"))
        self.chart.values = [m[metric] for m in points]
        self.chart.steps = (points[0]["step"], points[-1]["step"]) if points else None
        self.chart.update()

    def view_metrics(self, path):
        try:
            rows = (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            self.metrics = [json.loads(line) for line in rows if line.strip()]
            self.target_steps = json.loads((path / "config.json").read_text())["steps"]
            self.lines = rows[-500:]
            self.job_state = path.name
            self.go(6)
        except ERRORS as e:
            self.message(str(e))

    def closeEvent(self, event):
        if self.scan_task:
            self.scan_task.cancelled = True
            self.scan_task.requestInterruption()
            event.ignore()
            return
        if self.job:
            self.message(t("Hay un proceso en curso. Espera a que termine antes de cerrar."))
            event.ignore()
            return
        if self.dirty and not self.confirm(t("Cambios sin guardar"), t("¿Cerrar sin guardar el perfil?"), t("Cerrar")):
            event.ignore()
            return
        self.poll.stop()
        if self.gpu_process is not None:
            proc, self.gpu_process = self.gpu_process, None
            proc.kill()
            proc.waitForFinished(500)
        event.accept()


def main():
    from trainer_app.launcher import main as launch
    launch()


if __name__ == "__main__":
    main()
