import json
import math
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl, QStringListModel
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QDialog, QFileDialog, QGridLayout,
                               QLineEdit, QListView, QListWidget, QProgressBar, QSizePolicy)

from .activity import ActivityLog, epoch_progress
from .i18n import t, language
from . import project as pr
from ..optimization import CURVES, DW_LIMITS, DW_SHAPES, OPTIMIZERS, SAMPLERS, SHIFT_CURVES, lr_preview, noise_distribution
from trainer_app.widgets import ComboBox, SpinBox, box, row, label, button, field, rule, Panels, layout, panel
from .widgets import Chart

CURVE_LABELS = {"constant": "Constante", "linear": "Lineal", "cosine": "Coseno",
                "quadratic": "Cuadrática", "exponential": "Exponencial"}
SHIFT_LABELS = {"constant": "Constante", "linear": "Lineal", "cosine": "Coseno",
                "exponential": "Exponencial", "staged": "Por etapas"}


def combo(options, idx, call):
    obj = ComboBox()
    obj.addItems(options)
    obj.setCurrentIndex(idx)
    obj.currentIndexChanged.connect(call)
    obj.setMinimumWidth(50)
    obj.setToolTip(obj.currentText())
    obj.currentTextChanged.connect(obj.setToolTip)
    obj.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return obj


def check(text, state, call):
    obj = QCheckBox(text)
    obj.setChecked(state)
    obj.toggled.connect(call)
    return obj


def open_folder(path):
    path = pr.local_path(path)
    path.mkdir(parents=True, exist_ok=True)
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


class Pages:
    def bind(self, key, value):
        self.cfg[key] = value
        self.dirty = True
        if key == "models" or key in pr.FILE_DEFAULTS:
            self.models_ok = False
            self.clear_report()
        elif key in ("data", "include"):
            self.clear_report()
        elif key in ("cache", "refresh", "caption_dropout"):
            self.cached = False
            if key == "caption_dropout":
                self.configured = False
        self.summary()

    def edit(self, key, numeric=False):
        value = self.cfg[key]
        e = QLineEdit((f"{value:.10f}".rstrip("0").rstrip(".") if value >= 1e-8 else
                       str(value)).replace(".", "," if language() == "es" else ".") if numeric else str(value))
        e.setCursorPosition(0)
        e.setObjectName(key)
        if not numeric:
            e.setToolTip(e.text())
            e.textChanged.connect(e.setToolTip)
        e.setMinimumWidth(40)
        def apply():
            try:
                val = e.text().strip()
                if numeric:
                    val = float(val.replace(",", "."))
                    if key in DW_LIMITS:
                        try:
                            pr.dw_settings(dict(self.cfg, **{key: val}))
                        except ValueError as exc:
                            e.setText(str(self.cfg[key]).replace(".", "," if language() == "es" else "."))
                            self.message(t(str(exc)))
                            return
                    zero_allowed = key in DW_LIMITS or key in ("decay", "beta1", "beta2", "logit_mean", "caption_dropout")
                    if (not math.isfinite(val) or (val < 0 and key != "logit_mean") or (not zero_allowed and val == 0)
                            or (key == "caption_dropout" and val > 1)
                            or (key in ("beta1", "beta2", "ema_decay") and val >= 1)):
                        raise ValueError()
                if key in pr.PATH_FIELDS:
                    val = pr.path_setting(key, val)
                    e.setText(val)
                if val != self.cfg[key]:
                    if key == "data":
                        self.cfg["include"] = []
                    self.bind(key, val)
            except ValueError as exc:
                if key in pr.PATH_FIELDS:
                    e.setText(self.cfg[key])
                    self.message(str(exc))
                    return
                e.setText(str(self.cfg[key]).replace(".", "," if language() == "es" else "."))
                self.message(t("Revisa el número introducido. Se ha restaurado el valor anterior."))
        e.editingFinished.connect(apply)
        return e

    def spin(self, key, lo=1, hi=10_000_000):
        obj = SpinBox()
        obj.setObjectName(key)
        obj.setRange(lo, hi)
        obj.setButtonSymbols(SpinBox.PlusMinus)
        obj.setValue(self.cfg[key])
        obj.setKeyboardTracking(False)
        obj.valueChanged.connect(lambda n: self.bind(key, n))
        return obj

    def browse(self, key):
        def select():
            origin = str(pr.local_path(self.cfg[key]))
            path = QFileDialog.getExistingDirectory(self, t("Seleccionar carpeta"), origin)
            if path:
                try:
                    path = pr.path_setting(key, path)
                except ValueError as exc:
                    self.message(str(exc))
                    return
                if key == "data":
                    self.cfg["include"] = []
                self.bind(key, path)
                self.go(self.page)
        return button("", select, "mini", "folder", t("Seleccionar carpeta"))

    def path(self, name, key):
        line = row(self.edit(key), self.browse(key), gap=6)
        line.setObjectName("path")
        return field(name, line)

    def section(self, heading, *widgets):
        return panel(label(heading, "h2"), *widgets)

    def tabs(self, name, names, pages):
        wrapper = box(gap=14)
        nav = box("tabs", horizontal=True, gap=4, margin=4)
        wrapper.layout().addWidget(nav)
        group = QButtonGroup(wrapper)
        group.setExclusive(True)
        index = self.tab.get(name, 0)

        def select(n):
            self.tab[name] = n
            for i, page in enumerate(pages):
                page.setVisible(i == n)

        for i, (title, page) in enumerate(zip(names, pages, strict=True)):
            b = button(title, kind="tab")
            b.setCheckable(True)
            group.addButton(b, i)
            nav.layout().addWidget(b, 1)
            wrapper.layout().addWidget(page)
        group.idClicked.connect(select)
        group.button(index).setChecked(True)
        select(index)
        return wrapper

    def stage_controls(self):
        source = self.cfg["stage_source"]
        yield label(source, "subtitle", True)
        yield label(t("Revisa el dataset. Indica solo la duración adicional. La numeración continúa desde el origen."), "subtitle", True)
        if source.lower().endswith(".safetensors"):
            yield label(t("El LoRA solo contiene pesos. Revisa el adaptador de entrenamiento antes de continuar."), "subtitle", True)
        else:
            yield check(t("Conservar estado del optimizador"), self.cfg["keep_optimizer"],
                        lambda state: self.bind("keep_optimizer", state))
            yield label(t("La casilla conserva los momentos y los pasos internos del optimizador. La curva de LR comienza de nuevo."), "subtitle", True)

    def stage_from_file(self):
        folder = pr.OUTPUT / pr.MODEL_ID
        name = QFileDialog.getOpenFileName(self, t("Nueva etapa desde LoRA"), str(folder if folder.is_dir() else pr.OUTPUT),
                                           "LoRA (*.safetensors)")[0]
        if not name:
            return
        try:
            cfg = pr.new_stage(self.cfg, Path(name))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return self.message(str(exc))
        self.profile_path = pr.new_profile_path()
        self.apply_config(cfg)

    def project_page(self, add):
        def clear_stage():
            self.cfg.update(stage_source="", keep_optimizer=False)
            self.dirty = True
            self.go(0)

        identity = panel(field(t("Nombre de ejecución"), self.edit("name")),
                         row(button(t("Restaurar perfil inicial"), self.reset_profile), None))
        if self.cfg["stage_source"]:
            identity.layout().addWidget(label(t("Nueva etapa"), "h2"))
            for control in self.stage_controls():
                identity.layout().addWidget(control)
            identity.layout().addWidget(button(t("Comenzar desde cero"), clear_stage))
        else:
            identity.layout().addWidget(button(t("Nueva etapa desde LoRA"), self.stage_from_file))
            identity.layout().addWidget(button(t("Desde historial"), lambda: self.go(7), symbol="clock"))
        weights = panel(self.path(t("Pesos originales · DiT, Qwen y VAE"), "models"), rule(), gap=10)
        def choose(spec, options, index):
            item = options[index]
            if spec["optional"]:
                self.cfg["adapter"] = item.get("variant", 0)
            self.bind(spec["key"], item["name"])
            self.go(0)
        for spec in pr.selectors(self.cfg):
            options = spec["options"]
            if spec["optional"]:
                options.insert(0, dict(name=""))
            names = [o["name"] or t("Desactivado") for o in options]
            index = next((i for i, o in enumerate(options) if o["name"] == spec["selected"]), -1)
            if index < 0:
                index = len(names)
                names.append(spec["selected"] + " · " + t("No encontrado"))
                options.append(dict(name=spec["selected"], variant=self.cfg["adapter"]))
            selector = combo(names, index, lambda i, s=spec, opts=options: choose(s, opts, i))
            selector.setObjectName(spec["key"])
            size = options[index].get("size")
            caption = (t("LoRA de ayuda") if spec["optional"] else spec["label"]) + (f" · {size / 2**30:.2f} GiB" if size else "")
            weights.layout().addWidget(field(caption, selector))
        if self.cfg["adapter"]:
            weights.layout().addWidget(field(t("Intensidad"), self.edit("strength", True)))
        if self.cfg["adapter"] == pr.OSTRIS:
            weights.layout().addWidget(label(t("Ostris V1 · Rango 32 · 204 proyecciones con AdaLN. El auxiliar permanece congelado y no se exporta."), "subtitle", True))
        weights.layout().addWidget(button(t("Actualizar"), lambda: self.go(0), symbol="refresh"))
        weights.layout().addWidget(row(button(t("Inspeccionar DiT en CPU"), self.inspect, symbol="check"), None))
        add(Panels(identity, weights))

    def data_page(self, add):
        cfg = self.cfg
        source = pr.local_path(cfg["data"])
        data = self.edit("data")
        data.editingFinished.connect(lambda: self.reload_data())
        source_row = row(data, self.browse("data"),
                         button("", self.reload_data, "mini", "refresh", t("Actualizar")), gap=6)
        source_row.setObjectName("path")
        selection = panel(field(t("Carpeta del dataset"), source_row))
        if cfg["stage_source"]:
            selection.layout().addWidget(label(t("Puedes mantener el mismo dataset o seleccionar otra resolución."), "subtitle", True))
        if cfg["data"] and source.is_dir():
            folders = sorted(p.name for p in source.iterdir() if p.is_dir())
            if folders:
                def select(n):
                    self.bind("include", folders[n-1:n] if n else [])
                    self.go(1)
                who = cfg["include"][0] if cfg["include"] else ""
                choose = combo([t("Todos los personajes")] + folders,
                               folders.index(who) + 1 if who in folders else 0, select)
                selection.layout().addWidget(field(t("Personaje"), choose))
            destination = pr.lora_output(cfg, self.items, folders)
            preview = label(t("Salida LoRA · {}", pr.relative(destination.folder)), "good", True)
            preview.setToolTip(pr.relative(destination.folder))
            selection.layout().addWidget(preview)
        else:
            selection.layout().addWidget(label(t("Selecciona una carpeta de imágenes."), "warn", True))
        requirements = self.section(t("Resolución nativa estricta"),
            label(t("El ancho y el alto deben ser múltiplos de 16."), "subtitle", True),
            label(t("RGB de 8 bits, sin transparencia, animación ni giro EXIF. Cada imagen necesita un .txt con el mismo nombre."),
                  "small", True))
        add(Panels(selection, requirements))
        if self.issues:
            add(row(label(t("Incidencias · {}", len(self.issues)), "warn"), None,
                    button(t("Copiar lista"), self.copy_issues)))
            self.errors_list = QListView()
            self.errors_list.setObjectName("issues")
            self.errors_list.setTextElideMode(Qt.ElideNone)
            self.errors_list.setEditTriggers(QListView.NoEditTriggers)
            self.errors_list.setUniformItemSizes(True)
            self.errors_list.setLayoutMode(QListView.Batched)
            self.errors_list.setModel(QStringListModel(self.issues, self.errors_list))
            self.errors_list.setMinimumHeight(250)
            add(self.errors_list, 1)
            add(label(t("Corrige los archivos de origen y vuelve a revisar la selección completa."), "warn", True))
        elif self.validated:
            add(panel(label(t("Revisión completada · {} imágenes · Sin incidencias", self.checked), "good", True),
                      label(self.bucket_summary(), "subtitle", True),
                      row(button(t("Volver a revisar"), self.validate_data, symbol="refresh"), None)))
        else:
            add(label(t("La revisión lee cabeceras y captions. Solo se mostrarán las incidencias."), "subtitle", True))
        self.scan_progress = QProgressBar()
        self.scan_progress.setAccessibleName(t("Revisando archivos"))
        self.scan_progress.setTextVisible(False)
        self.scan_progress.setVisible(False)
        add(self.scan_progress)

    def reload_data(self):
        if self.page == 1:
            QTimer.singleShot(0, lambda: self.go(1) if self.page == 1 else None)

    def save_controls(self):
        unit = combo([t("Actualizaciones"), t("Épocas")], int(self.cfg["save_epochs"]),
                     lambda i: self.bind("save_epochs", bool(i)))
        unit.setObjectName("save_epochs")
        return row(field(t("Guardar checkpoint cada"), self.spin("save")), field(t("Unidad de guardado"), unit))

    def lora_controls(self):
        self.plan_note = label("", "plan", True)
        self.lora_preview = QLineEdit()
        self.lora_preview.setObjectName("lora_preview")
        self.lora_preview.setReadOnly(True)
        self.lora_preview.setMinimumWidth(40)
        unit = combo([t("Pasos"), t("Épocas")], int(self.cfg["lora_by_epoch"]),
                     lambda i: self.bind("lora_by_epoch", bool(i)))
        unit.setObjectName("lora_by_epoch")
        unit.setToolTip(t("Cada paso corresponde a una actualización del optimizador."))
        controls = box(gap=10)
        controls.layout().addWidget(row(field(t("Guardar LoRA cada"), self.spin("lora_every")),
                                        field(t("Unidad de guardado"), unit)))
        controls.layout().addWidget(field(t("Próximo LoRA"), self.lora_preview))
        return controls

    def gradient_checkpointing(self):
        control = check("Gradient Checkpointing", self.cfg["recompute"],
                        lambda enabled: self.bind("recompute", enabled))
        control.setObjectName("recompute")
        description = t("Recalcula las activaciones de cada bloque para ahorrar VRAM. Puede aumentar el tiempo por paso.")
        control.setAccessibleDescription(description)
        group = box(gap=5)
        group.layout().addWidget(control)
        group.layout().addWidget(label(description, "small", True))
        return group

    def refresh_training(self):
        offset = self.center.layout().itemAt(0).widget().verticalScrollBar().value()
        self.go(2)
        area = self.center.layout().itemAt(0).widget()
        QTimer.singleShot(0, lambda: area.verticalScrollBar().setValue(offset)
                          if self.center.layout().itemAt(0).widget() is area else None)

    def optimization_panels(self):
        c = self.cfg
        options = panel()
        put = options.layout().addWidget
        put(label(t("Optimizador"), "h2"))
        names = list(OPTIMIZERS)
        optimizer = combo(list(OPTIMIZERS.values()), names.index(c["optimizer"]),
                          lambda i: self.bind("optimizer", names[i]))
        optimizer.setObjectName("optimizer")
        put(field(t("Algoritmo"), optimizer))
        self.opt_note = label("", "small", True)
        put(self.opt_note)
        self.adam_fields = row(field("Beta 1", self.edit("beta1", True)), field("Beta 2", self.edit("beta2", True)),
                               field(t("Épsilon"), self.edit("eps", True)))
        put(self.adam_fields)
        self.opt_help = label("", "small", True)
        put(self.opt_help)
        put(row(field(t("Decaimiento"), self.edit("decay", True)),
                field(t("Norma máxima"), self.edit("clip", True))))
        put(label(t("Base BF16 · LoRA FP32 · Autocast desactivado"), "subtitle", True))
        def toggle_ema(enabled):
            self.bind("ema", enabled)
            self.refresh_training()
        put(check(t("Media móvil exponencial (EMA)"), c["ema"], toggle_ema))
        if c["ema"]:
            put(field(t("Decaimiento EMA"), self.edit("ema_decay", True)))
            put(check(t("Guardar la EMA en RAM"), c["ema_cpu"], lambda v: self.bind("ema_cpu", v)))
            put(label(t("Usar RAM ahorra VRAM y puede aumentar el tiempo por paso. La copia promediada se guarda en ema/."), "small", True))
        preview = panel()
        put = preview.layout().addWidget
        put(label(t("Curva de aprendizaje"), "h2"))
        curve = combo([t(CURVE_LABELS[name]) for name in CURVES],
                      CURVES.index(c["lr_curve"]), lambda i: self.bind("lr_curve", CURVES[i]))
        curve.setObjectName("lr_curve")
        self.lr_end = self.spin("lr_end_percent", 0, 100)
        self.lr_percent_field = field(t("LR final (%)"), self.lr_end)
        put(row(field(t("Curva de LR"), curve), field(t("Warmup en pasos"), self.spin("warmup", 0))))
        self.lr_input = self.edit("lr", True)
        base = field(t("Tasa de aprendizaje"), self.lr_input)
        self.lr_label = base.layout().itemAt(0).widget()
        self.lr_final_field = field(t("LR final"), self.edit("lr_final", True))
        put(row(base, self.lr_final_field, self.lr_percent_field))
        self.lr_help = label(t("Usa dos tasas positivas. Si hay warmup, el LR inicial se alcanza al terminarlo."), "small", True)
        put(self.lr_help)
        self.lr_info = label("", "small", True)
        put(self.lr_info)
        self.lr_preview = Chart()
        self.lr_preview.setAccessibleName(t("Curva de aprendizaje"))
        put(self.lr_preview)
        return preview, options

    def update_lr_preview(self, steps, step_base=0):
        c = self.cfg
        exponential = c["lr_curve"] == "exponential"
        title = t("LR inicial" if exponential else "Tasa de aprendizaje")
        self.lr_label.setText(title)
        self.lr_input.setAccessibleName(title)
        self.lr_percent_field.setVisible(c["lr_curve"] != "constant" and not exponential)
        self.lr_final_field.setVisible(exponential)
        self.lr_help.setVisible(exponential)
        self.lr_end.setEnabled(c["lr_curve"] != "constant" and not exponential)
        name = c["optimizer"]
        provider = {"adamw8bit": "bitsandbytes / CUDA", "adamw_adv": "adv-optm"}.get(name, "PyTorch")
        self.opt_note.setText(t("Estado del optimizador · {:.1f} MiB", pr.optimizer_bytes(c) / 2**20) + "   ·   " + provider)
        self.adam_fields.setVisible(name != "adafactor")
        self.opt_help.setVisible(name in ("adafactor", "adamw_adv"))
        if name == "adafactor":
            self.opt_help.setText(t("Adafactor factoriza el estado de las matrices. El LR limita el paso relativo y cada tensor ajusta su escala. Revisa el LR al cambiar desde AdamW."))
        elif name == "adamw_adv":
            self.opt_help.setText(t("AdamW_adv guarda los momentos en BF16 con redondeo estocástico. Los parámetros que actualiza siguen en FP32."))
        values = []
        if not isinstance(steps, int) or not steps:
            note = t("No hay ejemplos válidos en la selección.")
        elif c["warmup"] >= steps:
            note = t("El calentamiento debe ser menor que el total de actualizaciones.")
        else:
            values = lr_preview(c, steps, limit=512)
            note = t("Vista previa · {} pasos · LR inicial {:g} · LR final {:g}", steps, values[0], values[-1])
        self.lr_info.setText(note)
        self.lr_preview.setAccessibleDescription(note)
        self.lr_preview.values = values
        self.lr_preview.steps = (step_base + 1, step_base + steps) if values else None
        self.lr_preview.update()
        points = pr.shift_schedule(c).preview(steps) if isinstance(steps, int) and steps > 0 else []
        self.shift_preview.values = [y for x, y in points]
        self.shift_preview.positions = [x for x, y in points]
        self.shift_preview.steps = (step_base + 1, step_base + steps) if points else None
        self.shift_preview.update()
        self.noise_preview.values = noise_distribution(c, pr.shift_schedule(c), steps) if points else []
        self.noise_preview.update()
        bins = self.noise_preview.values
        self.noise_stats.setVisible(bool(bins))
        if bins:
            text = f"{t('Máximo por barra')} · {max(bins):.2f} %   ·   Total {sum(bins):.0f} %"
            self.noise_stats.setText(text.replace(".", ",") if language() == "es" else text)
        self.dw_shares.setVisible(bool(bins) and c["timestep_sampling"] == "dw_exp")
        if bins and c["timestep_sampling"] == "dw_exp":
            q = len(bins) // 4
            bands = (("Bajo", 0, q), ("Medio", q, 3*q), ("Alto", 3*q, len(bins)))
            text = "   ·   ".join(f"{t(name)} ({a/len(bins):g}–{b/len(bins):g}) {sum(bins[a:b]):.2f} %"
                                 for name, a, b in bands)
            self.dw_shares.setText(text.replace(".", ",") if language() == "es" else text)

    def shift_controls(self, put):
        c = self.cfg

        def choose(i):
            self.bind("shift_curve", SHIFT_CURVES[i])
            self.refresh_training()

        selector = combo([t(SHIFT_LABELS[k]) for k in SHIFT_CURVES], SHIFT_CURVES.index(c["shift_curve"]), choose)
        selector.setObjectName("shift_curve")
        fixed = c["shift_curve"] == "constant"
        put(row(field(t("Curva de Shift"), selector),
                field(t("Shift de ruido (σ)" if fixed else "Shift inicial"), self.edit("shift", True))))
        if c["shift_curve"] == "staged":
            self.stage_rows(put)
        elif not fixed:
            begin = self.spin("shift_start_percent", 0, c["shift_end_percent"] - 1)
            end = self.spin("shift_end_percent", c["shift_start_percent"] + 1, 100)
            begin.valueChanged.connect(lambda n: end.setMinimum(n + 1))
            end.valueChanged.connect(lambda n: begin.setMaximum(n - 1))
            put(field(t("Shift final"), self.edit("shift_final", True)))
            put(row(field(t("Inicio de transición (%)"), begin), field(t("Fin de transición (%)"), end)))

    def stage_rows(self, put):
        rows = self.cfg["shift_stages"]
        put(label(t("Cada cambio se aplica desde el porcentaje indicado hasta el siguiente."), "subtitle", True))

        def replace(values):
            self.bind("shift_stages", values)
            self.refresh_training()

        def add():
            for i in range(len(rows), -1, -1):
                prev = rows[i - 1][0] if i else 0
                following = rows[i][0] if i < len(rows) else 101
                if following - prev > 1:
                    value = rows[i - 1][1] if i else self.cfg["shift"]
                    replace(rows[:i] + [[(prev + following) // 2, value]] + rows[i:])
                    break

        def cell(i, col):
            def display():
                edit.setText(str(rows[i][col]).replace(".", "," if language() == "es" else "."))

            def apply():
                try:
                    value = edit.text().strip().replace(",", ".")
                    new = [r.copy() for r in rows]
                    new[i][col] = float(value) if col else int(value)
                    pr.shift_schedule(dict(self.cfg, shift_stages=new))
                except (ValueError, OverflowError):
                    display()
                    self.message(t("Usa porcentajes crecientes del 1 al 100 y valores de Shift positivos."))
                    return
                if rows != new:
                    rows[i][col] = new[i][col]
                    self.bind("shift_stages", rows)
                display()

            edit = QLineEdit()
            edit.setMinimumWidth(40)
            edit.setObjectName(f"shift_stage_{i}_{col}")
            display()
            edit.editingFinished.connect(apply)
            return edit

        for i in range(len(rows)):
            remove = button(t("Quitar"), lambda checked=False, j=i: replace(rows[:j] + rows[j+1:]))
            remove.setEnabled(len(rows) > 1)
            put(row(field(t("Desde (%)"), cell(i, 0)), field("Shift", cell(i, 1)), remove))
        more = button(t("Añadir cambio"), add)
        more.setEnabled(len(rows) < 100)
        put(more)

    def training_page(self, add):
        c = self.cfg
        duration_panel = panel(gap=10)
        put = duration_panel.layout().addWidget
        put(label(t("Duración y lote"), "h2"))
        duration = combo([t("Actualizaciones"), t("Épocas")], int(c["epochs"]),
                         lambda i: self.bind("epochs", bool(i)))
        duration.setObjectName("epochs")
        duration_field = field(t("Duración"), duration)
        duration_field.setMinimumWidth(170)
        repeats = self.spin("repeats")
        repeats.setToolTip(t("Repeticiones por imagen y época"))
        put(row(duration_field, field(t("Cantidad en esta etapa" if self.cfg["stage_source"] else "Cantidad total"), self.spin("steps")),
                field(t("Repeticiones"), repeats)))
        batch = self.spin("batch_size", 1, 4096)
        hint = t("Máximo de imágenes por pase. Los buckets pequeños se procesan en grupos menores. "
                 "Un lote mayor requiere más VRAM.")
        batch.setToolTip(hint)
        batch.setAccessibleDescription(hint)
        put(row(field(t("Tamaño de lote por GPU"), batch),
                field(t("Acumulación de gradientes"), self.spin("accumulate", 1, 4096))))
        put(field(t("Semilla"), self.spin("seed", 0, 2**31-1)))
        put(self.lora_controls())
        put(self.plan_note)
        lora = panel(gap=10)
        put = lora.layout().addWidget
        put(label(t("Configuración LoRA"), "h2"))
        def official():
            if self.confirm(t("Preset oficial · Ideogram 4.6"),
                            t("Aplica un plan nuevo de 2500 pasos, rango 256 y lote efectivo 48 (1 × 48). Conserva el dataset y sus resoluciones. Reemplaza los ajustes actuales y desvincula el checkpoint."),
                            t("Aplicar")):
                self.cfg = pr.official_lora(self.cfg)
                self.profile_path = pr.new_profile_path("ideogram-oficial")
                self.cached = self.configured = False
                self.dirty = True
                self.go(2)
        put(button(t("Preset oficial · Ideogram 4.6"), official))
        put(row(field(t("Rango"), self.spin("rank", 1, 4608)), field(t("Alfa"), self.edit("alpha", True))))
        presets = [list(pr.PROJ), list(pr.PROJ)[:2], list(pr.PROJ)[2:]]
        def select(i):
            custom.setVisible(i == 3)
            if i < 3:
                self.bind("projections", presets[i])
                for key, switch in zip(pr.PROJ, switches):
                    switch.blockSignals(True)
                    switch.setChecked(key in c["projections"])
                    switch.blockSignals(False)
        choice = combo([t("Atención y MLP"), t("Atención"), "MLP", t("Personalizado")],
                       presets.index(c["projections"]) if c["projections"] in presets else 3, select)
        choice.setObjectName("projections")
        put(field(t("Proyecciones"), choice))

        def choose_proj(key, state):
            enabled = set(c["projections"])
            (enabled.add if state else enabled.discard)(key)
            self.bind("projections", [k for k in pr.PROJ if k in enabled])

        def blocks():
            d = QDialog(self)
            d.setWindowTitle(t("Bloques del DiT"))
            d.setLayout(layout(margin=18))
            d.layout().addWidget(label(t("Bloques del DiT"), "h2"))
            grid = QGridLayout()
            grid.setHorizontalSpacing(14)
            checks = [check(str(i), i in c["blocks"], lambda _: None) for i in range(34)]
            for i, ch in enumerate(checks):
                grid.addWidget(ch, i // 7, i % 7)
            d.layout().addLayout(grid)
            d.layout().addWidget(row(button(t("Todos"), lambda: [ch.setChecked(True) for ch in checks]),
                                     button(t("Ninguno"), lambda: [ch.setChecked(False) for ch in checks]),
                                     None, button(t("Cancelar"), d.reject), button(t("Aplicar"), d.accept, "primary")))
            if d.exec():
                self.bind("blocks", [i for i, ch in enumerate(checks) if ch.isChecked()])
                self.refresh_training()
            d.deleteLater()
        switches = [check(t, k in c["projections"], lambda on, key=k: choose_proj(key, on))
                    for k, t in zip(pr.PROJ, (t("QKV fusionada"), t("Salida (O)"), "W1", "W2", "W3"))]
        custom = box(gap=6)
        custom.layout().addWidget(row(*switches[:2], None, gap=10))
        custom.layout().addWidget(row(*switches[2:], None, gap=10))
        custom.setVisible(choice.currentIndex() == 3)
        put(custom)
        put(row(label(t("Bloques del DiT"), "caption"), None, button(t("{} de 34", len(c['blocks'])), blocks)))
        put(self.gradient_checkpointing())
        noise = panel()
        put = noise.layout().addWidget
        put(label(t("Ruido y regularización"), "h2"))
        self.shift_controls(put)
        put(label(t("Shift 1 mantiene la distribución elegida. Un valor mayor favorece más ruido."), "subtitle", True))
        sampling = panel()
        put = sampling.layout().addWidget
        def choose_sampling(i):
            self.bind("timestep_sampling", tuple(SAMPLERS)[i])
            self.refresh_training()
        selector = combo([t(s) for s in SAMPLERS.values()], tuple(SAMPLERS).index(c["timestep_sampling"]), choose_sampling)
        selector.setObjectName("timestep_sampling")
        put(label(t("Muestreo de ruido"), "h2"))
        put(row(field(t("Distribución del ruido"), selector), field(t("Descarte de captions"), self.edit("caption_dropout", True))))
        if c["timestep_sampling"] == "logit_normal":
            put(row(field(t("Media logit"), self.edit("logit_mean", True)), field(t("Desviación logit"), self.edit("logit_std", True))))
        put(label(t("El descarte omite juntos el texto y las referencias. 0,1 equivale al 10 %."), "small", True))
        if c["timestep_sampling"] == "dw_exp":
            def choose_shape(i):
                self.bind("dw_shape", tuple(DW_SHAPES)[i])
                self.refresh_training()
            shape = combo([t(s) for s in DW_SHAPES.values()], tuple(DW_SHAPES).index(c["dw_shape"]), choose_shape)
            shape.setObjectName("dw_shape")
            bell = c["dw_shape"] == "bell"
            extra = field(t("Posición (σ)"), self.edit("dw_center", True)) if bell else field(t("Mezcla uniforme (%)"), self.edit("dw_uniform", True))
            put(row(field(t("Forma DW"), shape), extra))
            if bell:
                put(row(field(t("Peso inicial"), self.edit("dw_start", True)),
                        field(t("Peso del pico"), self.edit("dw_height", True)),
                        field(t("Peso final"), self.edit("dw_end", True))))
                put(row(field(t("Curvatura izquierda"), self.edit("dw_left", True)),
                        field(t("Curvatura derecha"), self.edit("dw_right", True))))
                put(label(t("Los pesos son relativos. Con 1 → 10 → 1, cada extremo tiene una décima parte de la altura del pico antes del Shift."), "small", True))
                put(label(t("Mueve el pico entre 0 y 1. Una curvatura mayor (0–40) estrecha ese lado de la campana."), "small", True))
            elif c["dw_shape"] == "peak":
                put(row(field(t("Pico (σ)"), self.edit("dw_peak", True)),
                        field(t("Caída izquierda"), self.edit("dw_left", True)),
                        field(t("Caída derecha"), self.edit("dw_right", True))))
                put(label(t("Pico entre 0 y 1. Una caída mayor (0–40) reduce las muestras de ese lado."), "small", True))
            else:
                key = "dw_left" if c["dw_shape"] == "rising" else "dw_right"
                put(field(t("Pendiente"), self.edit(key, True)))
                put(label(t("Ascendente favorece el ruido alto y descendente el bajo. Una pendiente mayor (0–40) acentúa el efecto."), "small", True))
            if not bell:
                put(label(t("La mezcla reparte del 0 al 100 % de las muestras de forma uniforme antes del Shift."), "small", True))
        self.noise_preview = Chart()
        self.noise_preview.histogram = True
        self.noise_preview.setAccessibleName(t("Distribución del ruido"))
        put(self.noise_preview)
        self.noise_stats = label("", "small", True)
        put(self.noise_stats)
        self.dw_shares = label("", "small", True)
        put(self.dw_shares)
        put(label(t("Cada barra representa uno de los 40 intervalos de ruido tras el Shift. La escala vertical se ajusta al máximo."), "small", True))
        self.shift_preview = Chart()
        self.shift_preview.setAccessibleName(t("Vista previa del Shift"))
        noise.layout().addWidget(self.shift_preview)
        learning, optimizer = self.optimization_panels()
        add(Panels(duration_panel, learning, lora, optimizer, noise, sampling))

    def memory_page(self, add):
        if self.job == "cache":
            add(label(t("Preparando caché"), "good"))
            add(label(self.bucket_summary(), "subtitle", True))
            add(self.process_log(), 1)
            return
        c = self.cfg
        budget = panel()
        put = budget.layout().addWidget
        put(label(t("LoRA · BF16 en GPU"), "h2"))
        self.ram_text = label(pr.resources(), "small", True)
        put(self.ram_text)
        bar = self.budget_bar = QProgressBar()
        bar.setRange(0, 1000)
        bar.setValue(min(1000, round(pr.resident(c) * 1000 / (self.gpu_total or 31.84))))
        bar.setAccessibleName(t("VRAM base"))
        bar.setTextVisible(False)
        put(bar)
        for name, value in [(t("DiT congelado"), t("17,29 GiB")),
                            (t("LoRA y gradientes"), f"{pr.parameters(c)*8/2**30:.2f} GiB"),
                            (OPTIMIZERS[c["optimizer"]], f"{pr.optimizer_bytes(c)/2**30:.2f} GiB"),
                            (t("Subtotal con auxiliar seleccionado"), f"{pr.resident(c):.2f} GiB"),
                            (t("Activaciones y temporales"), t("Por medir"))]:
            put(row(label(name, "subtitle"), None, label(value, "value")))
        execution = panel()
        put = execution.layout().addWidget
        put(label(t("Ejecución"), "h2"))
        put(self.gradient_checkpointing())
        put(label(t("Atención SDPA automática. Pesos maestros LoRA y pérdida en FP32. "
                  "El subtotal no incluye el escritorio ni otras aplicaciones."), "subtitle", True))
        local = self.section("RTX 5090 · LoRA",
            label(t("Lote por GPU {} · Acumulación {} · Lote efectivo {}", c["batch_size"],
                    c["accumulate"], c["batch_size"] * c["accumulate"]), "caption", True),
            label(t("El DiT BF16 reside en la GPU. Un lote mayor requiere más VRAM para las activaciones. "
                    "Qwen y el VAE se liberan al terminar cada etapa de caché."), "subtitle", True),
            row(button(t("Ajustar entrenamiento"), lambda: self.go(2)), None))
        server = self.section(t("Servidor · Full Fine-Tuning"),
            label(t("El ajuste completo usa ocho GPU B300 y FSDP2 desde la CLI del servidor. "
                  "Esta ventana controla únicamente el entrenamiento LoRA local."), "subtitle", True))
        stages = panel()
        put = stages.layout().addWidget
        put(row(label(t("Preparación por etapas"), "h2"), None,
                button(t("Revisar dataset"), lambda: self.go(1))))
        put(label(self.bucket_summary(), "good", True))
        if self.groups:
            put(label(t("La VRAM base excluye las activaciones. Las resoluciones grandes pueden superar la memoria disponible."),
                      "small", True))
        for n, name, count in [(1,t("Texto · Qwen3-VL"),len(self.items)),
                               (2,t("Imágenes · VAE"),len(self.items))]:
            put(row(label(f"{n}   {name}", "subtitle"), None, label(str(count), "value")))
        storage = panel()
        put = storage.layout().addWidget
        put(self.path(t("Carpeta de caché"), "cache"))
        put(field(t("Política"), combo([t("Reutilizar entradas válidas"), t("Regenerar textos"),
                                   t("Regenerar latentes"), t("Reconstruir todo")], c["refresh"],
                                   lambda i: self.bind("refresh", i))))
        put(label(t("Cada texto único se procesa una vez. Las imágenes originales y los captions quedan intactos."),
                  "subtitle", True))
        put(row(button(t("Abrir carpeta"), lambda: open_folder(Path(c["cache"])), symbol="folder"), None))
        add(self.tabs("memory", [t("Caché"), t("Memoria"), t("Estrategias")],
                      [Panels(stages, storage), Panels(budget, execution), Panels(local, server)]))

    def run_page(self, add):
        c = self.cfg
        run = pr.run_schedule(c, len(self.items))
        plan = panel(row(label(c["name"], "h2", True), button(t("Ajustar entrenamiento"), lambda: self.go(2))),
                  label(self.optimization_text(c), "subtitle", True), rule(),
                  label(self.schedule_text(run), "caption", True))
        cache = self.section(t("Caché disponible"), label(self.bucket_summary(), "good", True),
                         label(t("La VRAM base excluye las activaciones. Las resoluciones grandes pueden superar la memoria disponible."),
                               "subtitle", True))
        add(Panels(plan, cache))

    def validation_page(self, add):
        self.candidates = sorted(pr.RUNS.glob("*/staging/lora-*.safetensors"),
                                 key=lambda p: p.stat().st_mtime_ns, reverse=True)
        self.candidates = [p for p in self.candidates if not p.parent.parent.name.startswith("diagnostico-")]
        self.candidate = combo([p.parent.parent.name + "  /  " + p.name for p in self.candidates]
                               or [t("Sin candidatos de LoRA")], 0, lambda _: None)
        self.candidate.setEnabled(bool(self.candidates))
        validation = self.section(t("Validación local para ComfyUI"),
            label(t("Para generar candidatos, activa la validación adicional en Salida antes de entrenar."), "small", True),
            label(t("Comprueba las claves del DiT, los destinos del LoRA y la predicción a fuerzas 0 y 1. "
                    "Se comparan tres niveles de ruido con la misma entrada guardada."), "subtitle", True),
            field(t("Candidato"), self.candidate),
            row(field(t("Tolerancia absoluta"), self.edit("atol")), field(t("Tolerancia relativa"), self.edit("rtol"))),
            label(t("Define ambas tolerancias según la variación de la referencia BF16. "
                    "La publicación solo ocurre si las comparaciones pasan."), "small", True))
        action = button(t("Verificar y publicar"), self.verify, symbol="check")
        action.setEnabled(bool(self.candidates))
        publish = panel(label(t("Destino · exports/<ejecución>/lora-<paso>.safetensors"), "subtitle", True),
                        row(action, None, button(t("Abrir exportaciones"), lambda: open_folder(pr.EXPORTS), symbol="folder")))
        add(Panels(validation, publish))

    def output_page(self, add):
        destination = pr.lora_output(self.cfg, self.items)
        path = label(pr.relative(destination.folder), "caption", True)
        path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        path.setToolTip(pr.relative(destination.folder))
        automatic = self.section(t("LoRA automáticos"), self.lora_controls(), path,
            row(button(t("Abrir carpeta"), lambda: open_folder(destination.folder), symbol="folder"), None),
            self.plan_note)
        def option(key, title):
            control = check(title, self.cfg[key], lambda enabled: self.bind(key, enabled))
            control.setObjectName(key)
            return control

        enabled = option("save_checkpoints", t("Guardar checkpoints"))
        interval = self.save_controls()
        prune = option("prune_checkpoints", t("Eliminar checkpoints antiguos automáticamente"))
        keep = field(t("Cantidad de checkpoints que se conservan"), self.spin("keep_checkpoints"))
        warning = label(t("Solo se eliminan checkpoints de esta ejecución tras guardar uno nuevo. Los LoRA se conservan."),
                        "warn", True)
        info = label(t("Se guarda también el último paso, al pausar y al detener."), "small", True)
        disabled = label(t("La pausa solo conserva el progreso en memoria. Al detener, no podrás reanudar desde ese paso."),
                         "warn", True)
        checkpoints = self.section(t("Checkpoints de reanudación"), enabled, interval, info, disabled,
            prune, keep, warning, rule(),
            label(t("El historial y las gráficas siempre se guardan en runs."), "small", True),
            row(button(t("Ejecuciones"), lambda: open_folder(pr.RUNS), symbol="folder"), None))
        final = option("stage_final", t("Preparar validación al finalizar"))
        every = option("stage_every_save", t("También en cada checkpoint programado"))
        validation = self.section(t("Validación adicional"), final, every,
            label(t("Guarda una copia del LoRA y datos de referencia en runs. Puedes verificarlos después en Validación."),
                  "subtitle", True),
            label(t("Los LoRA de output siempre pasan las comprobaciones básicas."), "small", True))

        def update_options():
            active = enabled.isChecked()
            for widget in (interval, info, prune):
                widget.setVisible(active)
            disabled.setVisible(not active)
            keep.setVisible(active and prune.isChecked())
            warning.setVisible(active and prune.isChecked())
            every.setVisible(active and final.isChecked())
            if checkpoints.isVisible():
                cards.arrange(cards.width(), refresh=True)

        def toggle_checkpoints(active):
            if not active:
                prune.setChecked(False)
                every.setChecked(False)
            update_options()

        enabled.toggled.connect(toggle_checkpoints)
        prune.toggled.connect(update_options)
        final.toggled.connect(lambda active: active or every.setChecked(False))
        final.toggled.connect(update_options)

        def clear():
            self.cfg.update(stage_source="", keep_optimizer=False)
            self.bind("resume", "")
            self.go(5)
        if self.cfg["stage_source"]:
            resume = self.section(t("Nueva etapa"), *self.stage_controls(), button(t("Comenzar desde cero"), clear))
        else:
            resume = self.section(t("Reanudar entrenamiento"), self.path(t("Carpeta del checkpoint · step-XXXXXXXX"), "resume"),
                row(button(t("Desde historial"), lambda: self.go(7), symbol="clock"),
                    button(t("Comenzar desde cero"), clear), None),
                label(t("Al reanudar, la duración incluye el paso ya guardado. "
                        "El motor comprueba que coincidan el modelo, el índice y los ajustes del optimizador."), "subtitle", True))
        cards = Panels(automatic, checkpoints, validation, resume)
        update_options()
        add(cards)

    def monitor_page(self, add):
        self.jobtitle = label("", "h2", True)
        self.progress = QProgressBar()
        self.progress.setAccessibleName(t("Entrenamiento"))
        self.progress.setTextVisible(False)
        self.meter = label("", "subtitle", True)
        self.stats = box(horizontal=True, gap=6)
        self.stat_values = []
        for title in (t("Pérdida"), "LR", t("Shift actual"), t("Norma"), "img/s", t("Pico VRAM")):
            group = box(gap=2)
            group.layout().addWidget(label(title, "small"))
            value = label("—", "stat")
            value.setAccessibleName(title)
            group.layout().addWidget(value)
            self.stats.layout().addWidget(group, 1)
            self.stat_values.append(value)
        plot = panel(self.jobtitle, self.progress, self.meter, self.stats, gap=10)
        self.chart = Chart()
        self.chart.setMinimumHeight(190)
        def metric(i):
            self.tab["metric"] = i
            self.update_monitor()
        selector = combo([t("Pérdida"), t("Tasa de aprendizaje"), "Shift"], self.tab.get("metric", 0), metric)
        selector.setObjectName("metric")
        selector.setAccessibleName(t("Métrica"))
        self.history_button = button(t("Abrir historial"), lambda: self.go(7), symbol="clock")
        plot.layout().addWidget(row(selector, self.history_button))
        plot.layout().addWidget(self.chart, 1)
        self.action_buttons = []
        self.controls = row(gap=8)
        for text, action in [(t("Guardar"), "save"), (t("Pausar"), "pause"), (t("Detener y guardar"), "stop")]:
            btn = button(text, lambda cmd=action: self.control(cmd), action, action)
            self.action_buttons.append(btn)
            self.controls.layout().addWidget(btn)
        self.controls.layout().addStretch()
        plot.layout().addWidget(self.controls)
        add(Panels(plot, self.process_log(), monitor=True), 1)
        self.update_monitor()

    def process_log(self):
        events = QCheckBox(t("Solo eventos"))
        events.setObjectName("events_only")
        self.log = ActivityLog(self.lines, events)
        activity = box(gap=6)
        activity.layout().addWidget(row(label(t("Registro de actividad"), "h2"), None, events))
        activity.layout().addWidget(self.log, 1)
        return activity

    def history_page(self, add):
        add(row(label(t("Ejecuciones locales"), "h2"), None,
                button(t("Actualizar"), lambda: self.go(7), symbol="refresh")))
        runs = sorted(pr.RUNS.glob("*/config.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not runs:
            add(panel(label(t("Las ejecuciones aparecerán aquí al comenzar el primer entrenamiento."), "subtitle", True)))
            return
        search = QLineEdit()
        search.setPlaceholderText(t("Filtrar por nombre o fecha"))
        search.setAccessibleName(search.placeholderText())
        add(search)
        listing = QListWidget()
        listing.setMinimumHeight(200)
        for run in runs:
            listing.addItem(run.parent.name)
        add(listing, 1)
        status = label("", "subtitle", True)
        steps = ComboBox()
        steps.setMinimumWidth(50)
        steps.currentTextChanged.connect(steps.setToolTip)
        def filter_runs(text):
            first = -1
            for n in range(listing.count()):
                match = text.casefold() in listing.item(n).text().casefold()
                listing.item(n).setHidden(not match)
                if match and first == -1:
                    first = n
            if listing.currentRow() < 0 or listing.currentItem().isHidden():
                listing.setCurrentRow(first)
        search.textChanged.connect(filter_runs)
        def selected():
            return runs[listing.currentRow()].parent
        def load():
            steps.clear()
            active = listing.currentRow() >= 0
            commands.setVisible(active)
            if not active:
                status.setText(t("Ninguna ejecución coincide con el filtro."))
                return
            path = selected()
            for info in sorted(path.glob("checkpoints/*/complete.json"), reverse=True):
                try:
                    progress = epoch_progress(json.loads(info.read_text(encoding="utf-8")))
                except (OSError, ValueError, TypeError, AttributeError):
                    continue
                name = info.parent.name + ("  ·  " + progress if progress else "")
                steps.addItem(name, str(info.parent))
            state = t("Checkpoint disponible") if steps.count() else t("Sin checkpoint completo")
            if not steps.count():
                try:
                    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
                    if isinstance(config, dict) and config.get("save_checkpoints") is False:
                        state = t("Checkpoints desactivados")
                except (OSError, ValueError):
                    pass
            if any((pr.EXPORTS/path.name).glob("*.safetensors")):
                state += " · " + t("Publicado")
            elif any(path.glob("staging/lora-*.safetensors")):
                state += " · " + t("Validación opcional disponible")
            status.setText(state)
            resume_button.setEnabled(bool(steps.count()))
            stage_button.setEnabled(bool(steps.count()))
            checkpoint.setVisible(bool(steps.count()))
        def select_run(resume, stage=False):
            try:
                path = selected()
                if resume and not steps.currentData():
                    raise ValueError(t("Este entrenamiento no tiene checkpoints completos."))
                cfg = pr.read(path / "profile.toml")
                cfg.update(stage_source="", keep_optimizer=False)
                cfg["resume"] = pr.relative(steps.currentData()) if resume else ""
                if stage:
                    cfg = pr.new_stage(cfg, Path(steps.currentData()))
                self.profile_path = pr.new_profile_path(f"{path.name}-copia")
                self.apply_config(cfg)
            except (OSError, ValueError, KeyError, TypeError) as e:
                self.message(str(e))
        resume_button = button(t("Cargar para reanudar"), lambda: select_run(True))
        stage_button = button(t("Nueva etapa"), lambda: select_run(False, True))
        checkpoint = field(t("Checkpoint disponible"), steps)
        commands = panel(checkpoint,
                         row(resume_button, stage_button, button(t("Duplicar perfil"), lambda: select_run(False)), None),
                         row(button(t("Ver métricas"), lambda: self.view_metrics(selected()), symbol="monitor"),
                             button(t("Carpeta"), lambda: open_folder(selected()), symbol="folder"), None))
        add(status)
        add(commands)
        listing.currentRowChanged.connect(load)
        listing.setCurrentRow(0)
