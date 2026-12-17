from collections import deque
import json
import math
import os
from pathlib import Path
import subprocess
from threading import Event, Lock, Thread

from safetensors import SafetensorError, safe_open

from trainer_app.language import set_language
from trainer_app.icons import ICONS
from trainer_app.presets import initial_profile
from .gui import project as pr
from .gui.i18n import EN, t
from .gui.telemetry import cpu_percent, memory_status, parse_gpu, system_times
from .optimization import BELL_DEFAULTS, lr_preview, noise_distribution


def inside(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(t("Ruta fuera del proyecto."))
    return path


def child(root, value):
    if not isinstance(value, str) or not value or value in (".", "..") or any(c in value for c in "/\\:\0"):
        raise ValueError(t("Nombre no válido."))
    return inside(root, value)


def stage_exports():
    files = set()
    for root, layout in ((pr.OUTPUT / pr.MODEL_ID, "*/lora"), (pr.OUTPUT, "*")):
        for pattern in (layout + "/*.safetensors", layout + "/ema/*.safetensors"):
            for path in root.glob(pattern):
                if not path.is_file() or path.resolve() != path.absolute():
                    continue
                if root == pr.OUTPUT:
                    try:
                        with safe_open(path, framework="np") as src:
                            if (src.metadata() or {}).get("model") != "ideogram_4.6":
                                continue
                    except (SafetensorError, OSError):
                        continue
                files.add(pr.relative(path))
    return sorted(files)


def stage_path(value):
    path = inside(pr.ROOT, value)
    if path.suffix.lower() == ".safetensors":
        inside(pr.OUTPUT, path)
        folders = path.parent.relative_to(pr.OUTPUT.resolve()).parts
        legacy = len(folders) == 1 or len(folders) == 2 and folders[1] == "ema"
        current = folders[:1] == (pr.MODEL_ID,) and folders[2:] in (("lora",), ("lora", "ema"))
        if not (legacy or current) or path.is_dir():
            raise ValueError(t("Selecciona un LoRA de Ideogram 4.6 exportado por el entrenador."))
    else:
        inside(pr.RUNS, path)
        if path.parent.parent.parent != pr.RUNS.resolve() or path.parent.name != "checkpoints" or path.is_file():
            raise ValueError(t("Selecciona un checkpoint LoRA completo."))
        for part in ("rank-00.pt", "complete.json"):
            inside(path, part)
    return path


def config(values):
    defaults = pr.defaults()
    if isinstance(values, dict) and not values.keys() & pr.FILE_DEFAULTS.keys():
        values = dict(values, **pr.FILE_DEFAULTS)
    if isinstance(values, dict) and "lr_final" not in values and values.get("lr_curve") != "exponential":
        values = dict(values, lr_final=defaults["lr_final"])
    if isinstance(values, dict) and not values.keys() & pr.LORA_DEFAULTS.keys():
        values = dict(values, **pr.LORA_DEFAULTS)
    if isinstance(values, dict) and not values.keys() & pr.DW_DEFAULTS.keys() and values.get("timestep_sampling") != "dw_exp":
        values = dict(values, **pr.DW_DEFAULTS)
    if isinstance(values, dict) and not values.keys() & BELL_DEFAULTS.keys() and values.get("dw_shape") != "bell":
        values = dict(values, **BELL_DEFAULTS)
    if isinstance(values, dict) and not values.keys() & pr.SHIFT_DEFAULTS.keys():
        values = dict(values, **pr.SHIFT_DEFAULTS)
    if isinstance(values, dict) and set(values) == set(defaults) - {"stage_source", "keep_optimizer"}:
        values = dict(values, stage_source="", keep_optimizer=False)
    if not isinstance(values, dict) or set(values) != set(defaults):
        raise ValueError(t("Perfil incompleto."))
    data = values.copy()
    for key, default in defaults.items():
        if type(default) is float and type(data[key]) is int:
            data[key] = float(data[key])
    for key in pr.PATH_FIELDS:
        if not isinstance(data[key], str):
            raise ValueError(key)
        if data[key]:
            inside(pr.ROOT, data[key])
    cfg = pr.profile_from_values(data)
    if cfg["resume"]:
        inside(pr.RUNS, pr.local_path(cfg["resume"]))
    if cfg["stage_source"]:
        stage_path(cfg["stage_source"])
    if not cfg["data"] or not cfg["models"] or not cfg["cache"].strip():
        raise ValueError(t("Revisa las carpetas de modelos, datos y caché."))
    for spec in pr.COMPONENTS:
        name = pr.adapter_name(cfg) if spec.optional else cfg[spec.key]
        if name:
            pr.weights.path_for(pr.local_path(cfg["models"]), name)
    for name in cfg["include"]:
        child(pr.local_path(cfg["data"]), name)
    return cfg


def profile(name):
    if not isinstance(name, str) or not name.strip() or name.lower() == ".toml":
        raise ValueError(t("Nombre no válido."))
    if not name.lower().endswith(".toml"):
        name += ".toml"
    if not name.strip(". ") or len(name) > 180:
        raise ValueError(t("Nombre no válido."))
    return child(pr.PROFILES, name)


def source(c):
    return c["models"], c["data"], tuple(c["include"]), c["text_encoder_file"], c["vae_file"]


def cache_selection(c):
    return source(c), c["cache"], bool(c["caption_dropout"])


def summary(c, items):
    output = pr.lora_output(c, items)
    data = dict(
        count=len(items),
        dataset=output.name,
        directory=pr.relative(output.folder),
        parameters=pr.parameters(c),
        vram=round(pr.resident(c), 2),
        optimizer_mb=round(pr.optimizer_bytes(c) / 2**20, 1),
    )
    try:
        if not items:
            if c["stage_source"]:
                data.update(pr.phases.stage_numbering(pr.local_path(c["stage_source"])).fields())
            return data
        run = pr.run_schedule(c, len(items))
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(data, problem=str(error))
    data.update(
        **run.base.fields(),
        shift_preview=pr.shift_schedule(c).preview(run.steps),
        noise_bins=noise_distribution(c, pr.shift_schedule(c), run.steps),
        steps=run.steps,
        total=run.total,
        epoch_size=run.epoch_size,
        start=run.start,
        checkpoints=run.checkpoints,
        saves=len(run.lora_saves),
        next_file=output.file(run.lora_saves.start).name if run.lora_saves else "",
        next_ema_file=output.averaged().file(run.lora_saves.start).name if c["ema"] and run.lora_saves else "",
    )
    if run.steps > c["warmup"]:
        data["curve"] = lr_preview(c, run.steps)
    return data


def metric(line):
    try:
        data = json.loads(line)
    except ValueError:
        return None
    if not isinstance(data, dict) or not {"step", "loss"} <= data.keys():
        return None
    return {k: v for k, v in data.items() if isinstance(v, (int, float)) and math.isfinite(v)}


def history():
    result = []
    for file in sorted(pr.RUNS.glob("*/config.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        folder = file.parent
        result.append(
            dict(
                name=folder.name,
                profile=(folder / "profile.toml").is_file(),
                checkpoints=[
                    pr.relative(p.parent)
                    for p in sorted(folder.glob("checkpoints/*/complete.json"), reverse=True)
                ],
                candidates=[pr.relative(p) for p in sorted(folder.glob("staging/lora-*.safetensors"))]
                if not folder.name.startswith("diagnostico-")
                else [],
            )
        )
    return result


class Trainer:
    def __init__(self):
        self.lock = Lock()
        self.cancel = Event()
        self.busy = False
        self.job = self.error = self.result = self.pending = ""
        self.control_file = self.report = self.reviewed = self.cache_key = self.active = None
        self.progress = (0, 0)
        self.paused = False
        self.messages = deque(maxlen=150)
        self.points = []
        self.revision = 0
        self.previous = system_times()
        self.gpu = parse_gpu("")

    def hardware(self):
        current = system_times()
        cpu = cpu_percent(self.previous, current)
        self.previous = current
        mem = memory_status()
        try:
            output = subprocess.run(
                [
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=name,memory.total,memory.free,memory.used,utilization.gpu,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                timeout=4,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).stdout
            self.gpu = parse_gpu(output)
        except (OSError, subprocess.TimeoutExpired):
            pass
        return dict(
            cpu=cpu,
            ram=100 * (1 - mem.available / mem.total) if mem and mem.total else None,
            gpu=vars(self.gpu),
            vram=self.gpu.vram_percent,
        )

    def status(self, cursor):
        with self.lock:
            start = max(0, cursor) if cursor <= len(self.points) else 0
            return dict(
                busy=self.busy,
                job=self.job,
                revision=self.revision,
                error=self.error,
                result=self.result,
                progress=self.progress,
                paused=self.paused,
                pending=self.pending,
                control=self.control_file is not None,
                logs=list(self.messages),
                points=self.points[start : start + 2000],
                cursor=start,
                count=len(self.points),
                reviewed=self.reviewed is not None,
                cached=self.cache_key is not None,
            )

    def api(self, action, body):
        if action == "status":
            return self.status(int(body.get("cursor", 0)))
        if action == "hardware":
            return self.hardware()
        if action == "init":
            base = initial_profile(pr)
            return dict(
                cfg=self.active or base,
                defaults=base,
                en=EN,
                icons=ICONS,
                optimizers=pr.OPTIMIZERS,
                adapter_labels=pr.ADAPTER_LABELS,
                projections=list(pr.PROJ),
                weights=[pr.DIT, pr.QWEN, pr.VAE],
                profiles=sorted(p.name for p in pr.PROFILES.glob("*.toml")),
                job=self.job,
                busy=self.busy,
                revision=self.revision,
            )
        if action == "control":
            return self.control(body["command"])
        if action == "history":
            return history()
        if action == "loras":
            return stage_exports()
        if action == "stage":
            return config(pr.new_stage(config(body["cfg"]), stage_path(body["path"])))
        if action == "metrics":
            file = child(pr.RUNS, body["name"]) / "metrics.jsonl"
            with file.open(encoding="utf-8") as stream:
                return [row for line in stream if (row := metric(line)) is not None]
        if action == "issues":
            start = max(0, int(body.get("offset", 0)))
            errors = self.report.issues if self.report else []
            return dict(count=len(errors), items=errors[start : start + 200])
        if action == "open":
            path = child(pr.RUNS, body["run"]) / "profile.toml" if body.get("run") else profile(body["name"])
            return config(pr.read(path))
        if action == "profiles":
            return sorted(p.name for p in pr.PROFILES.glob("*.toml"))
        if action == "folders":
            folder = inside(pr.ROOT, body["path"] or ".")
            names = sorted(
                p.name
                for p in folder.iterdir()
                if p.is_dir() and not p.name.startswith(".") and not p.is_symlink()
            )
            return dict(path=pr.relative(folder), names=names)
        c = config(body["cfg"])
        if action == "official":
            return pr.official_lora(c)
        if action == "save":
            path = profile(body["name"])
            if path.exists() and not body.get("overwrite"):
                raise ValueError(t("El perfil ya existe."))
            pr.save(path, c)
            return dict(name=path.name)
        if action == "summary":
            report = self.report if source(c) == self.reviewed else None
            info = summary(c, report.items if report else [])
            if body.get("weights"):
                folder = pr.local_path(c["models"])
                info["selectors"] = pr.selectors(c)
                info["weights"] = {
                    name: (folder / name).stat().st_size if (folder / name).is_file() else None
                    for name in (c["dit_file"], c["text_encoder_file"], c["vae_file"])
                }
            info["cached"] = bool(report and self.cache_key == cache_selection(c) and not c["refresh"])
            if report:
                info["buckets"] = len(report.groups)
                info["tokens"] = max(map(pr.tokens, report.groups), default=0)
            return info
        if action == "models":
            pr.validate_models(c)
            return True
        if action == "files":
            items = self.report.items if self.reviewed == source(c) and self.report else ()
            return pr.lora_output(c, items).files()
        if action == "settings":
            if not self.report or self.reviewed != source(c):
                raise ValueError(t("Revisar dataset"))
            pr.validate_settings(c, len(self.report.items))
            return True
        return self.start_job(action, c, body)

    def start_job(self, action, c, body):
        if action not in ("review", "audio", "cache", "train", "inspect", "verify"):
            raise ValueError("Unknown operation")
        if action not in ("review", "inspect") and body.get("confirmed") is not True:
            raise ValueError(t("Confirma la operación."))
        with self.lock:
            if self.busy:
                raise ValueError(t("En curso"))
            self.cancel.clear()
            self.active, self.job, self.busy = c, action, True
            self.control_file = None
            self.pending = self.error = self.result = ""
            self.progress = (0, 0)
            self.paused = False
            self.messages.clear()
            self.points.clear()
            self.revision += 1
            if action == "review":
                self.reviewed = self.report = self.cache_key = None
            Thread(target=self.work, args=(action, c, body), daemon=False).start()
            return dict(revision=self.revision)

    def control(self, command):
        with self.lock:
            if self.busy and self.job in ("review", "audio") and command == "cancel":
                self.cancel.set()
                return True
            if not self.busy or not self.control_file or self.pending:
                raise ValueError(t("Acción no disponible."))
            allowed = {"continue", "stop"} if self.paused else {"pause", "stop"}
            if not self.paused and self.job == "train" and self.active["save_checkpoints"]:
                allowed.add("save")
            if command not in allowed:
                raise ValueError(t("Acción no disponible."))
            pr.atomic(self.control_file, command.encode())
            if command == "continue":
                self.paused = False
            else:
                self.pending = command
            return True

    def work(self, action, c, body):
        set_language(body.get("lang"))
        try:
            self.execute(action, c, body)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
        finally:
            with self.lock:
                self.control_file = None
                self.pending = ""
                self.busy = False

    def execute(self, action, c, body):
        if action == "inspect":
            return self.process(
                [
                    pr.ENGINE,
                    "-u",
                    "-m",
                    "ideogram46_trainer.cli",
                    "inspect",
                    "--weights",
                    pr.relative(Path(c["models"]) / c["dit_file"]),
                ]
            )
        if action == "verify":
            candidate = inside(pr.RUNS, pr.local_path(body["candidate"]))
            if (
                candidate.parent.parent.parent != pr.RUNS.resolve()
                or candidate.parent.parent.name.startswith("diagnostico-")
                or not candidate.match("*/staging/lora-*.safetensors")
                or not candidate.is_file()
            ):
                raise ValueError(t("Sin candidatos de LoRA"))
            return self.process(pr.verify_command(c, candidate))
        if action != "review" and (not self.report or self.reviewed != source(c)):
            raise ValueError(t("Revisar dataset"))
        pr.validate_models(c)

        def progress(done, total):
            self.progress = done, total

        report = pr.inspect_data(c, progress, self.cancel.is_set)
        if report is None or self.cancel.is_set():
            self.result = "cancelled"
            return
        if action == "review":
            self.report = report
            if not report.issues:
                self.reviewed = source(c)
                self.result = "reviewed"
            else:
                self.result = "issues"
            return
        if (
            report.issues
            or not self.report
            or self.reviewed != source(c)
            or report.items != self.report.items
        ):
            self.report = report
            self.reviewed = self.cache_key = None
            raise ValueError(t("Los archivos cambiaron después de la revisión"))
        items = report.items
        plan = pr.validate_settings(c, len(items))
        if action == "cache":
            self.cache_key = None
            if not pr.validate_cache(c, items):
                self.process(pr.prepare_command(c, items))
                c = dict(c, refresh=0)
                if not pr.validate_cache(c, items):
                    raise ValueError(t("Caché pendiente de revisión"))
            self.active = c
            self.cache_key = cache_selection(c)
            self.result = "cached"
            return
        if self.cache_key != cache_selection(c) or c["refresh"]:
            raise ValueError(t("Prepara la caché primero."))
        pr.validate_cache(c, items, plan)
        self.hardware()
        if self.gpu.free is not None and self.gpu.free < pr.resident(c):
            raise ValueError(t("La VRAM disponible cambió durante la revisión. Revisa los recursos."))
        ident = pr.run_id(c)
        folder = pr.LOCAL / "jobs" / ident
        control = folder / "control"
        cmd = pr.train_command(c, items, ident, control)
        pr.save(folder / "profile.toml", c)
        self.control_file = control
        self.process(cmd, pr.RUNS / ident, folder / "profile.toml")

    def process(self, cmd, run=None, profile_file=None):
        env = dict(os.environ, PYTHONPATH="src", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
        env.pop("DW_TOKEN", None)
        with subprocess.Popen(
            cmd,
            cwd=pr.ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=os.name == "posix",
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        ) as process:
            for line in process.stdout:
                line = line.strip()
                if not line:
                    continue
                point = metric(line) if line.startswith("{") else None
                with self.lock:
                    if point:
                        self.points.append(point)
                    else:
                        self.messages.append(line[:2000])
                    if line in ("PAUSED", "PAUSED_MEMORY"):
                        self.paused, self.pending = True, ""
                    if line.startswith("Checkpoint guardado") and self.pending == "save":
                        self.pending = ""
                    if line in ("STOPPED", "STOPPED_WITHOUT_CHECKPOINT"):
                        self.result = "stopped"
                if profile_file and run.is_dir():
                    pr.atomic(run / "profile.toml", profile_file.read_bytes())
                    profile_file = None
            if profile_file and run.is_dir():
                pr.atomic(run / "profile.toml", profile_file.read_bytes())
            if process.wait():
                raise RuntimeError(t("Error · revisa el registro"))
        self.result = self.result or "done"
