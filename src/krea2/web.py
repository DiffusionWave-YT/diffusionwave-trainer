import json
from uuid import uuid4

from trainer_app import weights
from trainer_app.icons import ICONS
from trainer_app.presets import initial_profile
from ideogram46_trainer.web import Trainer, child, metric
from ideogram46_trainer.gui.project import ENGINE
from ideogram46_trainer.gui.i18n import t, EN
from ideogram46_trainer.optimization import OPTIMIZERS, ShiftSchedule, lr_preview, noise_distribution
from . import project as pr
from .cache import ready


def history():
    result = []
    for path in sorted(pr.local("runs/krea2").glob("*/profile.toml"), key=lambda p: p.stat().st_mtime, reverse=True):
        folder = path.parent
        if folder.is_symlink() or not (folder / "config.json").is_file():
            continue
        result.append(dict(name=folder.name, profile=True, candidates=[], checkpoints=[
            pr.rel(p.parent) for p in sorted(folder.glob("checkpoints/*/complete.json"), reverse=True)
            if (p.parent / "rank-00.pt").is_file()]))
    return result


def cache_key(c, report):
    return report.key, c["cache"], bool(c["caption_dropout"])


class KreaTrainer(Trainer):
    def summary(self, c, show_files):
        report = self.report if self.reviewed == pr.source(c) else None
        out = pr.output(c)
        params = pr.count(c)
        optimizer = pr.optimizer_bytes(c)
        offloaded, sizes = (set(), pr.full_memory(c)) if c["full"] else pr.lora_layout(c)
        info = dict(count=len(report.items) if report else 0, dataset=out.name, directory=pr.rel(out.folder),
                    parameters=params, vram=round(sum(sizes)/2**30, 2),
                    ram_weights=round(len(offloaded)*2*pr.BLOCK_MATRICES/2**30, 2),
                    optimizer_mb=round(optimizer/2**20, 1), cached=False,
                    gpu_base=[round(n/2**30, 2) for n in sizes])
        if show_files:
            info.update(selectors=weights.choices(pr.local(c["models"]), pr.SPECS, c), weights={})
        if not report:
            return info
        info.update(cached=self.cache_key == cache_key(c, report) and not c["refresh"], buckets=len(report.groups),
                    tokens=max(w*h//256 for ((w,h),) in report.groups))
        try:
            run, _ = pr.plan(c, report)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            return dict(info, problem=str(exc))
        shifts = ShiftSchedule.from_config(c)
        return dict(info, steps=run.steps, total=run.total, epoch_size=run.epoch_size, start=run.start,
                    disk_gib=round(pr.estimated_storage(c, run)/2**30, 2),
                    checkpoints=run.checkpoints, saves=len(run.lora_saves), next_file=out.file(run.lora_saves.start).name,
                    next_ema_file=out.averaged().file(run.lora_saves.start).name if c["ema"] else "",
                    shift_preview=shifts.preview(run.steps), noise_bins=noise_distribution(c, shifts, run.steps),
                    curve=lr_preview(c, run.steps))

    def api(self, action, body):
        if action in ("hardware", "folders", "status", "control", "issues"):
            return super().api(action, body)
        profiles = pr.local("profiles/krea2")
        if action == "init":
            base = initial_profile(pr)
            return dict(cfg=self.active or base, defaults=base, icons=ICONS, en=EN,
                        optimizers=OPTIMIZERS, projections=list(pr.PROJECTIONS), revision=self.revision,
                        job=self.job, busy=self.busy)
        if action == "profiles":
            return sorted(p.name for p in profiles.glob("*.toml") if p.is_file() and not p.is_symlink())
        if action == "history":
            return history()
        if action == "metrics":
            path = pr.local("metrics.jsonl", child(pr.local("runs/krea2"), body["name"]))
            with path.open(encoding="utf-8") as stream:
                return [p for line in stream if (p := metric(line)) is not None]
        if action == "open" and body.get("run"):
            return pr.read(pr.local("profile.toml", child(pr.local("runs/krea2"), body["run"])))
        if action in ("save", "open"):
            name = body["name"]
            if not isinstance(name, str) or not name.removesuffix(".toml").strip(". ") or len(name) > 180:
                raise ValueError(t("Nombre no válido."))
            path = child(profiles, name if name.endswith(".toml") else name + ".toml")
            if action == "open":
                return pr.read(path)
            if path.exists() and not body.get("overwrite"):
                raise ValueError(t("El perfil ya existe."))
            pr.save(path, body["cfg"])
            return dict(name=path.name)
        c = pr.config(body["cfg"])
        if action == "summary":
            return self.summary(c, body.get("weights", True))
        if action == "models":
            pr.validate_models(c)
            return True
        if action == "files":
            return pr.output(c).files()
        if action == "review":
            return self.start_job(action, c, body)
        if action in ("settings", "cache", "train"):
            if not self.report or self.reviewed != pr.source(c):
                raise ValueError(t("Revisar dataset"))
            plan, _ = pr.plan(c, self.report)
            if action == "settings":
                return True
            if action == "train":
                pr.check_space(c, plan)
            return self.start_job(action, c, body)
        raise ValueError("Krea 2 · unknown action")

    def execute(self, action, c, body):
        def progress(done, total):
            self.progress = done, total
        current = pr.review(c, progress, self.cancel.is_set)
        if not current or self.cancel.is_set():
            self.result = "cancelled"
            return
        if action == "review":
            self.report = current
            if current.issues:
                self.result = "issues"
            else:
                self.reviewed, self.result = pr.source(c), "reviewed"
            return
        if current.issues or not self.report or current.key != self.report.key:
            self.report, self.reviewed, self.cache_key = current, None, None
            raise ValueError(t("Los archivos cambiaron después de la revisión"))
        folder = pr.local("configs/local/jobs/krea2-" + uuid4().hex)
        path = folder / "profile.toml"
        cmd = [ENGINE, "-u", "-m", "krea2.worker", action, pr.rel(path), "--reviewed", current.key]
        if action == "cache":
            self.cache_key = None
            if c["refresh"] or not ready(c, current):
                pr.save(path, c)
                self.process(cmd)
            if not ready(c, current):
                raise ValueError(t("Caché pendiente de revisión"))
            self.active = dict(c, refresh=0)
            self.cache_key = cache_key(c, current)
            self.result = "cached"
        else:
            if c["refresh"] or self.cache_key != cache_key(c, current) or not ready(c, current):
                self.cache_key = None
                raise ValueError(t("Prepara la caché primero."))
            pr.save(path, c)
            self.control_file = folder / "control"
            self.process(cmd + ["--control", pr.rel(self.control_file)])
