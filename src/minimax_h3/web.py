from importlib.util import find_spec
import json
from uuid import uuid4

from trainer_app.presets import initial_profile

from ideogram46_trainer.web import Trainer, child, metric
from ideogram46_trainer.gui.project import ENGINE, LOCAL
from ideogram46_trainer.gui.i18n import t
from ideogram46_trainer.optimization import OPTIMIZERS, lr_preview
from . import project as pr
from .dataset import Report, ready, review
from .audio import repair
from .geometry import FPS, TARGET_FRAMES, REFERENCE_FRAMES, bucket_rows


def source(c):
    return (c["models"], c["data"], tuple(c["include"]), c["mode"], pr.native(c), tuple(pr.selected(c).items()))


def profile(name):
    path = child(pr.PROFILES, name)
    if not path.name.endswith(".toml"):
        path = child(pr.PROFILES, name + ".toml")
    if not path.stem.strip(". ") or len(path.name) > 180 or not path.is_relative_to(pr.ROOT.resolve()):
        raise ValueError("MiniMax H3 · profile")
    return path


def history():
    result = []
    for path in sorted(pr.RUNS.glob("*/profile.toml"), key=lambda p: p.stat().st_mtime, reverse=True):
        folder = path.parent
        if not (folder / "config.json").is_file():
            continue
        full = json.loads((folder / "config.json").read_text(encoding="utf-8")).get("full")
        result.append(dict(name=folder.name, profile=not full, candidates=[], checkpoints=[] if full else [
            pr.rel(p.parent) for p in sorted(folder.glob("checkpoints/*/complete.json"), reverse=True)
            if (p.parent / "rank-00.pt").is_file()]))
    return result


class H3Trainer(Trainer):
    audio_failed = 0

    def status(self, cursor):
        result = super().status(cursor)
        result["dataset_only"] = bool(self.report and not self.report.weights)
        result["audio_failed"] = self.audio_failed if self.job == "audio" else 0
        if self.job == "audio" and not self.busy and self.report and self.audio_failed:
            result["audio_errors"] = self.report.issues[:10]
        result["audio_pending"] = len(self.report.repairs) if self.report and self.result == "issues" else 0
        result["audio_corrected"] = self.report.corrected if self.report else 0
        return result

    def report_for(self, c):
        return self.report if self.reviewed == source(c) else None

    def summary(self, c, weights):
        report = self.report_for(c)
        items = report.items if report else []
        n = pr.params(c)
        out = pr.output(c)
        sizes = pr.inventory(c) if weights else {}
        rows = bucket_rows(items)
        info = dict(count=len(items), dataset=out.name, directory=pr.rel(out.folder), parameters=n,
                    optimizer_mb=round(pr.optimizer_bytes(c) / 2**20, 1),
                    weights=sizes if weights else None, components=pr.components(c), native_files=pr.selected(c) if pr.native(c) else {},
                    selectors=pr.selectors(c) if weights else None,
                    dataset_only=bool(report and not report.weights), buckets=len(rows), bucket_rows=rows,
                    tokens=max((row["tokens"] for row in rows), default=0),
                    cached=bool(report and report.weights and self.cache_key == (report.key, c["cache"]) and not c["refresh"]))
        if not items or info["dataset_only"]:
            return info
        try:
            run, _ = pr.plan(c, len(items), report.key)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return dict(info, problem=str(exc))
        info.update(steps=run.steps, start=run.start, total=run.total, epoch_size=run.epoch_size,
                    checkpoints=run.checkpoints, saves=len(run.lora_saves), next_file=out.file(run.lora_saves.start).name,
                    curve=lr_preview(c, run.steps))
        return info

    def api(self, action, body):
        if action in ("status", "control", "hardware", "folders", "issues"):
            return super().api(action, body)
        if action == "init":
            from trainer_app.icons import ICONS
            from ideogram46_trainer.gui.i18n import EN
            base = initial_profile(pr)
            return dict(icons=ICONS, en=EN, job=self.job, busy=self.busy, revision=self.revision,
                        cfg=self.active or base, defaults=base, modes=pr.MODES, optimizers=OPTIMIZERS,
                        video_rules=dict(fps=FPS, target=TARGET_FRAMES, reference=REFERENCE_FRAMES),
                        projections=list(pr.PROJ), weights=pr.components(self.active or base), profiles=self.api("profiles", {}))
        if action == "profiles":
            return sorted(p.name for p in pr.PROFILES.glob("*.toml"))
        if action == "history":
            return history()
        if action == "metrics":
            path = pr.local("metrics.jsonl", child(pr.RUNS, body["name"]))
            with path.open(encoding="utf-8") as stream:
                return [point for line in stream if (point := metric(line)) is not None]
        if action == "open":
            path = pr.local("profile.toml", child(pr.RUNS, body["run"])) if body.get("run") else profile(body["name"])
            return pr.read(path)
        c = pr.config(body["cfg"])
        if action == "audio":
            if (self.busy or self.job != "review" or self.result != "issues" or not self.report
                    or not self.report.repairs or not self.active or source(c) != source(self.active)
                    or body.get("revision") != self.revision):
                raise ValueError(t("Revisar dataset"))
            self.audio_failed = 0
            return self.start_job(action, c, body)
        if action == "refpreset" and pr.native(c) and not c["resume"] and not self.busy:
            base = initial_profile(pr)
            keys = ("rank", "alpha", "batch_size", "accumulate", "optimizer", "lr", "lr_curve", "warmup",
                    "stream", "recompute", "gpus", "adapter_strength")
            return pr.config(dict(c, **{key: base[key] for key in keys}))
        if action == "save":
            path = profile(body["name"])
            if path.exists() and not body.get("overwrite"):
                raise ValueError(t("El perfil ya existe."))
            pr.save(path, c)
            return dict(name=path.name)
        if action == "files":
            return pr.output(c).files(include_ema=False)
        if action == "summary":
            return self.summary(c, body.get("weights"))
        if action == "review" and body.get("dataset_only") is True:
            if not find_spec("av"):
                raise ValueError("Ejecuta el instalador / Run installer · av")
            return self.start_job(action, c, body)
        if action in ("models", "review", "cache", "train"):
            missing = [m for m in ("av", "diffusers", "transformers", "accelerate", "torchvision") if not find_spec(m)]
            if missing:
                raise ValueError("Ejecuta el instalador / Run installer · " + ", ".join(missing))
            pr.inventory(c, True)
            if action == "models":
                return True
            return self.start_job(action, c, body)
        if action == "settings":
            report = self.report_for(c)
            if not report or not report.weights:
                raise ValueError(t("Revisar dataset"))
            pr.plan(c, len(report.items), report.key)
            return True
        raise ValueError("MiniMax H3 · unknown operation")

    def execute(self, action, c, body):
        if action == "audio":
            report = self.report
            self.reviewed = self.cache_key = None

            def audio_progress(done, total, failed):
                self.audio_failed = failed
                self.progress = done, total

            failures = repair(report.repairs, audio_progress, self.cancel.is_set)
            self.report = Report([], failures, "", report.weights)
            self.result = "cancelled" if self.cancel.is_set() else "audio_done"
            return
        previous = self.report_for(c)
        def progress(done, total):
            self.progress = done, total
        if action != "review" and (not previous or not previous.weights):
            raise ValueError(t("Revisar dataset"))
        current = review(c, progress, self.cancel.is_set,
                         dataset_only=action == "review" and body.get("dataset_only") is True)
        if not current or self.cancel.is_set():
            self.result = "cancelled"
            return
        if action == "review":
            self.reviewed = self.cache_key = None
            self.report = current
            if current.issues:
                self.result = "issues"
            else:
                self.reviewed, self.result = source(c), "reviewed"
            return
        if current.issues or not previous or previous.key != current.key:
            self.report, self.reviewed, self.cache_key = current, None, None
            if current.issues:
                self.result = "issues"
            raise ValueError(t("Los archivos cambiaron después de la revisión"))
        plan, _ = pr.plan(c, len(current.items), current.key)
        folder = LOCAL / "jobs" / ("h3-" + uuid4().hex)
        path = folder / "profile.toml"
        cmd = [ENGINE, "-u", "-m", "minimax_h3.worker", action, pr.rel(path), "--reviewed", current.key]
        if action == "train":
            if c["refresh"] or self.cache_key != (current.key, c["cache"]) or not ready(c, current):
                self.cache_key = None
                raise ValueError(t("Prepara la caché primero."))
            pr.check_space(c, plan)
            pr.save(path, c)
            self.control_file = folder / "control"
            self.process(cmd + ["--control", pr.rel(self.control_file)])
        else:
            self.cache_key = None
            if c["refresh"] or not ready(c, current):
                pr.save(path, c)
                self.process(cmd)
            if not ready(c, current):
                raise ValueError(t("Caché pendiente de revisión"))
            self.active = dict(c, refresh=0)
            self.cache_key = current.key, c["cache"]
            self.result = "cached"
