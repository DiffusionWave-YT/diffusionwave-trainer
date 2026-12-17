import json
from copy import deepcopy
import math
import os
import re
import shutil
import sys
import tomllib
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import tomli_w

from trainer_app import ROOT, weights
from .i18n import t
from .telemetry import memory_status
from ..geometry import NATIVE, bucket_key, epoch_order
from ..dataset import cache_stamp, inspect_dataset
from ..output import LoraOutput
from .. import phases
from ..adapters import BUFFER_BYTES, LABELS as ADAPTER_LABELS, OSTRIS, adapter_variant
from ..formats import FORMAT, DIT, QWEN, VAE, MODEL_ID, MODELS, AUX
from ..optimization import (ADAM_FIELDS, BNB_MIN_SIZE, CURVES, OPTIMIZERS, SHIFT_DEFAULTS, LORA_DEFAULTS, ShiftSchedule,
                            DEFAULT_LR_FINAL, DW_DEFAULTS, DW_LIMITS, dw_settings, lora_state_bytes,
                            optimization_signature, recipe_signature)
from ..schedule import Numbering, resume_position, schedule

LOCAL = ROOT / "configs" / "local"
PROFILES = ROOT / "profiles" / MODEL_ID
ENGINE = str(Path(sys.executable).with_name("python.exe")) if sys.platform == "win32" else sys.executable
RUNS = ROOT / "runs"
EXPORTS = ROOT / "exports"
OUTPUT = ROOT / "output"
PATH_FIELDS = ("models", "data", "cache", "resume", "stage_source")
PROJ = {name: sum(shape) for name, shape in phases.SHAPES.items()}
COMPONENTS = (
    weights.Component("dit_file", "DiT", DIT, (("layers.0.attention.qkv.weight", (13824, 4608)),), 461),
    weights.Component("text_encoder_file", "Text Encoder · Qwen3-VL 8B", QWEN,
                      (("model.embed_tokens.weight", (151936, 4096)),), 750),
    weights.Component("vae_file", "VAE · FLUX.2", VAE, (("bn.running_mean", (128,)),), 251),
    weights.Component("adapter_file", "Training Adapter", "", optional=True),
)
FILE_DEFAULTS = {s.key: s.default for s in COMPONENTS}


def adapter_name(c):
    return (c["adapter_file"] or AUX[c["adapter"]]) if c["adapter"] else ""


def selectors(c):
    def classify(spec, data, path):
        return {"variant": adapter_variant(data)} if spec.optional else {}
    return weights.choices(local_path(c["models"]), COMPONENTS, dict(c, adapter_file=adapter_name(c)),
                           classify=classify)


def local_path(value):
    return Path(os.path.normpath(ROOT / value))


def relative(value):
    if not value:
        return ""
    try:
        return Path(os.path.relpath(local_path(value), ROOT)).as_posix()
    except ValueError as error:
        raise ValueError(t("Para usar rutas relativas, elige una ubicación en la misma unidad que el entrenador.")) from error


def path_setting(key, value):
    path = relative(value)
    if key == "models" and Path(path) == MODELS.parent:
        return MODELS.as_posix()
    return path


def portable_profile(cfg):
    return dict(cfg, **{key: path_setting(key, cfg[key]) for key in PATH_FIELDS})


def new_profile_path(stem="piloto"):
    path = PROFILES / f"{stem}.toml"
    number = 2
    while path.exists():
        path = PROFILES / f"{stem}-{number}.toml"
        number += 1
    return path


def defaults():
    data = "datasets" if (ROOT / "datasets").is_dir() else "dataset"
    return dict(model_id=MODEL_ID, name="piloto-lora", data=data, models=MODELS.as_posix(),
                cache="cache", include=[], size=0, rank=16, alpha=16.,
                steps=10, epochs=False, batch_size=1, accumulate=4, lr=0.00005, seed=42, save=5,
                repeats=1, save_epochs=True, save_checkpoints=True, prune_checkpoints=False, keep_checkpoints=2,
                stage_final=False, stage_every_save=False, lora_every=10, lora_by_epoch=True,
                optimizer="adamw", lr_curve="constant", warmup=0, lr_end_percent=10, lr_final=DEFAULT_LR_FINAL, shift=1.0,
                clip=1., beta1=.9, beta2=.999, eps=1e-8, decay=0., adapter=0, strength=1.,
                blocks=list(range(34)), projections=list(PROJ), recompute=True,
                resume="", stage_source="", keep_optimizer=False, atol="", rtol="", refresh=0,
                **deepcopy(SHIFT_DEFAULTS), **LORA_DEFAULTS, **FILE_DEFAULTS)


def official_lora(cfg):
    result = defaults()
    for key in ("name", "models", "cache", "data", "include", "dit_file", "text_encoder_file", "vae_file"):
        result[key] = deepcopy(cfg[key])
    result.update(rank=256, alpha=256., batch_size=1, accumulate=48, steps=2500, epochs=False,
                  optimizer="adamw", lr=.00001, lr_curve="constant", warmup=0, beta2=.95,
                  eps=1e-15, decay=0., seed=0, recompute=True, shift=1., shift_curve="constant",
                  timestep_sampling="logit_normal", logit_mean=1., logit_std=1., caption_dropout=.1,
                  ema=True, ema_decay=.999, ema_cpu=True, save=500, save_epochs=False,
                  lora_every=500, lora_by_epoch=False)
    return result


def atomic(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{uuid4().hex}.part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save(path, cfg):
    atomic(path, tomli_w.dumps(portable_profile(cfg)).encode())


def read(path):
    return profile_from_values(tomllib.loads(path.read_text(encoding="utf-8")))


def profile_from_values(values):
    if values.get("model_id", MODEL_ID) != MODEL_ID:
        raise ValueError(t("Este perfil pertenece a otro modelo. Selecciona un perfil de Ideogram 4.6."))
    cfg = defaults()
    for k, value in values.items():
        if k in ("python", "comfy", "comfy_python", "trigger"):
            continue
        if k in DW_LIMITS and type(value) is int:
            value = float(value)
        if k not in cfg or type(cfg[k]) is not type(value):
            raise ValueError(t("Campo de perfil incorrecto: {}", k))
        cfg[k] = value
    if "save_epochs" not in values and "save" in values:
        cfg["save_epochs"] = False
    if cfg["stage_every_save"] and "stage_final" not in values:
        cfg["stage_final"] = True
    if not cfg["save_checkpoints"]:
        cfg["prune_checkpoints"] = False
    if not cfg["save_checkpoints"] or not cfg["stage_final"]:
        cfg["stage_every_save"] = False
    if (any(type(i) is not int for i in cfg["blocks"])
            or any(not isinstance(s, str) for s in cfg["include"] + cfg["projections"])
            or not set(cfg["blocks"]) <= set(range(34)) or not set(cfg["projections"]) <= PROJ.keys()
            or any(len(cfg[k]) != len(set(cfg[k])) for k in ("blocks", "projections"))):
        raise ValueError(t("Bloques o proyecciones inválidos"))
    if cfg["size"] != 0:
        raise ValueError(t("Este perfil solicita reescalado. Usa un perfil de resolución nativa."))
    check_origin(cfg)
    shift_schedule(cfg)
    recipe(cfg)
    if (not 0 <= cfg["seed"] < 2**31
            or cfg["optimizer"] not in OPTIMIZERS or cfg["lr_curve"] not in CURVES
            or not 0 <= cfg["warmup"] <= 10_000_000 or not 0 <= cfg["lr_end_percent"] <= 100
            or cfg["shift"] <= 0
            or not 1 <= cfg["batch_size"] <= 4096 or not 1 <= cfg["accumulate"] <= 4096
            or not 1 <= cfg["rank"] <= 4608
            or any(not 1 <= cfg[k] <= 10_000_000 for k in ("steps", "save", "repeats", "lora_every", "keep_checkpoints"))
            or any(not math.isfinite(v) or (v < 0 and k != "logit_mean") for k, v in cfg.items() if isinstance(v, float))
            or any(cfg[k] == 0 for k in ("eps", "lr", "lr_final", "alpha", "strength", "clip"))
            or max(cfg["beta1"], cfg["beta2"]) >= 1):
        raise ValueError(t("El perfil contiene valores fuera de rango."))
    if cfg["adapter"] not in range(len(AUX)) or cfg["refresh"] not in range(4):
        raise ValueError(t("Selector de perfil inválido"))
    for spec in COMPONENTS:
        if not spec.optional or cfg[spec.key]:
            weights.check_name(cfg[spec.key])
    models = Path(cfg["models"])
    model_root = models.parent if models.parts[-2:] == MODELS.parts else models
    if model_root.is_absolute() and model_root.name == "models" and model_root.parent != ROOT:
        previous = model_root.parent
        if (Path(cfg["cache"]) == previous / "cache" and
                (not models.exists() or any(Path(cfg["data"]).is_relative_to(previous / name)
                                            for name in ("dataset", "datasets")))):
            for key in PATH_FIELDS:
                if cfg[key] and Path(cfg[key]).is_relative_to(previous):
                    cfg[key] = str(Path(cfg[key]).relative_to(previous))
    return portable_profile(cfg)


def inspect_data(cfg, progress=None, cancelled=None):
    return inspect_dataset(local_path(cfg["data"]) if cfg["data"] else "", cfg["include"], t=t,
                           progress=progress, cancelled=cancelled)


def scan(cfg):
    report = inspect_data(cfg)
    return report.items, report.issues


def tokens(bucket):
    return sum(w * h // (1024 if i else 256) for i, (w, h) in enumerate(bucket))


def header(path):
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 0 < length <= 32_000_000:
            raise ValueError(t("Cabecera inválida en {}", path.name))
        data = json.loads(f.read(length))
    data.pop("__metadata__", None)
    if not data or max(t["data_offsets"][1] for t in data.values()) + length + 8 != path.stat().st_size:
        raise ValueError(t("Archivo incompleto: {}", path.name))
    return data


def index_path(cfg, items):
    stamp = cache_stamp(items, local_path(cfg["models"]), ROOT, cfg["text_encoder_file"], cfg["vae_file"])
    suffix = "-dropout" if cfg["caption_dropout"] else ""
    return local_path(cfg["cache"]) / f"index-{stamp}{suffix}.json"


def cache_valid(index, count, detailed=False, cancelled=None, *, dropout=False):
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
        if data["format"] != FORMAT or len(data["examples"]) != count:
            return False
        if data.get("geometry") != NATIVE:
            return False
        base = index.parent.resolve()
        if dropout:
            empty = (base / data["empty_text"]).resolve()
            if not empty.is_relative_to(base) or not empty.is_file():
                return False
            if detailed:
                h = header(empty)["value"]
                if h["dtype"] != "BF16" or len(h["shape"]) != 2 or h["shape"][1] != 53248 or h["shape"][0] < 1:
                    return False
        checked = {}
        for row in data["examples"]:
            if cancelled and cancelled():
                return False
            bucket = bucket_key(row)
            for i, key in enumerate([row["text"], row["target"], *row["refs"]]):
                if key not in checked:
                    p = (base / key).resolve()
                    if not p.is_relative_to(base) or not p.is_file():
                        return False
                    checked[key] = header(p)["value"] if detailed else None
                if detailed:
                    h = checked[key]
                    dims = h["shape"]
                    if h["dtype"] != "BF16" or min(dims) <= 0:
                        return False
                    if i == 0 and (len(dims) != 2 or dims[1] != 53248):
                        return False
                    if i > 0 and (len(dims) != 3 or dims[0] != 128):
                        return False
                    if i > 0 and bucket and (dims[2] * 16, dims[1] * 16) != bucket[i - 1]:
                        return False
        return True
    except (OSError, KeyError, TypeError, ValueError):
        return False


def probe_bytes(index, seed):
    rows = json.loads(index.read_text(encoding="utf-8"))["examples"]
    groups = {}
    for i, row in enumerate(rows):
        if "source_size" in row:
            groups.setdefault(bucket_key(row), []).append(i)
    first = rows[epoch_order(len(rows), groups, seed)[0]]
    context = sum((index.parent / k).stat().st_size for k in [first["text"], *first["refs"]])
    return context + 9 * (index.parent / first["target"]).stat().st_size


def parameters(cfg):
    return len(cfg["blocks"]) * cfg["rank"] * sum(PROJ[k] for k in cfg["projections"])


def optimizer_bytes(cfg):
    n = parameters(cfg)
    if cfg["optimizer"] != "adamw8bit":
        return len(cfg["blocks"]) * lora_state_bytes(cfg, PROJ)
    matrices = [cfg["rank"] * d for k in cfg["projections"] for d in (4608, PROJ[k] - 4608)]
    states = sum(8 * m if m < BNB_MIN_SIZE else 2 * m + 8 * ((m + 255) // 256) for m in matrices)
    return len(cfg["blocks"]) * states + (2048 if n else 0)


def resident(cfg):
    aux = BUFFER_BYTES[cfg["adapter"]]
    ema = 4 * parameters(cfg) if cfg["ema"] and not cfg["ema_cpu"] else 0
    return (9_281_661_568 * 2 + parameters(cfg) * 8 + optimizer_bytes(cfg) + aux + ema) / 2**30


def resources():
    status = memory_status()
    if status is None:
        return ""
    return (t("RAM disponible   {:.1f} de {:.1f} GiB      ·      Disco libre   {:.0f} GiB", status.available / 2 ** 30, status.total / 2 ** 30, shutil.disk_usage(ROOT).free / 2 ** 30))


def dataset_name(cfg, items=(), folders=()):
    source = local_path(cfg["data"])
    if len(cfg["include"]) == 1:
        name = cfg["include"][0]
    elif len(folders) == 1:
        name = folders[0]
    elif items and items[0].get("person") and items[0]["person"] == items[-1].get("person"):
        name = items[0]["person"]
    else:
        name = source.absolute().name
    return name


def lora_output(cfg, items=(), folders=()):
    return LoraOutput.for_model(OUTPUT, MODEL_ID, dataset_name(cfg, items, folders), cfg["lora_by_epoch"])


def recipe(cfg):
    try:
        return recipe_signature(cfg)
    except ValueError as exc:
        raise ValueError(t(str(exc))) from exc


def shift_schedule(cfg):
    try:
        return ShiftSchedule.from_config(cfg)
    except ValueError as exc:
        raise ValueError(t(str(exc))) from exc


def check_origin(cfg):
    if cfg["resume"] and cfg["stage_source"]:
        raise ValueError(t("Elige reanudación exacta o nueva etapa."))
    if cfg["keep_optimizer"] and not cfg["stage_source"]:
        raise ValueError(t("Para conservar el optimizador necesitas un checkpoint completo."))


def new_stage(cfg, path):
    try:
        layout = phases.layout(phases.source_signature(path))
    except ValueError as exc:
        raise ValueError(t(str(exc))) from exc
    return profile_from_values(dict(cfg, **layout, resume="", stage_source=relative(path),
                                    keep_optimizer=False, refresh=0))


def run_schedule(cfg, count):
    check_origin(cfg)
    start = offset = 0
    base = phases.stage_numbering(local_path(cfg["stage_source"])) if cfg["stage_source"] else Numbering()
    if cfg["resume"]:
        path = local_path(cfg["resume"])
        info = json.loads((path / "complete.json").read_text(encoding="utf-8"))
        if info["signature"]["mode"] != "lora" or not (path / "rank-00.pt").is_file():
            raise ValueError(t("Selecciona un checkpoint LoRA completo."))
        if info["signature"].get("repeats", 1) != cfg["repeats"]:
            raise ValueError(t("Para reanudar, conserva las repeticiones por imagen del checkpoint."))
        if (info["signature"].get("microbatch", 1) != cfg["batch_size"]
                or info["signature"]["accumulate"] != cfg["accumulate"]):
            raise ValueError(t("Para reanudar, conserva el tamaño de lote y la acumulación del checkpoint."))
        base = Numbering.from_marker(info)
        start = info["step"] - base.steps
        offset = resume_position(path, info)
    return schedule(count * cfg["repeats"], cfg["batch_size"] * cfg["accumulate"], cfg["steps"], cfg["epochs"],
                    cfg["save"], cfg["save_epochs"], start, offset,
                    lora_every=cfg["lora_every"], lora_by_epoch=cfg["lora_by_epoch"],
                    save_checkpoints=cfg["save_checkpoints"], base=base)


def plan(cfg, count):
    run = run_schedule(cfg, count)
    return run.start, run.steps, run.total


def validate_models(cfg):
    models = local_path(cfg["models"])
    for spec in COMPONENTS:
        if not spec.optional:
            weights.validate(models, spec, cfg[spec.key])
    validate_adapter(cfg)


def validate_adapter(cfg):
    if cfg["adapter"]:
        data = weights.validate(local_path(cfg["models"]), COMPONENTS[-1], adapter_name(cfg))
        try:
            if adapter_variant(data) != cfg["adapter"]:
                raise ValueError()
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(t("El adaptador está incompleto.")) from exc


def validate_settings(cfg, count):
    settings = recipe(cfg)
    shifts = shift_schedule(cfg)
    if not re.fullmatch(r"[\w-]{1,64}", cfg["name"]):
        raise ValueError(t("Usa letras, números, guiones o guiones bajos en el nombre."))
    if not parameters(cfg):
        raise ValueError(t("Selecciona al menos una proyección y un bloque."))
    check_origin(cfg)
    if cfg["stage_source"]:
        current = dict(rank=cfg["rank"], alpha=cfg["alpha"], decay=cfg["decay"],
                       targets=phases.targets(cfg["blocks"], cfg["projections"]))
        if cfg["optimizer"] != "adafactor":
            current.update({k: cfg[k] for k in ADAM_FIELDS})
        current.update(optimization_signature(cfg["optimizer"], cfg["lr_curve"], cfg["warmup"],
                                              cfg["lr_end_percent"], cfg["shift"], cfg["steps"], cfg["lr_final"]))
        try:
            previous = phases.source_signature(local_path(cfg["stage_source"]))
            phases.validate_stage(previous, current, cfg["keep_optimizer"])
            if "weights" in previous and (bool(cfg["adapter"]) != bool(previous.get("adapter"))
                    or (cfg["adapter"] and cfg["strength"] != previous["strength"])):
                raise ValueError("Conserva el DiT y el adaptador de entrenamiento de la etapa anterior.")
        except ValueError as exc:
            raise ValueError(t(str(exc))) from exc
    validate_adapter(cfg)
    run = run_schedule(cfg, count)
    if run.steps <= run.start:
        raise ValueError(t("La duración debe superar el paso guardado ({}).", run.start))
    if not run.lora_saves and not run.save_checkpoints and not cfg["stage_final"]:
        raise ValueError(t("El plan no guarda pesos. Ajusta el intervalo de LoRA o activa los checkpoints."))
    if cfg["warmup"] >= run.steps:
        raise ValueError(t("El calentamiento debe ser menor que el total de actualizaciones."))
    if cfg["resume"]:
        signature = json.loads((local_path(cfg["resume"]) / "complete.json").read_text(encoding="utf-8"))["signature"]
        expected = optimization_signature(cfg["optimizer"], cfg["lr_curve"], cfg["warmup"],
                                          cfg["lr_end_percent"], cfg["shift"], run.steps, cfg["lr_final"])
        keys = ("optimizer", "lr_curve", "lr_steps", "warmup", "lr_end_percent", "lr_final", "shift", "shift_schedule")
        if cfg["lr_curve"] == "exponential":
            keys += ("lr",)
            expected["lr"] = cfg["lr"]
        expected.update(shifts.signature(run.steps))
        if any(signature.get(k) != settings.get(k) for k in
               ("timestep_sampling", "logit_mean", "logit_std", "caption_dropout", "ema_decay", *DW_DEFAULTS)):
            raise ValueError(t("Para reanudar, conserva el muestreo, el descarte y la EMA del checkpoint."))
        if any(signature.get(key) != expected.get(key) for key in keys):
            raise ValueError(t("Para reanudar, conserva el optimizador, la curva de LR y el shift del checkpoint."))
    return run


def storage_counts(cfg, run):
    peak = run.checkpoints
    if cfg["prune_checkpoints"]:
        peak = min(peak, cfg["keep_checkpoints"] + 1)
    candidates = 0
    if cfg["stage_final"]:
        candidates = run.checkpoints if run.save_checkpoints and cfg["stage_every_save"] else 1
    return peak, candidates


def validate_cache(cfg, items, run=None, cancelled=None):
    if not cfg["cache"].strip():
        raise ValueError(t("Selecciona la carpeta de caché."))
    index = index_path(cfg, items)
    valid = not cfg["refresh"] and cache_valid(index, len(items), True, cancelled, dropout=bool(cfg["caption_dropout"]))
    if run is not None:
        if not valid:
            raise ValueError(t("La selección ha cambiado o falta caché. Vuelve a preparar los datos."))
        peak, candidates = storage_counts(cfg, run)
        copies = 2 if cfg["ema"] else 1
        required = peak * (parameters(cfg) * 4 * copies + optimizer_bytes(cfg))
        required += (candidates + copies * len(run.lora_saves)) * 2 * parameters(cfg)
        if candidates:
            required += candidates * probe_bytes(index, cfg["seed"])
        if run.lora_saves:
            conflict = lora_output(cfg, items).conflict(run.lora_saves, include_ema=cfg["ema"])
            if conflict:
                raise ValueError(t("Ya existe {}. Mueve los LoRA anteriores antes de entrenar.", relative(conflict)))
        if shutil.disk_usage(ROOT).free < required + 2**30:
            raise ValueError(t("Espacio insuficiente para los guardados previstos. Revisa los intervalos en Salida."))
    return valid


def prepare_command(cfg, items):
    index = index_path(cfg, items)
    cmd = [ENGINE, "-u", "-m", "ideogram46_trainer.prepare",
           "--data", relative(cfg["data"]), "--cache", relative(index.parent),
           "--reviewed-index", index.name, "--models", relative(cfg["models"]),
           "--text-encoder-file=" + cfg["text_encoder_file"], "--vae-file=" + cfg["vae_file"]]
    cmd.extend(f"--include={name}" for name in cfg["include"])
    if cfg["caption_dropout"]:
        cmd.append("--empty-text")
    if cfg["refresh"]:
        cmd += ["--refresh", ["", "text", "images", "all"][cfg["refresh"]]]
    return list(map(str, cmd))


def run_id(cfg):
    return cfg["name"] + "-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:4]


def train_command(cfg, items, ident, control):
    cmd = [ENGINE, "-u", "-m", "ideogram46_trainer.cli", "lora",
           "--index", relative(index_path(cfg, items)), "--weights", relative(Path(cfg["models"]) / cfg["dit_file"]),
           "--run", relative(RUNS / ident), "--control", relative(control),
           "--repeats", cfg["repeats"], "--steps", plan(cfg, len(items))[1],
           "--recompute" if cfg["recompute"] else "--no-recompute"]
    for key in ("rank", "alpha", "seed", "batch_size", "accumulate", "clip", "lr", "beta1", "beta2", "eps", "decay",
                "optimizer", "lr_curve", "warmup", "shift"):
        if key in ADAM_FIELDS and cfg["optimizer"] == "adafactor":
            continue
        cmd += ["--" + key.replace("_", "-"), cfg[key]]
    if cfg["lr_curve"] == "exponential":
        cmd += ["--lr-final", cfg["lr_final"]]
    else:
        cmd += ["--lr-end-percent", cfg["lr_end_percent"]]
    shifts = shift_schedule(cfg)
    if shifts.curve != "constant":
        cmd += ["--shift-curve", shifts.curve]
        if shifts.curve == "staged":
            for percent, value in shifts.stages:
                cmd += ["--shift-stage", percent, value]
        else:
            cmd += ["--shift-final", shifts.final, "--shift-start-percent", shifts.start,
                    "--shift-end-percent", shifts.end]
    if cfg["timestep_sampling"] == "logit_normal":
        cmd += ["--timestep-sampling", "logit_normal", "--logit-mean", cfg["logit_mean"], "--logit-std", cfg["logit_std"]]
    elif cfg["timestep_sampling"] == "dw_exp":
        cmd += ["--timestep-sampling", "dw_exp"]
        for key, value in dw_settings(cfg).items():
            cmd += ["--" + key.replace("_", "-"), value]
    if cfg["caption_dropout"]:
        cmd += ["--caption-dropout", cfg["caption_dropout"]]
    if cfg["ema"]:
        cmd += ["--ema", "--ema-decay", cfg["ema_decay"]]
        if cfg["ema_cpu"]:
            cmd.append("--ema-cpu")
    if cfg["epochs"]:
        cmd += ["--epochs", cfg["steps"]]
    cmd += ["--lora-every-epochs" if cfg["lora_by_epoch"] else "--lora-every-steps",
            cfg["lora_every"], "--output-name", lora_output(cfg, items).name]
    if cfg["save_checkpoints"]:
        cmd += ["--save-every-epochs" if cfg["save_epochs"] else "--save-every", cfg["save"]]
        if cfg["prune_checkpoints"]:
            cmd += ["--keep-checkpoints", cfg["keep_checkpoints"]]
    else:
        cmd += ["--no-checkpoints"]
    if cfg["stage_final"]:
        cmd += ["--stage-every-save" if cfg["save_checkpoints"] and cfg["stage_every_save"] else "--stage-final"]
    if cfg["adapter"]:
        cmd += ["--adapter", relative(Path(cfg["models"]) / adapter_name(cfg)), "--strength", cfg["strength"]]
    if len(cfg["projections"]) != 5 or len(cfg["blocks"]) != 34:
        cmd += ["--targets"] + [f"lora_unet_layers_{i}_{p}" for i in cfg["blocks"] for p in cfg["projections"]]
    if cfg["resume"]:
        cmd += ["--resume", relative(cfg["resume"])]
    if cfg["stage_source"]:
        cmd += ["--stage-source", relative(cfg["stage_source"])]
        if cfg["keep_optimizer"]:
            cmd.append("--keep-optimizer")
    return list(map(str, cmd))


def verify_command(cfg, candidate):
    numbers = [float(cfg[k].replace(",", ".")) for k in ("atol", "rtol")]
    if any(not math.isfinite(n) or n < 0 for n in numbers):
        raise ValueError(t("Las tolerancias deben ser finitas y no negativas."))
    return [ENGINE, "-u", "-m", "ideogram46_trainer.verify",
            "--base", relative(Path(cfg["models"]) / cfg["dit_file"]), "--candidate", relative(candidate),
            "--atol", str(numbers[0]), "--rtol", str(numbers[1])]
