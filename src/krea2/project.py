from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tomllib

import tomli_w

from trainer_app import ROOT, weights
from ideogram46_trainer.dataset import inspect_dataset
from ideogram46_trainer.gui.project import atomic
from ideogram46_trainer.gui.i18n import t
from ideogram46_trainer.optimization import (CURVES, OPTIMIZERS, SHIFT_DEFAULTS, LORA_DEFAULTS,
                                            ADAM_FIELDS, BELL_DEFAULTS, DW_DEFAULTS, ShiftSchedule, dw_settings, recipe_signature,
                                            lora_state_bytes, optimizer_storage)
from ideogram46_trainer.output import LoraOutput
from ideogram46_trainer.schedule import schedule

ID = "krea2"
PARAMETERS = 12_820_073_036
BLOCK_MATRICES = 6144 * (3*6144 + 2*1536 + 3*16384)
BLOCK_VECTORS = 8*6144 + 256
LAST = 6144 * (64 + 3) + 64
PROJECTIONS = {"attn.wq": 12288, "attn.wk": 7680, "attn.wv": 7680, "attn.wo": 12288, "attn.gate": 12288,
               "mlp.gate": 22528, "mlp.up": 22528, "mlp.down": 22528}
SPECS = (
    weights.Component("dit_file", "DiT", "krea2_raw_bf16.safetensors",
                      (("txtfusion.projector.weight", (1, 12)), ("first.weight", (6144, 64)),
                       ("blocks.27.attn.wq.weight", (6144, 6144)), ("last.linear.weight", (64, 6144))), 430),
    weights.Component("text_encoder_file", "Text Encoder · Qwen3-VL 4B", "qwen3vl_4b_bf16.safetensors",
                      (("model.language_model.embed_tokens.weight", (151936, 2560)),
                       ("model.language_model.layers.35.input_layernorm.weight", (2560,)))),
    weights.Component("vae_file", "VAE · Qwen-Image", "qwen_image_vae.safetensors",
                      (("encoder.conv1.weight", (96, 3, 3, 3, 3)), ("conv1.weight", (32, 32, 1, 1, 1)))),
)


def defaults():
    return dict(model_id=ID, name="krea2", models="models/models_krea2", **{s.key: s.default for s in SPECS},
                data="datasets" if (ROOT / "datasets").is_dir() else "dataset", include=[], cache="cache/krea2",
                full=False, gpus=1, stream=True, ram_blocks=28, recompute=True, rank=16, alpha=16., blocks=list(range(28)),
                projections=list(PROJECTIONS), steps=10, epochs=True, batch_size=1, accumulate=1, repeats=1,
                optimizer="adamw", lr=.00005, lr_curve="constant", lr_final=.000005, warmup=0, lr_end_percent=10,
                seed=42, beta1=.9, beta2=.999, eps=1e-8, decay=0., clip=1., shift=1., **deepcopy(SHIFT_DEFAULTS),
                **LORA_DEFAULTS, refresh=0, resume="", save=5, save_epochs=True, save_checkpoints=True,
                prune_checkpoints=False, keep_checkpoints=2, lora_every=1, lora_by_epoch=True)


def local(name, base=None):
    base = (base or ROOT).resolve()
    if not name or Path(name).is_absolute() or Path(name).drive or ".." in Path(name).parts:
        raise ValueError("Krea 2 · ruta relativa / relative path")
    p = (base / name).resolve()
    if not p.is_relative_to(base) or not p.is_relative_to(ROOT.resolve()):
        raise ValueError(t("Ruta fuera del proyecto."))
    return p


def rel(path):
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def config(values):
    c = defaults()
    legacy = {"name", "model_id", "models", *(s.key for s in SPECS)}
    if isinstance(values, dict) and values.keys() != legacy and "ram_blocks" not in values:
        values = dict(values, ram_blocks=c["ram_blocks"])
    if isinstance(values, dict) and values.keys() == c.keys() - DW_DEFAULTS.keys() and values.get("timestep_sampling") != "dw_exp":
        values = dict(values, **DW_DEFAULTS)
    if isinstance(values, dict) and values.keys() == c.keys() - BELL_DEFAULTS.keys() and values.get("dw_shape") != "bell":
        values = dict(values, **BELL_DEFAULTS)
    if not isinstance(values, dict) or values.keys() not in (legacy, c.keys()) or values["model_id"] != ID:
        raise ValueError("Krea 2 · perfil no válido / invalid profile")
    for k, v in values.items():
        if type(c[k]) is float and type(v) is int:
            v = float(v)
        if type(v) is not type(c[k]) or (isinstance(v, float) and not math.isfinite(v)):
            raise ValueError(k)
        c[k] = v
    if not re.fullmatch(r"[\w-]{1,64}", c["name"]):
        raise ValueError(t("Usa letras, números, guiones o guiones bajos en el nombre."))
    for k in ("data", "cache", "models"):
        c[k] = rel(local(c[k]))
    for spec in SPECS:
        weights.path_for(local(c["models"]), c[spec.key])
    if len(c["include"]) > 1:
        raise ValueError("Krea 2 · dataset")
    for name in c["include"]:
        weights.check_name(name, True)
        local(name, local(c["data"]))
    if c["resume"]:
        cp = local(c["resume"])
        if cp.parent.parent.parent != local("runs/krea2") or cp.parent.name != "checkpoints" or not re.fullmatch(r"step-\d+", cp.name):
            raise ValueError("Krea 2 · checkpoint")
    if (any(type(i) is not int or i not in range(28) for i in c["blocks"])
            or any(type(p) is not str or p not in PROJECTIONS for p in c["projections"])
            or any(len(set(c[k])) != len(c[k]) for k in ("blocks", "projections"))
            or any(not 1 <= c[k] <= 10**7 for k in ("steps", "repeats", "save", "lora_every", "keep_checkpoints"))
            or not 1 <= c["gpus"] <= 28 or not 1 <= c["ram_blocks"] <= 28 or not 1 <= c["rank"] <= 1536
            or not 1 <= c["batch_size"] <= 4096 or not 1 <= c["accumulate"] <= 4096
            or c["optimizer"] not in OPTIMIZERS or c["lr_curve"] not in CURVES or c["refresh"] not in range(4)
            or not 0 <= c["seed"] < 2**31 or not 0 <= c["lr_end_percent"] <= 100 or not 0 <= c["warmup"] <= 10**7
            or min(c[k] for k in ("lr", "lr_final", "clip", "eps", "alpha")) <= 0 or c["decay"] < 0
            or not all(0 <= c[k] < 1 for k in ("beta1", "beta2"))):
        raise ValueError(t("El perfil contiene valores fuera de rango."))
    ShiftSchedule.from_config(c)
    recipe_signature(c)
    if c["full"]:
        c.update(stream=False, ema=False)
    if c["stream"] and not c["recompute"]:
        raise ValueError("Krea 2 · CPU offload requires Gradient Checkpointing")
    return c


def read(path):
    return config(tomllib.loads(path.read_text(encoding="utf-8")))


def save(path, c):
    atomic(path, tomli_w.dumps(config(c)).encode())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def weight(c, key):
    return weights.path_for(local(c["models"]), c[key])


def validate_models(c):
    for spec in SPECS:
        data = weights.validate(local(c["models"]), spec, c[spec.key])
        if any(v.get("dtype") not in ("BF16", "F16", "F32") for v in data.values()):
            raise ValueError(f"{spec.label} · BF16 / FP16 / FP32")


def source(c):
    return (c["models"], *(c[s.key] for s in SPECS), c["data"], tuple(c["include"]))


def review(c, progress=None, cancelled=None):
    validate_models(c)
    report = inspect_dataset(local(c["data"]), c["include"], progress=progress, cancelled=cancelled, t=t)
    if report is None or report.issues:
        return report
    stamp = {}
    for spec in SPECS:
        path = weight(c, spec.key)
        stat = path.stat()
        stamp[spec.key] = (rel(path), stat.st_size, stat.st_mtime_ns)
    report.encoder_keys = {k: digest(["k2-cache-v1", v]) for k, v in stamp.items() if k != "dit_file"}
    for row in report.items:
        row["target"] = rel(Path(row["target"]))
    report.key = digest(["k2-v1", stamp, report.items])
    return report


def block_device(index, gpus):
    return index * gpus // 28


def count(c):
    return PARAMETERS if c["full"] else len(c["blocks"]) * c["rank"] * sum(PROJECTIONS[p] for p in c["projections"])


def full_memory(c, *, state_only=False):
    block = BLOCK_MATRICES + BLOCK_VECTORS
    text_block = 5*(2560+2560) + 3*(2560+6912) + 2*2560 + 256
    first_factors = (4*text_block + 12+1 + 11*6144 + 2560 + (64+6144) + (2560+6144)
                     + 2*(6144+6144) + (256+6144) + (6144+6*6144))
    last_factors = 2*(6144+64) + 2+6144
    block_factors = sum(PROJECTIONS.values()) + BLOCK_VECTORS

    def size(n, factors):
        return optimizer_storage(c, n, factors) + (0 if state_only else 8*n)

    sizes = [0] * c["gpus"]
    sizes[0] = size(PARAMETERS - 28*block - LAST, first_factors)
    sizes[-1] += size(LAST, last_factors)
    for i in range(28):
        sizes[block_device(i, len(sizes))] += size(block, block_factors)
    return sizes


def optimizer_bytes(c):
    if c["full"]:
        return sum(full_memory(c, state_only=True))
    return len(c["blocks"]) * lora_state_bytes(c, PROJECTIONS)


def lora_layout(c):
    sizes = [0] * c["gpus"]
    first_vectors = 11*6144 + 4*(2*2560 + 256) + 2560
    sizes[0] = 2 * (PARAMETERS - 28*(BLOCK_MATRICES + BLOCK_VECTORS) - LAST + first_vectors)
    sizes[-1] += 2 * (LAST + 6144 + 64)
    train_bytes = 8 + (4 if c["ema"] and not c["ema_cpu"] else 0)
    adapter = c["rank"] * sum(PROJECTIONS[p] for p in c["projections"]) * train_bytes + lora_state_bytes(c, PROJECTIONS)
    resident = [[] for _ in sizes]
    for i in range(28):
        gpu = block_device(i, len(sizes))
        resident[gpu].append(i)
        sizes[gpu] += 2*BLOCK_MATRICES + 4*BLOCK_VECTORS + (adapter if i in c["blocks"] else 0)
    offloaded = set()
    if c["stream"] and not c["full"]:
        for _ in range(c["ram_blocks"]):
            gpu = max((j for j, blocks in enumerate(resident) if blocks), key=sizes.__getitem__)
            offloaded.add(resident[gpu].pop())
            sizes[gpu] -= 2*BLOCK_MATRICES
    return offloaded, sizes


def output(c):
    name = c["include"][0] if c["include"] else local(c["data"]).name
    return LoraOutput.for_model(local("output"), ID, name, c["lora_by_epoch"], full=c["full"])


def plan(c, report):
    ignored = {"name", "resume", "cache", "refresh", "recompute", "stream", "ram_blocks", "ema_cpu",
               "save", "save_epochs", "save_checkpoints", "prune_checkpoints", "keep_checkpoints",
               "lora_every", "lr_end_percent" if c["lr_curve"] == "exponential" else "lr_final"}
    if c["full"]:
        ignored.update(("blocks", "projections", "rank", "alpha"))
    if c["optimizer"] == "adafactor":
        ignored.update(ADAM_FIELDS)
    if c["timestep_sampling"] == "dw_exp":
        ignored.update(DW_DEFAULTS.keys() - dw_settings(c).keys())
        ignored.update(("logit_mean", "logit_std"))
    else:
        ignored.update(DW_DEFAULTS)
    signature = digest([report.key, {k: v for k, v in c.items() if k not in ignored}])
    start = offset = 0
    if c["resume"]:
        cp = local(c["resume"])
        marker = json.loads(local("complete.json", cp).read_text(encoding="utf-8"))
        if marker["signature"] != signature or not local("rank-00.pt", cp).is_file():
            raise ValueError("Krea 2 · checkpoint incompatible / incompatible checkpoint")
        start, offset = marker["step"], marker["position"]
    run = schedule(len(report.items)*c["repeats"], c["batch_size"]*c["accumulate"], c["steps"], c["epochs"],
                   c["save"], c["save_epochs"], start, offset, lora_every=c["lora_every"],
                   lora_by_epoch=c["lora_by_epoch"], save_checkpoints=c["save_checkpoints"])
    if not count(c) or run.steps <= max(c["warmup"], start) or not run.lora_saves:
        raise ValueError("Krea 2 · revisa bloques, duración, warmup y guardado / check blocks, duration, warmup and saves")
    return run, signature


def estimated_storage(c, run):
    copies = run.checkpoints
    if c["prune_checkpoints"]:
        copies = min(copies, c["keep_checkpoints"] + 1)
    state = 3*count(c) if c["optimizer"] == "adamw8bit" else optimizer_bytes(c)
    checkpoint = 4*count(c)*(1+c["ema"]) + state
    return 2*count(c)*len(run.lora_saves)*(1+c["ema"]) + checkpoint*copies


def check_space(c, run):
    out = output(c)
    conflict = out.conflict(run.lora_saves, include_ema=c["ema"])
    if conflict:
        raise ValueError(f"El archivo ya existe / File already exists · {rel(conflict)}")
    required = estimated_storage(c, run)
    if required + 256*2**20 > shutil.disk_usage(ROOT).free:
        raise ValueError(f"Krea 2 · espacio estimado / estimated space · {required / 2**30:.1f} GiB")
