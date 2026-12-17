import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tomllib

import tomli_w

from trainer_app import ROOT, weights
from ideogram46_trainer.gui.project import atomic
from ideogram46_trainer.optimization import ADAM_FIELDS, CURVES, DEFAULT_LR_FINAL, OPTIMIZERS, optimizer_storage
from ideogram46_trainer.output import LoraOutput
from ideogram46_trainer.schedule import schedule

ID = "minimax_h3"
PROFILES = ROOT / "profiles" / ID
RUNS = ROOT / "runs" / ID
ANCHORS = {"i2va": ("first",), "first": ("first",), "last": ("last",), "both": ("first", "last")}
MODES = ("t2va", *ANCHORS, "ref2va")
PROJ = {"qkv": 3 * (5376 + 7168), "out": 7168 + 5376,
        "fc1": 5376 + 28672, "fc2": 14336 + 5376}
VERSION = "h3-native-av-v1"
ASSETS = Path(__file__).parent / "assets"
NATIVE = {
    "transformer_ref": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "text_encoder": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    "vae": "minimax_h3_video_vae_fp16.safetensors",
    "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
    "adapter_v3": "minimax_h3_ref2va_training_adapter_v3.safetensors",
}


LABELS = {"transformer_ref": "DiT · Ref2VA", "transformer": "DiT · FL2VA",
          "text_encoder": "Text Encoder · Qwen3-VL", "vae": "VAE · Video",
          "audio_vae": "VAE · Audio", "adapter_v3": "Training Adapter · Ref2VA v3"}
MARKERS = {"transformer_ref": ("adaln_t_table", (1025, 8)),
           "text_encoder": ("model.embed_tokens.weight", (151936, 5120)),
           "vae": ("latents_mean", (24,)), "audio_vae": ("latents_mean", (32,)),
           "adapter_v3": ("diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight", (32, 5376))}
NATIVE_SPECS = {k: weights.Component(k + "_file", LABELS[k], name, (MARKERS[k],)) for k, name in NATIVE.items()}
FOLDER_SPECS = {k: weights.Component(k + "_folder", label, k, directory=True)
                for k, label in LABELS.items() if k != "adapter_v3"}
FILE_DEFAULTS = {s.key: s.default for s in (*NATIVE_SPECS.values(), *FOLDER_SPECS.values())}


def native(c):
    return c["mode"] == "ref2va" and c.get("ref_format") == "convrot"


def defaults():
    return dict(model_id=ID, name="h3-lora", mode="t2va", data="datasets" if (ROOT / "datasets").is_dir() else "dataset",
                models="models/minimax_h3", cache="cache/minimax_h3", include=[], resume="", refresh=0,
                ref_format="convrot", adapter_strength=1.,
                blocks=list(range(50)), projections=["qkv", "out"], rank=16, alpha=16.,
                steps=10, epochs=True, repeats=1, batch_size=1, accumulate=4, seed=42,
                save=5, save_epochs=True, save_checkpoints=True, keep_checkpoints=2, prune_checkpoints=False,
                lora_every=1, lora_by_epoch=True, optimizer="adamw", lr=0.00005, lr_curve="constant",
                warmup=0, lr_end_percent=10, lr_final=DEFAULT_LR_FINAL, beta1=.9, beta2=.999, eps=1e-8, decay=0., clip=1.,
                shift=12., audio_shift=3., audio_weight=1., recompute=True, stream=True, gpus=1, **FILE_DEFAULTS)


def local(value, base=None):
    if base is None:
        base = ROOT
    if not value or Path(value).is_absolute() or Path(value).drive or ".." in Path(value).parts:
        raise ValueError("Ruta relativa no válida / Invalid relative path")
    path = (base / value).resolve()
    if not path.is_relative_to(base.resolve()) or not path.is_relative_to(ROOT.resolve()):
        raise ValueError("Ruta fuera del proyecto / Path outside project")
    return path


def rel(path):
    return path.relative_to(ROOT.resolve()).as_posix()


def config(values):
    ref = defaults()
    if isinstance(values, dict) and not values.keys() & FILE_DEFAULTS.keys():
        values = dict(values, **FILE_DEFAULTS)
    if isinstance(values, dict) and "lr_final" not in values and values.get("lr_curve") != "exponential":
        values = dict(values, lr_final=ref["lr_final"])
    if isinstance(values, dict) and not {"ref_format", "adapter_strength"}.intersection(values):
        values = dict(values, ref_format="diffusers", adapter_strength=1.)
    if not isinstance(values, dict) or set(values) != set(ref) or values["model_id"] != ID:
        raise ValueError("Perfil MiniMax H3 incompleto / Invalid MiniMax H3 profile")
    c = values.copy()
    for key, default in ref.items():
        if type(default) is float and type(c[key]) is int:
            c[key] = float(c[key])
        v = c[key]
        if type(v) is not type(default) or (type(v) is float and (not math.isfinite(v) or (v < 0 and key != "adapter_strength"))):
            raise ValueError(key)
    for k in ("models", "data", "cache"):
        c[k] = rel(local(c[k]))
    for spec in (*NATIVE_SPECS.values(), *FOLDER_SPECS.values()):
        weights.check_name(c[spec.key], spec.directory)
    if c["resume"]:
        p = local(c["resume"])
        if not p.is_relative_to(RUNS.resolve()) or p.parent.parent.parent != RUNS.resolve() or p.parent.name != "checkpoints":
            raise ValueError("Checkpoint H3")
    if (len(c["include"]) > 1 or any(not isinstance(n, str) or not n or Path(n).name != n for n in c["include"])
            or any(type(i) is not int or i not in range(50) for i in c["blocks"])
            or any(type(p) is not str or p not in PROJ for p in c["projections"])
            or any(len(c[k]) != len(set(c[k])) for k in ("blocks", "projections"))
            or c["ref_format"] not in ("convrot", "diffusers")
            or c["mode"] not in MODES or c["optimizer"] not in OPTIMIZERS or c["lr_curve"] not in CURVES
            or not 0 <= c["seed"] < 2**31 or not 0 <= c["warmup"] <= 10**7
            or not 0 <= c["lr_end_percent"] <= 100 or c["refresh"] not in (0, 1)
            or not 1 <= c["rank"] <= 1024 or not 1 <= c["gpus"] <= 50
            or not 1 <= c["batch_size"] <= 128 or not 1 <= c["accumulate"] <= 4096
            or any(not 1 <= c[k] <= 10**7 for k in ("steps", "repeats", "save", "keep_checkpoints", "lora_every"))
            or min(c[k] for k in ("alpha", "eps", "lr", "lr_final", "shift", "audio_shift", "clip")) <= 0
            or max(c["beta1"], c["beta2"]) >= 1):
        raise ValueError("Revisa los parámetros H3 / Check H3 settings")
    return c


def read(path):
    return config(tomllib.loads(path.read_text(encoding="utf-8")))


def save(path, c):
    atomic(path, tomli_w.dumps(config(c)).encode())


def variant(c):
    return "transformer_ref" if c["mode"] == "ref2va" else "transformer"


def components(c):
    if native(c):
        return [*NATIVE, "processor"]
    return [variant(c), "text_encoder", "tokenizer", "processor", "vae", "audio_vae"]


def selected(c):
    specs = NATIVE_SPECS if native(c) else FOLDER_SPECS
    return {name: c[specs[name].key] for name in components(c) if name in specs}


def selectors(c):
    specs = NATIVE_SPECS if native(c) else FOLDER_SPECS
    def classify(spec, data, path):
        if not spec.directory:
            return {}
        prefix = "model" if spec.default == "text_encoder" else "diffusion_pytorch_model"
        if not any((path / (prefix + ext)).is_file() for ext in (".safetensors", ".safetensors.index.json")):
            return None
        config_file = local("config.json", path)
        if config_file.stat().st_size > 2_000_000:
            return None
        meta = json.loads(config_file.read_text(encoding="utf-8"))
        expected = {"transformer": "MiniMaxH3Transformer3DModel", "transformer_ref": "MiniMaxH3Transformer3DModel",
                    "vae": "AutoencoderKLMiniMaxH3", "audio_vae": "AutoencoderKLMiniMaxH3Audio"}
        if spec.default == "text_encoder":
            return {} if isinstance(meta, dict) else None
        return {} if isinstance(meta, dict) and meta.get("_class_name") == expected[spec.default] else None
    return weights.choices(local(c["models"]), [specs[k] for k in selected(c)], c, classify=classify)


def component_path(c, name):
    spec = (NATIVE_SPECS if native(c) else FOLDER_SPECS)[name]
    return weights.path_for(local(c["models"]), c[spec.key], spec.directory)


def files(c, name):
    if native(c):
        if name == "processor":
            return [ASSETS / name / f for f in ("tokenizer.json", "tokenizer_config.json",
                    "preprocessor_config.json", "video_preprocessor_config.json")]
        paths = [component_path(c, name)]
        if name != "adapter_v3":
            paths.append(ASSETS / name / "config.json")
        return paths
    folder = component_path(c, name) if name in FOLDER_SPECS else local(name, local(c["models"]))
    if name in ("processor", "tokenizer"):
        names = ["tokenizer.json", "tokenizer_config.json"]
        if name == "processor":
            names += ["preprocessor_config.json", "video_preprocessor_config.json"]
        return [local(n, folder) for n in names]
    prefix = "model" if name == "text_encoder" else "diffusion_pytorch_model"
    index = local(prefix + ".safetensors.index.json", folder)
    paths = [local("config.json", folder)]
    if index.is_file():
        shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        if not shards or any(Path(s).name != s or not s.endswith(".safetensors") for s in shards):
            raise ValueError(name)
        return paths + [index] + [local(n, folder) for n in sorted(shards)]
    return paths + [local(prefix + ".safetensors", folder)]


def inventory(c, strict=False):
    if strict and native(c) and any(not path.is_file() for path in files(c, "processor") +
                                    [ASSETS / name / "config.json" for name in NATIVE if name != "adapter_v3"]):
        raise ValueError("MiniMax H3 · Faltan los archivos de configuración de ConvRot. "
                         "Missing ConvRot configuration files. INSTRUCTIONS.md → MiniMax H3")
    sizes = {}
    for name in components(c):
        try:
            paths = files(c, name)
            if any(not p.is_file() or p.stat().st_size < (1024 if p.suffix == ".safetensors" else 2) for p in paths):
                raise ValueError(name)
            if strict and native(c) and name in NATIVE:
                from .inventory import validate
                validate(name, paths[0])
            elif strict and name == variant(c):
                cfg = json.loads(paths[0].read_text(encoding="utf-8"))
                if (cfg["_class_name"], cfg["num_layers"], cfg["hidden_size"], cfg["in_channels"],
                        cfg["audio_in_channels"], cfg["patch_size"]) != ("MiniMaxH3Transformer3DModel", 50, 5376, 24, 32, [1, 2, 2]):
                    raise ValueError(name)
            sizes[name] = sum(p.stat().st_size for p in paths)
        except (OSError, ValueError, KeyError, TypeError) as error:
            if strict:
                label = selected(c).get(name, name)
                raise ValueError(f"H3 · faltan archivos o formato incorrecto / missing or invalid files · {label} · {error}") from error
            sizes[name] = None
    return sizes


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def stamp(path):
    stat = path.stat()
    return rel(path), stat.st_size, stat.st_mtime_ns


def model_key(c):
    if native(c):
        return digest(["ref2va-convrot-v1", *[stamp(files(c, name)[0]) for name in NATIVE],
                       *[(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(ASSETS.rglob("*.json"))]])
    return digest([stamp(p) for name in components(c) for p in files(c, name)])


def folder(c):
    return local(c["include"][0], local(c["data"])) if c["include"] else local(c["data"])


def output(c, *, full=False):
    unit = c["epochs"] if full else c["lora_by_epoch"]
    return LoraOutput.for_model(local("output"), ID, folder(c).name, unit, full=full)


def full_export(c, run):
    out = output(c, full=True)
    return out.file(run.total // run.epoch_size if out.by_epoch else run.steps)


def params(c):
    return len(c["blocks"]) * c["rank"] * sum(PROJ[p] for p in c["projections"])


def optimizer_bytes(c):
    factors = sum(PROJ[p] + 2*c["rank"]*(3 if p == "qkv" else 1) for p in c["projections"])
    return optimizer_storage(c, params(c), len(c["blocks"])*factors)


def plan(c, count, key, full=False):
    if full and native(c):
        raise ValueError("INT8 ConvRot · solo LoRA / LoRA only")
    if not re.fullmatch(r"[\w-]{1,64}", c["name"]) or (not full and not params(c)):
        raise ValueError("Revisa nombre, bloques y proyecciones / Check name, blocks and projections")
    if c["stream"] and (not c["recompute"] or full):
        raise ValueError("La lectura por bloques requiere LoRA y Gradient Checkpointing / Streaming requires LoRA and checkpointing")
    ignore = {"name", "resume", "refresh", "cache", "save", "save_epochs", "save_checkpoints",
              "prune_checkpoints", "keep_checkpoints", "recompute", "stream", "gpus"}
    if not native(c):
        ignore.update(("ref_format", "adapter_strength"))
    ignore.add("lr_end_percent" if c["lr_curve"] == "exponential" else "lr_final")
    if c["optimizer"] == "adafactor":
        ignore.update(ADAM_FIELDS)
    ignore.update(FILE_DEFAULTS)
    signature = digest([VERSION, key, full, {k: v for k, v in c.items() if k not in ignore}])
    start = offset = 0
    if c["resume"]:
        cp = local(c["resume"])
        marker = json.loads(local("complete.json", cp).read_text(encoding="utf-8"))
        if marker["signature"] != signature or not local("rank-00.pt", cp).is_file():
            raise ValueError("Checkpoint incompatible / Incompatible checkpoint")
        start, offset = marker["step"], marker["position"]
    run = schedule(count * c["repeats"], c["batch_size"] * c["accumulate"], c["steps"], c["epochs"], c["save"],
                   c["save_epochs"], start, offset, lora_every=0 if full else c["lora_every"],
                   lora_by_epoch=c["lora_by_epoch"], save_checkpoints=c["save_checkpoints"])
    if run.steps <= max(start, c["warmup"]) or (not full and not run.lora_saves):
        raise ValueError("Revisa duración, warmup e intervalo LoRA / Check duration, warmup and LoRA interval")
    return run, signature


def check_space(c, run, full=False):
    if full:
        path = full_export(c, run)
        conflict = path if path.exists() else None
    else:
        conflict = output(c).conflict(run.lora_saves)
    if conflict:
        raise ValueError(f"Ya existe / Already exists · {rel(conflict)}")
    keep = min(run.checkpoints, c["keep_checkpoints"] + 1) if c["prune_checkpoints"] else run.checkpoints
    n = 34_000_000_000 if full else params(c)
    extra = 6 * 7168 * c["rank"] * len(c["blocks"]) if "qkv" in c["projections"] else 0
    export_bytes = 2 * n if full else (2 * (n + extra) + 524288 + 4096) * len(run.lora_saves)
    state = 8*n if full or c["optimizer"] == "adamw8bit" else optimizer_bytes(c)
    required = (4*n + state) * keep + export_bytes
    if shutil.disk_usage(ROOT).free < required + 2**30:
        raise ValueError(f"Disco requerido / Disk required ≥ {required / 2**30 + 1:.1f} GiB")
