import json
import math
import struct

from safetensors import SafetensorError, safe_open
from .schedule import Numbering, resume_position


SHAPES = {"attention_qkv": (4608, 13824), "attention_o": (4608, 4608),
          "feed_forward_w1": (4608, 12288), "feed_forward_w2": (12288, 4608),
          "feed_forward_w3": (4608, 12288)}
TARGETS = {f"lora_unet_layers_{i}_{p}": (i, p) for i in range(34) for p in SHAPES}
SUFFIXES = (".lora_down.weight", ".lora_up.weight", ".alpha")


def targets(blocks, projections):
    return sorted(f"lora_unet_layers_{i}_{p}" for i in blocks for p in projections)


def checkpoint_info(folder):
    if not (folder / "rank-00.pt").is_file():
        raise ValueError("Selecciona un checkpoint LoRA completo.")
    info = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
    sig = info["signature"]
    if ((sig["mode"], sig["schema"], sig["world"]) != ("lora", 1, 1) or not sig["weights"]
            or not sig.get("optimizer") or not info["step"]):
        raise ValueError("Selecciona un checkpoint LoRA completo.")
    return info


def inspect_export(path):
    try:
        with safe_open(path, framework="np") as src:
            keys = set(src.keys())
            prefixes = {k[:-6] for k in keys if k.endswith(".alpha")}
            if ((src.metadata() or {}).get("model") != "ideogram_4.6" or not prefixes
                    or not prefixes <= TARGETS.keys()
                    or keys != {p + s for p in prefixes for s in SUFFIXES}):
                raise ValueError
            ranks, alphas = set(), set()
            for prefix in prefixes:
                down, up, scalar = [src.get_slice(prefix + s) for s in SUFFIXES]
                width, height = SHAPES[TARGETS[prefix][1]]
                rank, inputs = down.get_shape()
                if (not 1 <= rank <= 4608 or inputs != width or up.get_shape() != [height, rank]
                        or down.get_dtype() != "BF16" or up.get_dtype() != "BF16"
                        or scalar.get_dtype() != "F32" or scalar.get_shape() != []):
                    raise ValueError
                ranks.add(rank)
                alphas.add(float(src.get_tensor(prefix + ".alpha").item()))
            rank, = ranks
            alpha, = alphas
            if not math.isfinite(alpha) or alpha <= 0:
                raise ValueError
            return dict(rank=rank, alpha=alpha, targets=sorted(prefixes))
    except (SafetensorError, ValueError, TypeError) as exc:
        raise ValueError("Selecciona un LoRA de Ideogram 4.6 exportado por el entrenador.") from exc


def source_signature(path):
    if path.suffix.lower() == ".safetensors" and not path.is_file():
        raise ValueError("Selecciona un LoRA de Ideogram 4.6 exportado por el entrenador.")
    return inspect_export(path) if path.is_file() else checkpoint_info(path)["signature"]


def stage_numbering(path):
    if path.is_file():
        try:
            with safe_open(path, framework="np") as src:
                meta = src.metadata() or {}
            return Numbering(int(meta.get("step", 0)), int(meta.get("epoch", 0)))
        except (SafetensorError, ValueError) as exc:
            raise ValueError("Numeración de LoRA inválida.") from exc
    info = checkpoint_info(path)
    size = info.get("epoch_size")
    if not size:
        config = json.loads((path.parent.parent / "config.json").read_text(encoding="utf-8"))
        size = config.get("epoch_size")
    if type(size) is not int or size < 1:
        raise ValueError("Falta el tamaño de época del checkpoint.")
    base = Numbering.from_marker(info)
    return Numbering(info["step"], base.epochs + resume_position(path, info) // size)


def layout(sig):
    names = sig.get("targets", TARGETS)
    if not names or not set(names) <= TARGETS.keys():
        raise ValueError("Proyecciones LoRA incompatibles.")
    blocks = sorted({TARGETS[k][0] for k in names})
    projections = [p for p in SHAPES if any(TARGETS[k][1] == p for k in names)]
    if targets(blocks, projections) != sorted(names):
        raise ValueError("Proyecciones LoRA incompatibles.")
    return dict(blocks=blocks, projections=projections, rank=sig["rank"], alpha=float(sig["alpha"]))


def validate_stage(previous, current, keep_optimizer):
    exported = "optimizer" not in previous
    alpha = current["alpha"]
    if exported:
        alpha = struct.unpack("f", struct.pack("f", alpha))[0]
    if (previous["rank"] != current["rank"] or previous["alpha"] != alpha
            or sorted(previous.get("targets", TARGETS)) != sorted(current.get("targets", TARGETS))):
        raise ValueError("Conserva rango, alfa, bloques y proyecciones de la etapa anterior.")
    if not exported and "weights" in current:
        if any(previous.get(k) != current.get(k) for k in ("weights", "adapter", "strength")):
            raise ValueError("Conserva el DiT y el adaptador de entrenamiento de la etapa anterior.")
    if keep_optimizer:
        if exported:
            raise ValueError("Para conservar el optimizador necesitas un checkpoint completo.")
        if any(previous.get(k, default) != current.get(k, default) for k, default in
               (("optimizer", None), ("beta1", .9), ("beta2", .999), ("eps", 1e-8), ("decay", 0.))):
            raise ValueError("Conserva el optimizador y sus parámetros o reinícialo para la nueva etapa.")
