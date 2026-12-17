from dataclasses import dataclass

from .phases import SHAPES, SUFFIXES, TARGETS


OSTRIS = 3
LABELS = ("", "Fizgig V1", "Fizgig V2", "Ostris V1")
RANKS = (0, 16, 4, 32)


@dataclass(frozen=True)
class Pair:
    path: str
    inputs: int
    outputs: int
    down: str
    up: str
    alpha: str | None


def _ostris_pair(path, inputs, outputs):
    prefix = "diffusion_model." + path
    return Pair(path, inputs, outputs, prefix + ".lora_A.weight", prefix + ".lora_B.weight", None)


def _pairs(ostris):
    for prefix, (i, projection) in TARGETS.items():
        group, key = projection.rsplit("_", 1)
        path = f"layers.{i}.{group}.{key}"
        if ostris:
            yield _ostris_pair(path, *SHAPES[projection])
        else:
            yield Pair(path, *SHAPES[projection], *(prefix + suffix for suffix in SUFFIXES))
    if ostris:
        for i in range(34):
            yield _ostris_pair(f"layers.{i}.adaln_modulation", 512, 18432)


FIZGIG_PAIRS = tuple(_pairs(False))
OSTRIS_PAIRS = tuple(_pairs(True))
LAYOUTS = ((), FIZGIG_PAIRS, FIZGIG_PAIRS, OSTRIS_PAIRS)
BUFFER_BYTES = tuple(2 * rank * sum(p.inputs + p.outputs for p in pairs)
                     for rank, pairs in zip(RANKS, LAYOUTS, strict=True))


def adapter_variant(data):
    if len(data) == 2 * len(OSTRIS_PAIRS):
        variant = OSTRIS
    elif len(data) == 3 * len(FIZGIG_PAIRS):
        first = data.get(FIZGIG_PAIRS[0].down, {}).get("shape")
        variant = {16: 1, 4: 2}.get(first[0]) if first else None
        if not variant:
            raise ValueError("Fizgig · rank")
    else:
        raise ValueError("Training Adapter · tensor count")
    rank = RANKS[variant]
    for pair in LAYOUTS[variant]:
        for key, shape in ((pair.down, [rank, pair.inputs]), (pair.up, [pair.outputs, rank])):
            item = data.get(key)
            if not item or item.get("shape") != shape or item.get("dtype") not in ("BF16", "F16", "F32"):
                raise ValueError(f"Training Adapter · {key}")
        if pair.alpha:
            item = data.get(pair.alpha)
            if not item or item.get("shape") not in ([], [1]) or item.get("dtype") not in ("BF16", "F16", "F32"):
                raise ValueError(f"Training Adapter · {pair.alpha}")
    return variant
