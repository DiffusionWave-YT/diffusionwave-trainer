import hashlib
import json
import random
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn.utils.rnn import pad_sequence

from .formats import FORMAT
from .geometry import NATIVE, bucket_key, epoch_order
from .model import TEXT


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Examples(list):
    def __init__(self):
        super().__init__()
        self.buckets = {}
        self.layouts = []
        self.empty_text = None


def load_index(path: Path):
    index = json.loads(path.read_text(encoding="utf-8"))
    if index["format"] != FORMAT or not index["examples"]:
        raise ValueError("Caché vacía o de otra versión")
    checked = {}
    if index.get("geometry") != NATIVE:
        raise ValueError("Se requiere una caché nativa estricta. Revisa el dataset y regenera el índice.")
    rows = Examples()
    rows.dataset = index.get("dataset")
    if "empty_text" in index:
        empty = (path.parent / index["empty_text"]).resolve()
        if not empty.is_relative_to(path.parent.resolve()):
            raise ValueError("Texto vacío fuera de la caché")
        with safe_open(empty, framework="pt", device="cpu") as src:
            value = src.get_slice("value")
            dims = value.get_shape()
            if value.get_dtype() != "BF16" or len(dims) != 2 or dims[0] < 1 or dims[1] != TEXT:
                raise ValueError("Caché de texto vacío incompatible")
        rows.empty_text = empty
    for row in index["examples"]:
        bucket = bucket_key(row)
        rows.layouts.append(bucket)
        rows.buckets.setdefault(bucket, []).append(len(rows))
        paths = []
        for i, key in enumerate([row["text"], row["target"], *row["refs"]]):
            src = (path.parent / key).resolve()
            if not src.is_relative_to(path.parent.resolve()):
                raise ValueError(f"Ruta fuera de la caché: {key}")
            if src not in checked:
                with safe_open(src, framework="pt", device="cpu") as item:
                    value = item.get_slice("value")
                    if value.get_dtype() != "BF16":
                        raise ValueError(f"Se requiere BF16: {src}")
                    checked[src] = value.get_shape()
            shape = checked[src]
            if i == 0:
                valid = len(shape) == 2 and shape[1] == TEXT
            else:
                valid = len(shape) == 3 and shape[0] == 128
                valid = valid and (shape[2] * 16, shape[1] * 16) == bucket[i - 1]
                if i >= 2:
                    valid = valid and not (shape[1] % 2 or shape[2] % 2)
            if not valid or min(shape) < 1:
                raise ValueError(f"Forma incorrecta: {src} {shape}")
            paths.append(src)
        rows.append(tuple(paths))
    return rows


def conditioned_batches(rows, batch, seed, probability):
    groups = {}
    for pos, index in batch:
        row = rows[index]
        if probability and random.Random(f"caption/{seed}/{pos}").random() < probability:
            if rows.empty_text is None:
                raise ValueError("Prepara la caché con --empty-text")
            row = (rows.empty_text, row[1])
        groups.setdefault(len(row), []).append((pos, row))
    for group in groups.values():
        yield tuple(zip(*group))


def collate(rows, device):
    if len(rows) == 1:
        text, target, *refs = [load_file(path, device="cpu")["value"].unsqueeze(0).to(device)
                               for path in rows[0]]
        return (text, target, refs), None
    columns = zip(*rows, strict=True)
    texts = [load_file(path, device="cpu")["value"] for path in next(columns)]
    lengths = [len(t) for t in texts]
    longest = max(lengths)
    if min(lengths) == longest:
        text = torch.stack(texts)
        padding = None
    else:
        text = pad_sequence(texts, batch_first=True, padding_side="left")
        padding = torch.tensor([longest - n for n in lengths], device=device)
    target, *refs = [
        torch.stack([load_file(path, device="cpu")["value"] for path in paths]).to(device)
        for paths in columns
    ]
    return (text.to(device), target, refs), padding


class Stream:

    def __init__(self, rows, seed):
        self.rows = rows
        self.seed = seed
        self.epoch = None

    def index(self, position):
        epoch, index = divmod(position, len(self.rows))
        if self.epoch != epoch:
            self.order = epoch_order(len(self.rows), self.rows.buckets, self.seed + epoch)
            self.epoch = epoch
        return self.order[index]

    def batches(self, start, count, batch_size, rank, world):
        batch, previous = [], None
        for i in range(count):
            first = start + i * world
            indices = [self.index(first + r) for r in range(world)]
            layout = tuple(self.rows.layouts[j] for j in indices)
            if batch and (len(batch) == batch_size or layout != previous):
                yield batch
                batch = []
            batch.append((first + rank, indices[rank]))
            previous = layout
        if batch:
            yield batch

    def example(self, position, device):
        example, _ = collate([self.rows[self.index(position)]], device)
        return example
