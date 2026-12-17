import json
import os
from uuid import uuid4

from safetensors import safe_open
import torch


def export_keys(params, c):
    if c["full"]:
        return dict(params)
    result = {}
    for key, value in params.items():
        stem, part = key.rsplit(".", 1)
        prefix = "diffusion_model." + stem
        if part not in ("down", "up") or not stem.startswith("blocks."):
            raise ValueError(key)
        result[f"{prefix}.lora_{part}.weight"] = value
        if part == "down":
            result[prefix + ".alpha"] = torch.tensor(float(c["alpha"]))
    if len(result) != 3*len(c["blocks"])*len(c["projections"]):
        raise ValueError("Krea 2 · LoRA")
    return result


@torch.no_grad()
def publish(path, params, c, step, ema=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tensors = export_keys(params, c)
    meta = {"model": "krea2", "base": c["dit_file"], "step": str(step), "ema": str(ema).lower(),
            "type": "dit" if c["full"] else "lora"}
    info = {"__metadata__": meta}
    offset = 0
    for key, tensor in tensors.items():
        size = tensor.numel() * (4 if key.endswith(".alpha") else 2)
        info[key] = dict(dtype="F32" if key.endswith(".alpha") else "BF16", shape=list(tensor.shape),
                         data_offsets=[offset, offset + size])
        offset += size
    header = json.dumps(info, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    tmp = path.with_suffix(f".{uuid4().hex}.part")
    try:
        with tmp.open("xb") as stream:
            stream.write(len(header).to_bytes(8, "little"))
            stream.write(header)
            for name, tensor in tensors.items():
                dtype = torch.float32 if name.endswith(".alpha") else torch.bfloat16
                data = tensor.detach().to(dtype).contiguous().flatten()
                for chunk in data.split(8*1024**2):
                    if not torch.isfinite(chunk).all():
                        raise ValueError("Krea 2 · NaN/Inf · " + name)
                    stream.write(memoryview(chunk.cpu().view(torch.uint8).numpy()))
            stream.flush()
            os.fsync(stream.fileno())
        with safe_open(str(tmp), framework="pt") as reader:
            if set(reader.keys()) != tensors.keys() or any(
                    reader.get_slice(k).get_shape() != list(v.shape) for k, v in tensors.items()):
                raise ValueError("Krea 2 · export")
        if os.name == "nt":
            os.rename(tmp, path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Krea 2 · {path.name}", flush=True)
