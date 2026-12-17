import json
import os
import struct
from uuid import uuid4

import torch
from safetensors import safe_open

from . import project as pr


def swap(tensor):
    value, gate = tensor.chunk(2, dim=0)
    return torch.cat((gate, value))


def lora(engine):
    c = engine.c
    for i in c["blocks"]:
        for name in c["projections"]:
            layers = [engine.adapters[f"b{i}_{name}_{p}"] for p in range(3 if name == "qkv" else 1)]
            key = {"qkv": "attn.qkv_proj", "out": "attn.out_proj", "fc1": "mlp.fc1", "fc2": "mlp.fc2"}[name]
            stem = f"blocks.{i}.{key}."
            down = torch.cat([m.down.weight.detach().cpu() for m in layers])
            up = torch.block_diag(*(m.up.weight.detach().cpu() for m in layers))
            yield stem + "lora_down.weight", down.bfloat16()
            yield stem + "lora_up.weight", (swap(up) if name == "fc1" else up).bfloat16()
            yield stem + "alpha", torch.tensor(c["alpha"] * len(layers), dtype=torch.float32)


RENAME = {
    "token_refiner.refiner_blocks.": "token_refiner.blocks.", "transformer_blocks.": "blocks.",
    "time_embedder.linear_1.": "time_embedder.proj_in.", "time_embedder.linear_2.": "time_embedder.proj_out.",
    "proj_in.": "video_patch_proj.", "audio_proj_in.": "audio_patch_proj.", "context_embedder.": "condition_proj.",
    "norm_out.norm.": "final_layer.norm.", "norm_out.linear.": "final_layer.adaln_proj.linear.",
    "proj_out.": "final_layer.video_out.", "audio_proj_out.": "final_layer.audio_out.",
}


def full(engine):
    tensors = engine.net.state_dict()
    for name, value in tensors.items():
        if name.endswith((".attn.to_k.weight", ".attn.to_v.weight")):
            continue
        if name.endswith(".attn.to_q.weight"):
            value = torch.cat([tensors[name.replace("to_q", "to_" + p)] for p in "qkv"])
            name = name.replace(".attn.to_q.", ".attn.qkv_proj.")
        if ".ff.net.0.proj." in name:
            value = swap(value)
        for source, dest in RENAME.items():
            if name.startswith(source):
                name = dest + name[len(source):]
                break
        for source, dest in ((".attn.norm_q.", ".attn.q_norm."), (".attn.norm_k.", ".attn.k_norm."),
                             (".attn.to_out.0.", ".attn.out_proj."), (".ff.net.0.proj.", ".mlp.fc1."),
                             (".ff.net.2.", ".mlp.fc2.")):
            name = name.replace(source, dest)
        yield name, value


@torch.no_grad()
def publish(engine, path, step):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix("." + uuid4().hex + ".part")
    header_size = 512 * 1024
    header = {"__metadata__": {"model": "MiniMax-H3", "variant": pr.variant(engine.c),
                               "mode": engine.c["mode"], "step": str(step)}}
    if pr.native(engine.c):
        header["__metadata__"].update(base_format="ref2va_pruned_int8_convrot",
                                      training_adapter="ref2va_v3", adapter_strength=str(engine.c["adapter_strength"]),
                                      adapter_included="false")
    try:
        with temp.open("xb") as stream:
            stream.write(struct.pack("<Q", header_size))
            stream.seek(8 + header_size)
            offset = 0
            for key, value in (full(engine) if engine.full else lora(engine)):
                if key in header or not torch.isfinite(value).all():
                    raise ValueError(key)
                array = value.contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
                end = offset + array.nbytes
                header[key] = dict(shape=list(value.shape), dtype={torch.bfloat16: "BF16", torch.float32: "F32"}[value.dtype],
                                   data_offsets=[offset, end])
                stream.write(memoryview(array))
                offset = end
            encoded = json.dumps(header, separators=(",", ":")).encode()
            if not offset or len(encoded) > header_size:
                raise ValueError("H3 · invalid export")
            stream.seek(8)
            stream.write(encoded.ljust(header_size))
            stream.flush()
            os.fsync(stream.fileno())
        with safe_open(str(temp), framework="pt", device="cpu") as f:
            if set(f.keys()) != header.keys() - {"__metadata__"}:
                raise ValueError("H3 · invalid keys")
        if os.name == "nt":
            os.rename(temp, path)
        else:
            os.link(temp, path)
        print(f"MiniMax H3 · {pr.rel(path)}")
    finally:
        temp.unlink(missing_ok=True)
