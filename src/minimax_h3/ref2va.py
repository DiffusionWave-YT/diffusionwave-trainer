import torch
from torch import nn
from torch.nn import functional as F
from accelerate import init_empty_weights
from diffusers import MiniMaxH3Transformer3DModel
from safetensors import safe_open

from . import project as pr
from .convrot import materialize, take
from .export import RENAME, swap
from .inventory import PROJECTIONS


class CurveTime(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", table.float())

    def forward(self, times):
        p = times.float().clamp(0, 1) * (len(self.table) - 1)
        i = p.long().clamp(max=len(self.table) - 2)
        return torch.lerp(self.table[i], self.table[i + 1], (p - i).unsqueeze(-1))


class CurveModulation(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear

    def forward(self, times):
        rows = self.linear(times.float()).view(len(times) * 3, -1)
        return rows.bfloat16().chunk(6, -1)


class CurveOutput(nn.Module):
    def __init__(self, norm_out):
        super().__init__()
        self.linear, self.norm = norm_out.linear, norm_out.norm

    def forward(self, hidden, times, indices):
        shift, scale = self.linear(times.float()).chunk(2, -1)
        return self.norm(hidden).float() * (1 + scale[indices]) + shift[indices]


class FrozenResidual(nn.Module):
    def __init__(self, down, up, strength):
        super().__init__()
        self.register_buffer("down", down.detach())
        self.register_buffer("up", up.detach())
        self.strength = strength

    def add(self, layer, inputs, output):
        return output + F.linear(F.linear(inputs[0], self.down), self.up) * self.strength


def native_key(name):
    for source, dest in RENAME.items():
        if name.startswith(source):
            name = dest + name[len(source):]
            break
    for source, dest in (("attn.norm_q.", "attn.q_norm."), ("attn.norm_k.", "attn.k_norm."),
                         ("attn.to_out.0.", "attn.out_proj."), ("ff.net.0.proj.", "mlp.fc1."),
                         ("ff.net.2.", "mlp.fc2.")):
        name = name.replace(source, dest)
    return name


def projection(key):
    for index, letter in enumerate("qkv"):
        part = f".attn.to_{letter}."
        if part in key:
            return key.replace(part, ".attn.qkv_proj."), index
    return key, None


def unpack(tensor, key, part):
    if part is not None:
        return tensor.chunk(3, 0)[part]
    return swap(tensor) if ".mlp.fc1." in key else tensor


class NativeReader:
    def __init__(self, reader):
        self.reader = reader

    def get_slice(self, key):
        return self.reader.get_slice(projection(key)[0])

    def get_tensor(self, name):
        key, part = projection(name)
        tensor = self.reader.get_tensor(key)
        if key.startswith("blocks.") and ".mlp.fc1." in key:
            return tensor
        return unpack(tensor, key, part)


def bind_v3(module, prefix, adapter, device, strength):
    for path, layer in list(module.named_modules()):
        if not hasattr(layer, "in_features"):
            continue
        name, part = projection(native_key(prefix + path + ".weight"))
        stem = name.removesuffix(".weight")
        shape = next((s for k, s in PROJECTIONS.items() if stem.endswith("." + k)), None)
        if shape is None:
            continue
        key = "diffusion_model." + stem
        a = take(adapter, key + ".lora_A.weight", (32, shape[1]))
        b = take(adapter, key + ".lora_B.weight", (shape[0], 32))
        b = unpack(b, name, part)
        if (layer.out_features, layer.in_features) != (b.shape[0], a.shape[1]):
            raise ValueError(key)
        fixed = FrozenResidual(a.to(device), b.to(device), strength)
        layer.add_module("frozen_v3", fixed)
        layer.register_forward_hook(fixed.add)


def load(c):
    with (safe_open(str(pr.files(c, "transformer_ref")[0]), framework="pt") as base,
          safe_open(str(pr.files(c, "adapter_v3")[0]), framework="pt") as adapter):
        return assemble(c, base, adapter, lambda i: f"cuda:{i * c['gpus'] // 50}")


def assemble(c, base, adapter, placement):
    def block_precision(key):
        return torch.float32 if ".adaln_proj." in key else torch.bfloat16

    first = placement(0)
    config = MiniMaxH3Transformer3DModel.load_config(pr.ASSETS / "transformer_ref", local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = MiniMaxH3Transformer3DModel.from_config(dict(config, time_embed_dim=8))
    reader = NativeReader(base)
    model.time_proj = nn.Identity()
    model.time_embedder = CurveTime(take(base, "adaln_t_table", (1025, 8)).to(first))
    model.rope.inv_freq = take(base, "rope.inv_freq", (16,)).to(first)
    model.norm_out = CurveOutput(model.norm_out)
    for name, mod in model.named_children():
        if name in ("transformer_blocks", "time_proj", "time_embedder", "rope"):
            continue
        dtype = torch.float32 if name in model._keep_in_fp32_modules else block_precision
        materialize(mod, reader, lambda k: native_key(name + "." + k), first, dtype)
        if name == "token_refiner":
            bind_v3(mod, name + ".", adapter, first, c["adapter_strength"])
    for i, block in enumerate(model.transformer_blocks):
        device = placement(i)
        prefix = f"transformer_blocks.{i}."
        block.adaln_proj = CurveModulation(block.adaln_proj.linear)
        materialize(block, reader, lambda k: native_key(prefix + k), device, block_precision, c["stream"])
        bind_v3(block, prefix, adapter, device, c["adapter_strength"])
    if sum(isinstance(m, FrozenResidual) for m in model.modules()) != 52 * 6:
        raise ValueError("Ref2VA v3 · QKV / Out / FC1 / FC2")
    return model
