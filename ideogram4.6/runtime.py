import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .adapters import LAYOUTS, adapter_variant
from .model import PARAMETERS, Ideogram46


@dataclass(frozen=True)
class Worker:
    rank: int
    world: int
    device: torch.device

    def barrier(self):
        if self.world > 1:
            dist.barrier()

    def sum(self, tensor):
        if self.world > 1:
            dist.all_reduce(tensor)
        return tensor


@contextmanager
def workers(full):
    world = int(os.getenv("WORLD_SIZE", "1"))
    local = int(os.getenv("LOCAL_RANK", "0"))
    if world != (8 if full else 1):
        raise ValueError("Full requiere torchrun con 8 procesos. LoRA requiere una GPU.")
    if not torch.cuda.is_available() or local >= torch.cuda.device_count():
        raise RuntimeError("GPU CUDA no disponible para este proceso")
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("El dispositivo requiere soporte BF16 nativo")
    if full:
        dist.init_process_group("nccl", device_id=device)
    try:
        yield Worker(dist.get_rank() if full else 0, world, device)
    finally:
        if full:
            dist.destroy_process_group()


def inventory(path: Path, recompute: bool):
    with torch.device("meta"):
        model = Ideogram46(recompute)
    expected = dict(model.named_parameters())
    if len(expected) != 461 or sum(p.numel() for p in expected.values()) != PARAMETERS:
        raise RuntimeError("Arquitectura de DiT inconsistente")
    with safe_open(path, framework="pt", device="cpu") as src:
        difference = expected.keys() ^ set(src.keys())
        if difference:
            raise ValueError(f"Claves incompatibles: {sorted(difference)}")
        for key, param in expected.items():
            item = src.get_slice(key)
            if item.get_dtype() != "BF16" or item.get_shape() != list(param.shape):
                raise ValueError(f"Tipo o forma incompatible en {key}")
    return model


class LoRA(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.alpha = alpha
        self.aux_scale = 0.0
        self.scale = alpha / rank if rank else 0.0
        self.down = self.up = None
        if rank:
            opts = dict(device=base.weight.device, dtype=torch.float32)
            self.down = nn.Parameter(torch.empty(rank, base.in_features, **opts))
            self.up = nn.Parameter(torch.zeros(base.out_features, rank, **opts))
            nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def attach(self, pair, source, strength):
        a, b = source.get_tensor(pair.down), source.get_tensor(pair.up)
        alpha = source.get_tensor(pair.alpha).item() if pair.alpha else a.shape[0]
        if (a.ndim != 2 or a.shape[0] == 0 or a.shape[1] != self.base.in_features
                or b.shape != (self.base.out_features, a.shape[0])
                or not math.isfinite(alpha) or alpha <= 0):
            raise ValueError(f"Adaptador incompatible: {pair.path}")
        self.register_buffer("aux_a", a.to(self.base.weight), persistent=False)
        self.register_buffer("aux_b", b.to(self.base.weight), persistent=False)
        self.aux_scale = strength * alpha / a.shape[0]

    def forward(self, x):
        y = self.base(x)
        if self.down is not None and self.scale:
            delta = F.linear(F.linear(x, self.down.to(x.dtype)), self.up.to(x.dtype))
            y = y + self.scale * delta
        if self.training and self.aux_scale:
            y = y + self.aux_scale * F.linear(F.linear(x, self.aux_a), self.aux_b)
        return y


def projections(model):
    for idx, block in enumerate(model.layers):
        for group, names in (("attention", ("qkv", "o")), ("feed_forward", ("w1", "w2", "w3"))):
            for name in names:
                yield f"lora_unet_layers_{idx}_{group}_{name}", getattr(block, group), name


@torch.no_grad()
def attach_adapter(model, path, strength):
    with safe_open(path, framework="pt", device="cpu") as source:
        data = {}
        for key in source.keys():
            item = source.get_slice(key)
            data[key] = {"shape": item.get_shape(), "dtype": item.get_dtype()}
        variant = adapter_variant(data)
        for pair in LAYOUTS[variant]:
            parent, _, key = pair.path.rpartition(".")
            group = model.get_submodule(parent)
            layer = getattr(group, key)
            if not isinstance(layer, LoRA):
                layer = LoRA(layer, 0, 0.)
                setattr(group, key, layer)
            layer.attach(pair, source, strength)


@torch.no_grad()
def materialize(model, path, worker, rank, alpha, reshard, *, targets=None, adapter=None, strength=1.0):
    full = worker.world > 1
    if full:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                      cast_forward_inputs=False)
        for block in model.layers:
            fully_shard(block, mp_policy=policy, reshard_after_forward=reshard)
        fully_shard(model, mp_policy=policy, reshard_after_forward=False)
    else:
        model.requires_grad_(False).bfloat16()
    model.to_empty(device=worker.device)
    with safe_open(path, framework="pt", device="cpu") as src:
        for name, p in model.named_parameters():
            if full:
                if len(p.placements) != 1 or not p.placements[0].is_shard(0):
                    raise RuntimeError(f"Distribución no admitida para {name}")
                dest = p.to_local()
                if dest.numel():
                    start = worker.rank * math.ceil(p.shape[0] / worker.world)
                    dest.copy_(src.get_slice(name)[start:start + dest.shape[0]])
            else:
                p.copy_(src.get_tensor(name))
    if not full:
        for prefix, group, key in projections(model):
            if targets is None or prefix in targets:
                setattr(group, key, LoRA(getattr(group, key), rank, alpha))
        if adapter:
            attach_adapter(model, adapter, strength)
    return model


def local_tensor(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


@torch.no_grad()
def clip_gradients(params, worker, maximum):
    grads = [local_tensor(p.grad) for p in params if p.grad is not None]
    norms = torch.stack(torch._foreach_norm(grads, 2.0, dtype=torch.float32))
    total = worker.sum(norms.square().sum()).sqrt()
    if not torch.isfinite(total):
        raise FloatingPointError("Norma de gradiente no finita")
    scale = (maximum / (total + 1e-6)).clamp_max(1.0)
    torch._foreach_mul_(grads, scale)
    return total


@torch.no_grad()
def export_weights(model, worker, *, shadow=None):
    if worker.world == 1:
        values = {}
        for prefix, group, key in projections(model):
            layer = getattr(group, key)
            if not isinstance(layer, LoRA) or layer.down is None:
                continue
            down = layer.down if shadow is None else shadow[layer.down]
            up = layer.up if shadow is None else shadow[layer.up]
            values[prefix + ".lora_down.weight"] = down.bfloat16().cpu()
            values[prefix + ".lora_up.weight"] = up.bfloat16().cpu()
            values[prefix + ".alpha"] = torch.tensor(layer.alpha, dtype=torch.float32)
        if not values or len(values) != 3 * sum(
                isinstance(m, LoRA) and m.down is not None for m in model.modules()):
            raise RuntimeError("LoRA incompleto")
        return values
    values = {}
    for name, param in model.named_parameters():
        gathered = param.detach().to(torch.bfloat16).full_tensor()
        if worker.rank == 0:
            values[name] = gathered.cpu().contiguous()
        del gathered
    return values
