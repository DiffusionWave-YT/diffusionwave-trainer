import json
import os
from uuid import uuid4
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .model import PARAMETERS
from .runtime import LoRA, export_weights, local_tensor, projections
from .phases import SUFFIXES, checkpoint_info, inspect_export, validate_stage
from .schedule import Numbering


def _cpu(t):
    return local_tensor(t.detach()).cpu().contiguous()


def _parameters(model):
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


class LoRAEMA:
    def __init__(self, model, decay, cpu=False):
        self.decay = decay
        self.params = _parameters(model)
        self.shadow = {p: p.detach().to(device="cpu" if cpu else p.device, dtype=torch.float32, copy=True)
                       for p in self.params.values()}

    @torch.no_grad()
    def update(self):
        for p, avg in self.shadow.items():
            avg.lerp_(p.detach().to(avg.device), 1 - self.decay)

    def state_dict(self):
        return {name: _cpu(self.shadow[p]) for name, p in self.params.items()}

    def load(self, state):
        if not isinstance(state, dict) or state.keys() != self.params.keys():
            raise ValueError("Estado EMA incompleto")
        for name, p in self.params.items():
            avg = state[name]
            if (not torch.is_tensor(avg) or avg.dtype != torch.float32 or avg.shape != p.shape
                    or not torch.isfinite(avg).all()):
                raise ValueError(f"Estado EMA incompatible: {name}")
            self.shadow[p].copy_(avg)


def save_checkpoint(run, model, optimizer, step, signature, worker, position, epoch_size, *, base=Numbering(), ema=None):
    if signature.get("ema_decay") != (ema.decay if ema else None):
        raise ValueError("Configuración EMA incompatible")
    step += base.steps
    folder = run / "checkpoints" / f"step-{step:08d}"
    if worker.rank == 0:
        folder.mkdir(parents=True, exist_ok=False)
    worker.barrier()
    target = folder / f"rank-{worker.rank:02d}.pt"
    params = _parameters(model)
    payload = {
        "step": step, "position": position, "signature": signature, "rank": worker.rank, **base.fields(),
        "weights": {name: _cpu(p) for name, p in params.items()},
    }
    if ema:
        payload["ema"] = ema.state_dict()
    if signature["optimizer"] in ("adamw8bit", "adafactor", "adamw_adv"):
        payload["param_order"] = list(params)
        key = "bnb" if signature["optimizer"] == "adamw8bit" else "optimizer"
        payload[key] = optimizer.state_dict()
    else:
        payload["adam"] = {
            name: {key: _cpu(value) for key, value in optimizer.state[p].items()}
            for name, p in params.items() if p in optimizer.state
        }
    tmp = target.with_suffix(".part")
    torch.save(payload, tmp)
    os.replace(tmp, target)
    worker.barrier()
    if worker.rank == 0:
        info = folder / "complete.json"
        tmp = info.with_suffix(".part")
        tmp.write_text(json.dumps({"step": step, "signature": signature, "position": position,
                                   "epoch_size": epoch_size, **base.fields()}), encoding="utf-8")
        os.replace(tmp, info)
    worker.barrier()


@torch.no_grad()
def restore(folder: Path, model, optimizer, signature, worker, *, weights_only=False, ema=None):
    info = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
    if info["signature"] != signature:
        raise ValueError("El perfil, los datos, los pesos o la topología han cambiado")
    payload = torch.load(folder / f"rank-{worker.rank:02d}.pt", map_location="cpu",
                         weights_only=True, mmap=True)
    if (payload["step"] != info["step"] or payload["signature"] != signature
            or Numbering.from_marker(payload) != Numbering.from_marker(info)
            or payload.get("position") != info.get("position")
            or payload["rank"] != worker.rank):
        raise ValueError("Fragmento ajeno al checkpoint")
    params = _parameters(model)
    if params.keys() != payload["weights"].keys():
        raise ValueError("Parámetros de reanudación incompatibles")
    if ema is not None:
        if ema.decay != signature.get("ema_decay"):
            raise ValueError("Configuración EMA incompatible")
        ema.load(payload.get("ema"))
    native = not weights_only and signature["optimizer"] in ("adamw8bit", "adafactor", "adamw_adv")
    state_key = "bnb" if signature["optimizer"] == "adamw8bit" else "optimizer"
    if native and (payload.get("param_order") != list(params) or state_key not in payload):
        raise ValueError("Estado del optimizador incompatible")
    for name, p in params.items():
        local = local_tensor(p)
        saved = payload["weights"][name]
        if (saved.shape != local.shape or saved.dtype != local.dtype
                or (worker.world == 1 and not torch.isfinite(saved).all())):
            raise ValueError(f"Fragmento incompatible: {name}")
        local.copy_(saved)
        if weights_only or native or name not in payload["adam"]:
            continue
        state = payload["adam"][name]
        if set(state) != {"exp_avg", "exp_avg_sq", "step"}:
            raise ValueError(f"Estado de optimizador incompleto: {name}")
        optimizer.state[p]["step"] = state["step"].clone()
        for key in ("exp_avg", "exp_avg_sq"):
            value = state[key].to(worker.device)
            if value.shape != local.shape or value.dtype != local.dtype:
                raise ValueError(f"Momento incompatible: {name}.{key}")
            if worker.world > 1:
                from torch.distributed.tensor import DTensor
                value = DTensor.from_local(value, p.device_mesh, p.placements,
                                           shape=p.shape, stride=p.stride())
            optimizer.state[p][key] = value
    worker.barrier()
    if native:
        optimizer.load_state_dict(payload[state_key])
    return info


@torch.no_grad()
def start_stage(path, model, optimizer, signature, worker, keep_optimizer=False):
    if signature["mode"] != "lora" or worker.world != 1:
        raise ValueError("Solo se admiten etapas LoRA.")
    if path.is_dir():
        previous = checkpoint_info(path)["signature"]
        validate_stage(previous, signature, keep_optimizer)
        restore(path, model, optimizer, previous, worker, weights_only=not keep_optimizer)
        return
    validate_stage(inspect_export(path), signature, keep_optimizer)
    with safe_open(path, framework="pt", device="cpu") as src:
        for prefix, group, key in projections(model):
            layer = getattr(group, key)
            if not isinstance(layer, LoRA) or layer.down is None:
                continue
            for param, suffix in zip((layer.down, layer.up), SUFFIXES[:2], strict=True):
                value = src.get_tensor(prefix + suffix)
                if value.shape != param.shape or not torch.isfinite(value).all():
                    raise ValueError(f"LoRA incompatible: {prefix}")
                param.copy_(value)


def write_weights(path, tensors, step, *, epoch=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{uuid4().hex}.part")
    metadata = {"step": str(step), "model": "ideogram_4.6"}
    if epoch is not None:
        metadata["epoch"] = str(epoch)
    try:
        save_file(tensors, tmp, metadata=metadata)
        with safe_open(tmp, framework="pt", device="cpu") as src:
            if set(src.keys()) != tensors.keys():
                raise ValueError("Claves de exportación incorrectas")
            for name, expected in tensors.items():
                actual = src.get_tensor(name)
                if actual.dtype != expected.dtype or not torch.equal(actual, expected):
                    raise ValueError(f"Error al recargar {name}")
                if epoch is not None and not torch.isfinite(actual).all():
                    raise ValueError(f"Tensor de LoRA no finito: {name}")
                del actual
        if epoch is None:
            os.replace(tmp, path)
        elif os.name == "nt":
            os.rename(tmp, path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@torch.no_grad()
def save_lora(output, model, worker, step, completed_epochs, *, ema=None):
    if worker.world != 1:
        raise ValueError("Solo se pueden guardar adaptadores LoRA")
    path = output.file(completed_epochs if output.by_epoch else step)
    write_weights(path, export_weights(model, worker), step, epoch=completed_epochs)
    print(f"LoRA · {path}", flush=True)
    if ema:
        averaged = output.averaged().file(completed_epochs if output.by_epoch else step)
        write_weights(averaged, export_weights(model, worker, shadow=ema.shadow), step, epoch=completed_epochs)
        print(f"LoRA · {averaged}", flush=True)


@torch.no_grad()
def stage(run, model, worker, step, example):
    model.eval()
    text, target, refs = example
    gen = torch.Generator(device=worker.device).manual_seed(0)
    x = torch.randn(target.shape, generator=gen, device=worker.device).bfloat16()
    probe = {"x": x, "text": text, **{f"ref_{i}": v for i, v in enumerate(refs)}}
    for level in (1, 5, 9):
        sigma = torch.tensor([level / 10], device=worker.device)
        probe[f"velocity_{level}"] = model(x, 1 - sigma, text, refs)
    if worker.world == 1:
        layers = [m for m in model.modules() if isinstance(m, LoRA)]
        scales = [layer.scale for layer in layers]
        try:
            for layer in layers:
                layer.scale = 0.0
            probe["base"] = model(x, x.new_tensor([0.5], dtype=torch.float32), text, refs)
        finally:
            for layer, scale in zip(layers, scales, strict=True):
                layer.scale = scale
    else:
        for block in model.layers:
            block.reshard()
        model.reshard()
    tensors = export_weights(model, worker)
    if worker.rank == 0:
        kind = "dit_bf16" if worker.world > 1 else "lora"
        if worker.world > 1 and (len(tensors) != 461 or
                                 sum(v.numel() for v in tensors.values()) != PARAMETERS):
            raise RuntimeError("La reconstrucción del DiT está incompleta")
        path = run / "staging" / f"{kind}-{step:08d}.safetensors"
        write_weights(path, tensors, step)
        validation = run / "validation"
        validation.mkdir(exist_ok=True)
        save_file({k: _cpu(v) for k, v in probe.items()}, validation / f"{path.stem}.probe.safetensors")
        print(f"Candidato pendiente de verificación local: {path}", flush=True)
    worker.barrier()
