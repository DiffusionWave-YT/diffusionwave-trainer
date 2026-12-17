from contextlib import ExitStack
from functools import partial

from accelerate import init_empty_weights
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from safetensors.torch import load_file
from diffusers import MiniMaxH3Transformer3DModel
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep

from . import project as pr
from .dataset import cache_file

TARGETS = {"qkv": ("attn.to_q", "attn.to_k", "attn.to_v"), "out": ("attn.to_out.0",),
           "fc1": ("ff.net.0.proj",), "fc2": ("ff.net.2",)}


class Delta(nn.Module):
    def __init__(self, linear, c, device):
        super().__init__()
        self.scale = c["alpha"] / c["rank"]
        self.down = nn.Linear(linear.in_features, c["rank"], bias=False, device=device, dtype=torch.float32)
        self.up = nn.Linear(c["rank"], linear.out_features, bias=False, device=device, dtype=torch.float32)
        nn.init.zeros_(self.up.weight)

    def add(self, module, inputs, output):
        x = inputs[0]
        mid = nn.functional.linear(x, self.down.weight.to(x.dtype))
        return output + nn.functional.linear(mid, self.up.weight.to(mid.dtype)) * self.scale


class Shards:
    def __init__(self, c):
        self.mapping = {}
        for path in pr.files(c, pr.variant(c)):
            if path.suffix == ".safetensors":
                with safe_open(str(path), framework="pt", device="cpu") as f:
                    for key in f.keys():
                        if key in self.mapping:
                            raise ValueError(key)
                        self.mapping[key] = path

    def fetch(self, names, device, prefix=""):
        with ExitStack() as stack:
            handles, result = {}, {}
            for name, param in names:
                key = prefix + name
                path = self.mapping[key]
                if path not in handles:
                    handles[path] = stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
                tensor = handles[path].get_tensor(key)
                if tensor.shape != param.shape or not tensor.is_floating_point():
                    raise ValueError(key)
                dtype = torch.float32 if key.split(".")[0] in MiniMaxH3Transformer3DModel._keep_in_fp32_modules else torch.bfloat16
                result[name] = tensor.to(device=device, dtype=dtype)
            return result


def block_call(block, hidden, temb, indices, rotary, *, device, stream, prefix):
    inputs = (hidden.to(device), temb.to(device), indices.to(device), tuple(t.to(device) for t in rotary))
    if stream is not None:
        weights = stream.fetch(block.named_parameters(), device, prefix)
        return torch.func.functional_call(block, weights, inputs)
    return block(*inputs)


class Engine:
    def __init__(self, c, full=False):
        self.c, self.full = c, full
        shards = None
        if pr.native(c):
            if full:
                raise ValueError("INT8 ConvRot · LoRA only")
            from .ref2va import load
            model = load(c)
        else:
            directory = pr.component_path(c, pr.variant(c))
            with init_empty_weights(include_buffers=False):
                model = MiniMaxH3Transformer3DModel.from_config(
                    MiniMaxH3Transformer3DModel.load_config(directory, local_files_only=True))
            shards = Shards(c)
            expected = set(dict(model.named_parameters()))
            if expected != set(shards.mapping):
                raise ValueError(f"H3 · pesos / weights · {sorted(expected ^ set(shards.mapping))[:3]}")
            for name, module in model.named_children():
                if name == "transformer_blocks":
                    continue
                weights = shards.fetch(module.named_parameters(), "cuda:0", name + ".")
                module.load_state_dict(weights, assign=True)
                module.to("cuda:0")
                del weights
        self.net = model
        self.adapters = nn.ModuleDict()
        calls = {}
        for i, block in enumerate(model.transformer_blocks):
            device = f"cuda:{i * c['gpus'] // len(model.transformer_blocks)}"
            prefix = f"transformer_blocks.{i}."
            if shards is not None and not c["stream"]:
                block.load_state_dict(shards.fetch(block.named_parameters(), device, prefix), assign=True)
            if not full and i in c["blocks"]:
                for name in c["projections"]:
                    for part, path in enumerate(TARGETS[name]):
                        layer = block.get_submodule(path)
                        delta = Delta(layer, c, device)
                        self.adapters[f"b{i}_{name}_{part}"] = delta
                        layer.register_forward_hook(delta.add)
            calls[block] = partial(block_call, block, device=device, prefix=prefix,
                                   stream=shards if c["stream"] else None)
        model.requires_grad_(full).train()
        def dispatch(block, *args):
            if c["recompute"]:
                if c["stream"]:
                    with torch.autograd.graph.save_on_cpu():
                        return checkpoint(calls[block], *args, use_reentrant=False, preserve_rng_state=False)
                return checkpoint(calls[block], *args, use_reentrant=False, preserve_rng_state=False)
            return calls[block](*args)
        model.gradient_checkpointing = True
        model._gradient_checkpointing_func = dispatch
        model.norm_out.register_forward_pre_hook(lambda _, args: (args[0].to("cuda:0"), *args[1:]))
        self.trainable = model if full else self.adapters

    def groups(self, report, items):
        group = []
        for item in items:
            data = load_file(str(cache_file(self.c, report, item)))
            text = load_file(str(cache_file(self.c, report, item, True)))["text"]
            if group and any(not torch.equal(group[0][0][k], data[k]) for k in
                             ("prefix", "token_tags", "video_indices", "audio_indices", "text_indices", "positions")):
                yield group
                group = []
            group.append((data, text))
        if group:
            yield group

    def loss(self, group, rng):
        c = self.c
        data = group[0][0]
        text = torch.cat([row[1] for row in group])
        nv, na = data["prefix"].tolist()
        u = torch.rand((), generator=rng, device="cuda:0", dtype=torch.float64).item()
        def time_for(shift):
            return (1 - u) / ((1 - u) + u * shift)
        tv, ta = time_for(c["shift"]), time_for(c["audio_shift"])
        times, indices = MiniMaxH3SetTimestepsStep.build_row_timesteps(
            data["video_indices"], data["audio_indices"], nv, na, text.shape[1], tv, ta, max(tv, .999), 1.)
        def mix(values, prefix, t, anchor):
            clean = torch.stack([row[0][values] for row in group]).to("cuda:0").float()
            noise = torch.randn(clean.shape, device=clean.device, generator=rng)
            x = torch.lerp(noise, clean, t)
            if prefix:
                x[:, :prefix] = torch.lerp(noise[:, :prefix], clean[:, :prefix], anchor)
            return x, clean[:, prefix:] - noise[:, prefix:]
        x, v = mix("video", nv, tv, .999)
        y, a = mix("audio", na, ta, 1.)
        fields = {k: data[k].to("cuda:0") for k in ("video_indices", "audio_indices", "text_indices", "token_tags")}
        pv, pa = self.net(hidden_states=x, audio_hidden_states=y, encoder_hidden_states=text.to("cuda:0"),
                          position_ids=data["positions"].to("cuda:0"), timestep=times.to("cuda:0"),
                          timestep_indices=indices.to("cuda:0"), return_dict=False, **fields)
        video = nn.functional.mse_loss(pv[:, nv:].float(), v)
        audio = nn.functional.mse_loss(pa[:, na:].float(), a)
        return (video + c["audio_weight"] * audio) / (1 + c["audio_weight"]), video.detach(), audio.detach()
