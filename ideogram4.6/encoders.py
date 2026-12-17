import json
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

ASSETS = Path(__file__).with_name("assets")
TAPS = (*range(0, 34, 3), 35)
ASSISTANT = [151644, 77091, 198]


def tokenizer():
    return Tokenizer.from_file(str(ASSETS / "qwen.json"))


def caption_ids(codec, caption, editing):
    prompt = caption if caption.startswith("<|im_start|>") else (
        f"<|im_start|>user\n{caption}<|im_end|>\n<|im_start|>assistant\n")
    ids = codec.encode(prompt, add_special_tokens=False).ids
    if editing:
        if ids[-3:] != ASSISTANT:
            raise ValueError("Sufijo de asistente Qwen inesperado")
        ids = ids[:-3]
    if not 0 < len(ids) < 65536:
        raise ValueError("Longitud de texto incompatible con las posiciones del DiT")
    return ids


def load_encoder(cls, path, device):
    with torch.device("meta"):
        model = cls()
    model.requires_grad_(False).eval()
    weights = {}
    with safe_open(path, framework="pt", device="cpu") as src:
        keys = set(src.keys())
        for name, expected in model.state_dict().items():
            if name not in keys:
                raise ValueError(f"{path}: falta {name}")
            entry = src.get_slice(name)
            if entry.get_shape() != list(expected.shape) or entry.get_dtype() != cls.storage_dtype:
                raise ValueError(f"{path}: tensor incompatible {name}")
            weights[name] = src.get_tensor(name).to(device)
    model.load_state_dict(weights, assign=True)
    return model


def rotate_half(x, cos, sin):
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)


class QwenBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(4096, eps=1e-6)
        self.post_attention_layernorm = nn.RMSNorm(4096, eps=1e-6)
        attn = self.self_attn = nn.Module()
        attn.q_proj = nn.Linear(4096, 4096, bias=False)
        attn.k_proj = nn.Linear(4096, 1024, bias=False)
        attn.v_proj = nn.Linear(4096, 1024, bias=False)
        attn.q_norm = nn.RMSNorm(128, eps=1e-6)
        attn.k_norm = nn.RMSNorm(128, eps=1e-6)
        attn.o_proj = nn.Linear(4096, 4096, bias=False)
        mlp = self.mlp = nn.Module()
        mlp.up_proj = nn.Linear(4096, 12288, bias=False)
        mlp.gate_proj = nn.Linear(4096, 12288, bias=False)
        mlp.down_proj = nn.Linear(12288, 4096, bias=False)

    def forward(self, x, cos, sin):
        a, m = self.self_attn, self.mlp
        hidden = self.input_layernorm(x)

        def heads(proj):
            return proj(hidden).view(1, len(x), -1, 128).transpose(1, 2)

        q = rotate_half(a.q_norm(heads(a.q_proj)), cos, sin)
        k = rotate_half(a.k_norm(heads(a.k_proj)), cos, sin)
        attended = F.scaled_dot_product_attention(q, k, heads(a.v_proj), is_causal=True, enable_gqa=True)
        x = x + a.o_proj(attended.transpose(1, 2).reshape_as(x))
        hidden = self.post_attention_layernorm(x)
        return x + m.down_proj(F.silu(m.gate_proj(hidden)) * m.up_proj(hidden))


class QwenText(nn.Module):
    storage_dtype = "BF16"

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(151936, 4096)
        self.model.layers = nn.ModuleList(QwenBlock() for _ in range(36))

    def forward(self, ids):
        device = self.model.embed_tokens.weight.device
        x = self.model.embed_tokens(torch.tensor(ids, device=device))
        inv = 5_000_000.0 ** (-torch.arange(64, device=device, dtype=torch.float32) / 64)
        angles = torch.outer(torch.arange(len(ids), device=device, dtype=torch.float32), inv)
        cos, sin = angles.cos(), angles.sin()
        taps = []
        for i, block in enumerate(self.model.layers):
            x = block(x, cos, sin)
            if i in TAPS:
                taps.append(x)
        return torch.stack(taps, dim=-1).flatten(1)


def norm(channels):
    return nn.GroupNorm(32, channels, eps=1e-6)


class Residual(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        self.norm1 = norm(incoming)
        self.conv1 = nn.Conv2d(incoming, outgoing, 3, padding=1)
        self.norm2 = norm(outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1)
        self.nin_shortcut = nn.Identity() if incoming == outgoing else nn.Conv2d(incoming, outgoing, 1)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        return self.nin_shortcut(x) + self.conv2(F.silu(self.norm2(h)))


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = norm(512)
        self.q, self.k, self.v, self.proj_out = (nn.Conv2d(512, 512, 1) for _ in range(4))

    def forward(self, x):
        h = self.norm(x)
        q, k, v = (proj(h).flatten(2).transpose(1, 2).contiguous().unsqueeze(1)
                   for proj in (self.q, self.k, self.v))
        y = torch.cat([F.scaled_dot_product_attention(part, k, v)
                       for part in q.split(512, dim=2)], dim=2)
        return x + self.proj_out(y.squeeze(1).transpose(1, 2).reshape_as(x))


class Down(nn.Module):
    def __init__(self, incoming, outgoing, reduce):
        super().__init__()
        self.block = nn.Sequential(Residual(incoming, outgoing), Residual(outgoing, outgoing))
        self.downsample = None
        if reduce:
            self.downsample = nn.Module()
            self.downsample.conv = nn.Conv2d(outgoing, outgoing, 3, stride=2)

    def forward(self, x):
        h = self.block(x)
        if self.downsample is not None:
            h = self.downsample.conv(F.pad(h, (0, 1, 0, 1)))
        return h


@lru_cache(maxsize=2)
def latent_stats(device):
    stats = json.loads((ASSETS / "latent.json").read_text(encoding="utf-8"))
    return tuple(torch.tensor(stats[k], device=device, dtype=torch.float32).view(1, 128, 1, 1)
                 for k in ("scale", "shift"))


def ideogram_latent(mean, bn):
    patches = F.pixel_unshuffle(mean.float(), 2)
    flux = F.batch_norm(patches, bn.running_mean, bn.running_var, training=False, eps=1e-4)
    scale, shift = latent_stats(flux.device)
    return torch.addcmul(shift, flux, scale)


class FluxEncoder(nn.Module):
    storage_dtype = "F32"

    def __init__(self):
        super().__init__()
        enc = self.encoder = nn.Module()
        enc.conv_in = nn.Conv2d(3, 128, 3, padding=1)
        enc.down = nn.Sequential(Down(128, 128, True), Down(128, 256, True),
                                 Down(256, 512, True), Down(512, 512, False))
        enc.mid = nn.Sequential()
        enc.mid.add_module("block_1", Residual(512, 512))
        enc.mid.add_module("attn_1", SpatialAttention())
        enc.mid.add_module("block_2", Residual(512, 512))
        enc.norm_out = norm(512)
        enc.conv_out = nn.Conv2d(512, 64, 3, padding=1)
        enc.quant_conv = nn.Conv2d(64, 64, 1)
        self.bn = nn.Module()
        self.bn.register_buffer("running_mean", torch.empty(128))
        self.bn.register_buffer("running_var", torch.empty(128))

    def forward(self, pixels):
        enc = self.encoder
        x = pixels.permute(0, 3, 1, 2).contiguous() * 2 - 1
        x = enc.mid(enc.down(enc.conv_in(x)))
        moments = enc.quant_conv(enc.conv_out(F.silu(enc.norm_out(x))))
        return ideogram_latent(moments[:, :32], self.bn)
