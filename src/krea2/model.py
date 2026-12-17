import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open


class Linear(nn.Linear):
    def forward(self, x):
        y = F.linear(x, self.weight.to(x), self.bias.to(x) if self.bias is not None else None)
        if hasattr(self, "down"):
            y = y + F.linear(F.linear(x, self.down.to(x)), self.up.to(x)) * self.multiplier
        return y

    def adapt(self, rank, alpha, device):
        self.multiplier = alpha / rank
        self.down = nn.Parameter(torch.empty(rank, self.in_features, device=device, dtype=torch.float32))
        self.up = nn.Parameter(torch.zeros(self.out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))


class Norm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return F.rms_norm(x.float(), (x.size(-1),), 1 + self.scale.float(), 1e-5).to(x.dtype)


def patches(z):
    b, c, h, w = z.shape
    return z.reshape(b, c, h//2, 2, w//2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c*4)


def rotary(length, height, width, device):
    indices = torch.arange(height * width, device=device)
    positions = torch.stack((indices // width, indices % width), dim=-1)
    inv = 1000. ** (-torch.arange(24, device=device, dtype=torch.float64) / 24)
    phase = (positions[..., None] * inv).flatten(1)
    phase = F.pad(phase, (16, 0, length, 0))
    return phase.cos().float(), phase.sin().float()


def rotate(x, angles):
    cos, sin = angles
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a*cos - b*sin, b*cos + a*sin), -1).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, width, kv):
        super().__init__()
        self.wq = Linear(width, width, False)
        self.wk = Linear(width, kv, False)
        self.wv = Linear(width, kv, False)
        self.wo = Linear(width, width, False)
        self.gate = Linear(width, width, False)
        self.qknorm = nn.ModuleDict(dict(qnorm=Norm(128), knorm=Norm(128)))

    def forward(self, x, angles=None, mask=None):
        def heads(linear):
            return linear(x).unflatten(-1, (-1, 128)).transpose(1, 2)
        q, k = self.qknorm.qnorm(heads(self.wq)), self.qknorm.knorm(heads(self.wk))
        if angles is not None:
            q, k = rotate(q, angles), rotate(k, angles)
        v = heads(self.wv)
        if mask is not None and k.size(1) != q.size(1):
            copies = q.size(1) // k.size(1)
            k, v = k.repeat_interleave(copies, 1), v.repeat_interleave(copies, 1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=q.size(1) != k.size(1))
        return self.wo(y.transpose(1, 2).flatten(2) * self.gate(x).sigmoid())


class Block(nn.Module):
    def __init__(self, text=False):
        super().__init__()
        width, kv, hidden = (2560, 2560, 6912) if text else (6144, 1536, 16384)
        self.prenorm, self.postnorm = Norm(width), Norm(width)
        self.attn = Attention(width, kv)
        self.mlp = nn.ModuleDict(dict(up=Linear(width, hidden, False), gate=Linear(width, hidden, False),
                                      down=Linear(hidden, width, False)))
        if not text:
            self.mod = nn.ParameterDict(dict(lin=nn.Parameter(torch.zeros(6*width))))

    def forward(self, x, vector=None, angles=None, mask=None):
        if vector is None:
            a, b, g, c, d, h = 0, 0, 1, 0, 0, 1
        else:
            a, b, g, c, d, h = (vector + self.mod.lin.to(vector)).chunk(6, -1)
        y = self.prenorm(x) * (1 + a) + b
        x = x + self.attn(y, angles, mask) * g
        y = self.postnorm(x) * (1 + c) + d
        return x + self.mlp.down(F.silu(self.mlp.gate(y)) * self.mlp.up(y)) * h


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.layerwise_blocks = nn.Sequential(Block(True), Block(True))
        self.projector = Linear(12, 1, False)
        self.refiner_blocks = nn.ModuleList([Block(True), Block(True)])

    def forward(self, text, mask):
        b, l = text.shape[:2]
        x = self.layerwise_blocks(text.flatten(0, 1))
        x = self.projector(x.transpose(1, 2)).reshape(b, l, -1)
        for layer in self.refiner_blocks:
            x = layer(x, mask=mask)
        return x


class Krea2(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = Linear(64, 6144)
        self.txtfusion = Fusion()
        self.txtmlp = nn.Sequential(Norm(2560), Linear(2560, 6144), nn.GELU(approximate="tanh"), Linear(6144, 6144))
        self.tmlp = nn.Sequential(Linear(256, 6144), nn.GELU(approximate="tanh"), Linear(6144, 6144))
        self.tproj = nn.Sequential(nn.GELU(approximate="tanh"), Linear(6144, 6*6144))
        self.blocks = nn.ModuleList(Block() for _ in range(28))
        self.last = nn.ModuleDict(dict(norm=Norm(6144), linear=Linear(6144, 64),
                                      modulation=nn.ParameterDict(dict(lin=nn.Parameter(torch.zeros(2, 6144))))))

    def forward(self, noisy, time, text, valid):
        b, _, h, w = noisy.shape
        mask = None if valid is None else valid[:, None, None, :]
        run = checkpoint if self.recompute else None
        context = (run(self.txtfusion, text, mask, use_reentrant=False) if run and self.full
                   else self.txtfusion(text, mask))
        x = torch.cat([self.txtmlp(context), self.first(patches(noisy))], dim=1)
        freq = torch.exp(-math.log(10000) * torch.arange(128, device=x.device).float() / 128)
        phases = time.float().reshape(b, 1, 1) * 1000 * freq
        t = self.tmlp(torch.cat((phases.cos(), phases.sin()), -1).to(x))
        vector = self.tproj(t)
        length = text.size(1)
        angles = rotary(length, h//2, w//2, x.device)
        if mask is not None:
            mask = F.pad(mask, (0, x.size(1) - length), value=True)
        for i, layer in enumerate(self.blocks):
            device = self.devices[i]
            if device != x.device:
                x, vector = x.to(device), vector.to(device)
                angles = tuple(a.to(device) for a in angles)
                mask = None if mask is None else mask.to(device)
            if run:
                x = run(layer, x, vector, angles, mask, use_reentrant=False, preserve_rng_state=False)
            else:
                x = layer(x, vector, angles, mask)
        scale, shift = (t.to(x) + self.last.modulation.lin.to(x)).chunk(2, 1)
        return self.last.linear(self.last.norm(x[:, length:]) * (1 + scale) + shift)


def load_model(c, path):
    from .project import block_device, lora_layout
    with torch.device("meta"):
        net = Krea2()
    net.full, net.recompute = c["full"], c["recompute"]
    net.devices = [torch.device("cuda", block_device(i, c["gpus"])) for i in range(28)]
    offloaded = set() if net.full else lora_layout(c)[0]
    expected = dict(net.named_parameters())
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if set(f.keys()) != set(expected):
            raise ValueError("Krea 2 · DiT · keys")
        for key, param in expected.items():
            value = f.get_tensor(key)
            if value.shape != param.shape or not value.is_floating_point():
                raise ValueError("Krea 2 · " + key)
            device = net.devices[-1] if key.startswith("last.") else net.devices[0]
            if key.startswith("blocks."):
                index = int(key.split(".")[1])
                device = net.devices[index]
                if index in offloaded and value.ndim == 2:
                    device = torch.device("cpu")
            dtype = torch.float32 if net.full or value.ndim == 1 else torch.bfloat16
            module, leaf = key.rsplit(".", 1)
            weight = value.to(device=device, dtype=dtype, copy=True)
            setattr(net.get_submodule(module), leaf, nn.Parameter(weight, requires_grad=net.full))
    if not net.full:
        for i in c["blocks"]:
            for projection in c["projections"]:
                net.blocks[i].get_submodule(projection).adapt(c["rank"], c["alpha"], net.devices[i])
    return net
