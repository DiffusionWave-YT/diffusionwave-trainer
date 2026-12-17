import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

WIDTH, HEADS, HEAD_DIM = 4608, 18, 256
BLOCKS, TEXT, MOD, INNER = 34, 53248, 512, 12288
PARAMETERS = 9_281_661_568


def pack(latent, factor=1):
    b, _, h, w = latent.shape
    gh, gw = h // factor, w // factor
    patches = latent.reshape(b, 32, 2, 2, gh, factor, gw, factor)
    return patches.permute(0, 4, 6, 5, 2, 7, 3, 1).reshape(b, gh * gw, 128 * factor**2)


def unpack(tokens, h, w):
    return (tokens.reshape(-1, h, w, 2, 2, 32)
            .permute(0, 5, 3, 4, 1, 2).reshape(-1, 128, h, w))


def grid(h, w, offset, device):
    i = torch.arange(h * w, device=device)
    return torch.stack((torch.zeros_like(i), i // w, i % w), dim=-1) + offset


def batch_positions(positions, image_start, padding):
    if padding is None:
        return positions.unsqueeze(0), None
    index = torch.arange(len(positions), device=positions.device)
    valid = index[None, :] >= padding[:, None]
    shift = (index < image_start)[None, :] * padding[:, None]
    return positions[None] - shift[:, :, None], valid[:, None, None, :]


def rotations(positions):
    i = torch.arange(HEAD_DIM // 2, device=positions.device)
    axes = torch.where(i < 60, i % 3, 0)
    inv = (5_000_000.0 ** (i.float() / (HEAD_DIM // 2))).reciprocal()
    phase = positions.index_select(-1, axes).float() * inv
    return phase.cos().unsqueeze(-2), phase.sin().unsqueeze(-2)


def rotate(x, cos, sin):
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.o = nn.Linear(WIDTH, WIDTH, bias=False)
        self.norm_q = nn.RMSNorm(HEAD_DIM, eps=1e-5)
        self.norm_k = nn.RMSNorm(HEAD_DIM, eps=1e-5)

    def forward(self, x, cos, sin, mask):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, HEADS, HEAD_DIM).unbind(2)
        q = rotate(self.norm_q(q), cos, sin)
        k = rotate(self.norm_k(k), cos, sin)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                          v.transpose(1, 2), attn_mask=mask)
        return self.o(y.transpose(1, 2).reshape(b, n, WIDTH))


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(WIDTH, INNER, bias=False)
        self.w2 = nn.Linear(INNER, WIDTH, bias=False)
        self.w3 = nn.Linear(WIDTH, INNER, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention()
        self.feed_forward = SwiGLU()
        self.attention_norm1 = nn.RMSNorm(WIDTH, eps=1e-5)
        self.attention_norm2 = nn.RMSNorm(WIDTH, eps=1e-5)
        self.ffn_norm1 = nn.RMSNorm(WIDTH, eps=1e-5)
        self.ffn_norm2 = nn.RMSNorm(WIDTH, eps=1e-5)
        self.adaln_modulation = nn.Linear(MOD, 4 * WIDTH)

    def forward(self, x, condition, cos, sin, mask):
        a, g, b, h = self.adaln_modulation(condition).chunk(4, dim=-1)
        attn = self.attention(self.attention_norm1(x) * (1 + a), cos, sin, mask)
        x = x + g.tanh() * self.attention_norm2(attn)
        hidden = self.feed_forward(self.ffn_norm1(x) * (1 + b))
        return x + h.tanh() * self.ffn_norm2(hidden)


class TimeEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp_in = nn.Linear(WIDTH, WIDTH)
        self.mlp_out = nn.Linear(WIDTH, WIDTH)

    def forward(self, t, dtype):
        i = torch.arange(WIDTH // 2, dtype=torch.float32, device=t.device)
        freq = torch.exp(i * (-math.log(10000) / (WIDTH // 2 - 1)))
        phase = (t.float().reshape(-1, 1) * 10000) * freq
        wave = torch.cat((phase.sin(), phase.cos()), -1).to(dtype)
        return self.mlp_out(F.silu(self.mlp_in(wave)))


class Output(nn.Module):
    def __init__(self):
        super().__init__()
        self.adaln_modulation = nn.Linear(MOD, WIDTH)
        self.linear = nn.Linear(WIDTH, 128)

    def forward(self, x, condition):
        gain = 1 + self.adaln_modulation(F.silu(condition))
        return self.linear(F.layer_norm(x, (WIDTH,), eps=1e-6) * gain)


class Ideogram46(nn.Module):

    def __init__(self, recompute=False):
        super().__init__()
        self.recompute = recompute
        self.input_proj = nn.Linear(128, WIDTH)
        self.llm_cond_norm = nn.RMSNorm(TEXT, eps=1e-6)
        self.llm_cond_proj = nn.Linear(TEXT, WIDTH)
        self.ref_latent_proj = nn.Linear(512, WIDTH)
        self.embed_image_indicator = nn.Embedding(2, WIDTH)
        self.reference_latent_indicator = nn.Embedding(2, WIDTH)
        self.t_embedding = TimeEmbedding()
        self.adaln_proj = nn.Linear(WIDTH, MOD)
        self.layers = nn.ModuleList(Block() for _ in range(BLOCKS))
        self.final_layer = Output()

    def forward(self, latent, t, text, references=(), text_padding=None):
        batch, _, h, w = latent.shape
        count = text.shape[1]
        device = latent.device
        pos = [torch.arange(count, device=device)[:, None].expand(-1, 3)]
        ref_tokens = []
        offset = count
        for ref in references:
            rh, rw = ref.shape[-2:]
            if rh % 2 or rw % 2:
                raise ValueError("La referencia debe medir múltiplos de 32 píxeles")
            ref_tokens.append(pack(ref, 2))
            pos.append(grid(rh // 2, rw // 2, offset, device))
            offset += max(rh, rw) // 2 + 1
        if offset >= 65536:
            raise ValueError("Las posiciones de condición se solapan con el objetivo")
        pos.append(grid(h, w, 65536, device))
        refs = torch.cat(ref_tokens, 1) if references else latent.new_empty((batch, 0, 512))
        image_start = count + refs.shape[1]
        positions, mask = batch_positions(torch.cat(pos), image_start, text_padding)
        cos, sin = rotations(positions)
        x = torch.cat((self.llm_cond_proj(self.llm_cond_norm(text)),
                       self.ref_latent_proj(refs), self.input_proj(pack(latent))), dim=1)
        index = torch.arange(x.shape[1], device=device)
        x = x + self.embed_image_indicator((index >= image_start).long())
        x = x + self.reference_latent_indicator(((index >= count) & (index < image_start)).long())
        c = F.silu(self.adaln_proj(self.t_embedding(t, latent.dtype)))[:, None, :]
        for layer in self.layers:
            if self.recompute and torch.is_grad_enabled():
                x = checkpoint(layer, x, c, cos, sin, mask, use_reentrant=False)
            else:
                x = layer(x, c, cos, sin, mask)
        return unpack(self.final_layer(x[:, image_start:], c), h, w)
