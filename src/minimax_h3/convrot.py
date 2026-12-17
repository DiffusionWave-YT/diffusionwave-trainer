from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F


@lru_cache(maxsize=16)
def rotation(device, dtype):
    h4 = (1 - 2 * torch.eye(4).flip(1)) / 2
    h16 = torch.kron(h4, h4)
    return torch.kron(h16, h16).to(device=device, dtype=dtype)


class ConvRot(nn.Module):
    def __init__(self, weight, scale, device, stream, reverse_fc1=False):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        if (weight.dtype != torch.int8 or self.in_features % 256 or
                scale.shape != (self.out_features, 1) or scale.dtype != torch.float32):
            raise ValueError("INT8 ConvRot · weight / scale")
        self.register_buffer("packed", weight if stream else weight.to(device))
        self.register_buffer("scale", scale.to(device))
        self.reverse_fc1 = reverse_fc1

    def forward(self, x):
        basis = rotation(x.device, x.dtype)
        rotated = (x.reshape(-1, 256) @ basis).view_as(x)
        w = self.packed.to(x.device).to(x.dtype).mul_(self.scale)
        out = F.linear(rotated, w)
        if self.reverse_fc1:
            gate, value = out.chunk(2, -1)
            return torch.cat((value, gate), -1)
        return out


def take(reader, key, shape):
    tensor = reader.get_tensor(key)
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{key} · {tuple(tensor.shape)} != {tuple(shape)}")
    return tensor


def materialize(module, reader, key_for, device, dtype, stream=True):
    for path, layer in list(module.named_modules()):
        if not isinstance(layer, nn.Linear) or layer.bias is not None:
            continue
        key = key_for(path + ".weight")
        if reader.get_slice(key).get_dtype() != "I8":
            continue
        packed = take(reader, key, layer.weight.shape)
        scale = take(reader, key + "_scale", (layer.out_features, 1))
        module.set_submodule(path, ConvRot(packed, scale, device, stream, ".mlp.fc1." in key))
    for name, param in list(module.named_parameters()):
        key = key_for(name)
        tensor = take(reader, key, param.shape)
        if not tensor.is_floating_point():
            raise ValueError(key)
        parent, _, attr = name.rpartition(".")
        precision = dtype(key) if callable(dtype) else dtype
        setattr(module.get_submodule(parent), attr,
                nn.Parameter(tensor.to(device=device, dtype=precision), requires_grad=False))
    for name, value in list(module.named_buffers()):
        if name.endswith(".packed") or value.device == torch.device(device):
            continue
        parent, _, attr = name.rpartition(".")
        setattr(module.get_submodule(parent), attr, value.to(device))
