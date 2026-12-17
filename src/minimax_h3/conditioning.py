from types import SimpleNamespace

import torch
from torch import nn
from accelerate import init_empty_weights
from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
from safetensors import safe_open
from transformers import Qwen3VLConfig, Qwen3VLModel

from . import project as pr
from .convrot import materialize, take


class Layer50:
    dtype = torch.bfloat16

    def __init__(self, model):
        self.config = model.config
        self.net = model

    def model(self, **kwargs):
        kwargs["output_hidden_states"] = False
        state = self.net(**kwargs, return_dict=True).last_hidden_state
        return SimpleNamespace(hidden_states={50: state})


def skeleton_qwen():
    config = Qwen3VLConfig.from_pretrained(pr.ASSETS / "text_encoder", local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = Qwen3VLModel(config)
    model.language_model.layers = model.language_model.layers[:50]
    model.language_model.norm = nn.Identity()
    return model


def qwen(c, device):
    net = skeleton_qwen()
    with safe_open(str(pr.files(c, "text_encoder")[0]), framework="pt") as reader:
        materialize(net, reader, lambda key: key.replace("language_model.", "model."), device, torch.bfloat16)
    return Layer50(net.requires_grad_(False).eval())


def video_key(key):
    return (key.replace("encoder.down_blocks.", "encoder.down.").replace(".resnets.", ".block.")
            .replace(".downsamplers.0.", ".downsample.").replace(".conv_shortcut.", ".nin_shortcut."))


def skeleton_vae(audio):
    cls, name = (AutoencoderKLMiniMaxH3Audio, "audio_vae") if audio else (AutoencoderKLMiniMaxH3, "vae")
    config = cls.load_config(pr.ASSETS / name, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = cls.from_config(config)
    del model.decoder
    if audio:
        del model.dec_in_proj
        for layer in model.encoder.modules():
            if hasattr(layer, "weight_g"):
                nn.utils.remove_weight_norm(layer)
    else:
        del model.post_quant_conv
    return model


def vae(c, device, audio=False):
    name, channels = ("audio_vae", 32) if audio else ("vae", 24)
    model = skeleton_vae(audio)
    with safe_open(str(pr.files(c, name)[0]), framework="pt") as reader:
        materialize(model, reader, (lambda key: key) if audio else video_key, device, torch.float32)
        model.register_to_config(**{key: take(reader, key, (channels,)).float().tolist()
                                    for key in ("latents_mean", "latents_std")})
        if audio:
            model.pre_block.attn.zero_k_bias = take(reader, "pre_block.attn.zero_k_bias", (2048,)).to(device)
    return model.eval().requires_grad_(False)
