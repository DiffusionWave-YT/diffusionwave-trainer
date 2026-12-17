import gc
from pathlib import Path
import os
from uuid import uuid4

from trainer_app.weights import header
from . import project as pr

TAPS = tuple(range(2, 36, 3))
PROMPT = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, "
          "text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


def entries(c, report):
    root = pr.local(c["cache"])
    folders = {kind: pr.local(kind, root) for kind in ("text", "images")}
    def slot(kind, tag):
        path = folders[kind] / (pr.digest(tag) + ".safetensors")
        if path.is_symlink():
            raise ValueError(path.name)
        return path
    def text(caption):
        return slot("text", (report.encoder_keys["text_encoder_file"], caption))
    empty = text("") if c["caption_dropout"] else None
    rows = [(text(row["text"]), slot("images", (report.encoder_keys["vae_file"], row["target"],
                                               row["files"], row["source_size"]))) for row in report.items]
    return rows, empty


def valid(path, row=None):
    try:
        data = header(path)
        if set(data) != {"value"}:
            return False
        value = data["value"]
        shape = value["shape"]
        if value["dtype"] != "BF16":
            return False
        if row is None:
            return len(shape) == 3 and 1 <= shape[0] <= 512 and shape[1:] == [12, 2560]
        w, h = row["source_size"]
        return shape == [16, h//8, w//8]
    except (OSError, KeyError, ValueError, TypeError):
        return False


def tasks(c, report):
    rows, empty = entries(c, report)
    texts = {paths[0]: row["text"] for paths, row in zip(rows, report.items)}
    if empty:
        texts[empty] = ""
    images = {paths[1]: row for paths, row in zip(rows, report.items)}
    return texts, images


def ready(c, report):
    texts, images = tasks(c, report)
    return all(valid(p) for p in texts) and all(valid(p, r) for p, r in images.items())


def store(path, tensor):
    import torch
    from safetensors.torch import save_file
    value = tensor.detach().to("cpu", torch.bfloat16).contiguous()
    if not torch.isfinite(value).all():
        raise ValueError("Krea 2 · NaN/Inf")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{uuid4().hex}.part")
    try:
        save_file({"value": value}, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def tokenizer():
    import ideogram46_trainer.encoders as enc
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(enc.__file__).parent / "assets/qwen.json"))
    tok.no_padding()
    tok.no_truncation()
    return tok


def text_ids(tok, caption):
    prefix = tok.encode(PROMPT + caption, add_special_tokens=False).ids[:541]
    suffix = tok.encode(SUFFIX, add_special_tokens=False).ids
    return prefix + [151643]*(541-len(prefix)) + suffix, [True]*len(prefix) + [False]*(541-len(prefix)) + [True]*len(suffix)


def text_model():
    from accelerate import init_empty_weights
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel, Qwen3VLTextConfig
    cfg = Qwen3VLTextConfig(hidden_size=2560, intermediate_size=9728, num_hidden_layers=36,
                           num_attention_heads=32, num_key_value_heads=8, head_dim=128, use_cache=False,
                           max_position_embeddings=262144, vocab_size=151936, rms_norm_eps=1e-6,
                           rope_parameters=dict(rope_type="default", rope_theta=5000000.,
                                                mrope_section=[24, 20, 20], mrope_interleaved=True))
    with init_empty_weights(include_buffers=False):
        return Qwen3VLTextModel(cfg)


def encode_texts(c, jobs):
    import torch
    from safetensors import safe_open
    model = text_model()
    tok = tokenizer()
    with safe_open(str(pr.weight(c, "text_encoder_file")), framework="pt") as reader:
        params = {key: reader.get_tensor("model.language_model." + key).to("cuda:0", torch.bfloat16)
                  for key in model.state_dict()}
    model.load_state_dict(params, strict=True, assign=True)
    model.eval().requires_grad_(False).to("cuda:0")
    for i, (path, caption) in enumerate(jobs, 1):
        ids, visible = text_ids(tok, caption)
        mask = torch.tensor([visible], device="cuda:0")
        state = model(input_ids=torch.tensor([ids], device="cuda:0"), attention_mask=mask,
                      output_hidden_states=True, use_cache=False)
        text = torch.stack([state.hidden_states[k][0, 34:] for k in TAPS], dim=1)
        store(path, text[mask[0, 34:]])
        print(f"Qwen3-VL · {i}/{len(jobs)}", flush=True)


def encode_images(c, jobs):
    import torch
    from safetensors import safe_open
    from diffusers import AutoencoderKLQwenImage
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
    from ideogram46_trainer.prepare import image_pixels
    vae = AutoencoderKLQwenImage()
    vae.decoder = torch.nn.Identity()
    del vae.post_quant_conv
    with safe_open(str(pr.weight(c, "vae_file")), framework="pt") as reader:
        tensors = {k: reader.get_tensor(k) for k in reader.keys() if k.startswith(("encoder.", "conv1."))}
    vae.load_state_dict(convert_wan_vae_to_diffusers(tensors), strict=True)
    vae.eval().requires_grad_(False).to("cuda:0")
    mean, std = (torch.tensor(v, device="cuda:0").view(16, 1, 1) for v in
                 (vae.config.latents_mean, vae.config.latents_std))
    for i, (path, row) in enumerate(jobs, 1):
        pixels = image_pixels(pr.local(row["target"]), row["source_size"], False, row["files"][0])
        x = torch.from_numpy(pixels).to("cuda:0", torch.float32).permute(2, 0, 1) / 127.5 - 1
        z = vae.encode(x[None, :, None]).latent_dist.mode()[0, :, 0]
        store(path, (z - mean) / std)
        if not valid(path, row):
            raise ValueError("Krea 2 · VAE · " + row["target"])
        print(f"VAE · {i}/{len(jobs)}", flush=True)


def prepare(c, report):
    import torch
    texts, images = tasks(c, report)
    with torch.inference_mode():
        for stage, collection, encode in [(1, texts, encode_texts), (2, images, encode_images)]:
            jobs = [(p, v) for p, v in collection.items()
                    if c["refresh"] in (stage, 3) or not valid(p, v if stage == 2 else None)]
            if jobs:
                encode(c, jobs)
                gc.collect()
                torch.cuda.empty_cache()
