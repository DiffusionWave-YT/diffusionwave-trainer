import gc
import os
from types import SimpleNamespace
from uuid import uuid4

from PIL import Image
import numpy as np
import torch
from safetensors.torch import save_file, load_file
from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
from diffusers.modular_pipelines.modular_pipeline import PipelineState
from diffusers.modular_pipelines.minimax_h3 import before_denoise as layout, encoders as enc, references as refs
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import audio_latent_num_frames
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor, Qwen2TokenizerFast

from . import project as pr
from .audio import RATE, Scan, corrected
from .dataset import IMAGE, VIDEO, cache_file, media, valid_entry
from .geometry import FPS

DEVICE = torch.device("cuda:0")
PATCH = (1, 2, 2)


def store(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(f".{uuid4().hex}.part")
    try:
        tensors = {k: v.cpu().contiguous() for k, v in data.items()}
        if not all(torch.isfinite(v).all() for v in tensors.values() if v.is_floating_point()):
            raise ValueError(f"NaN/Inf · {path.name}")
        save_file(tensors, str(temp), metadata={"id": path.name})
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def decode(path, geometry=None):
    if path.suffix.lower() in IMAGE:
        with Image.open(path) as image:
            return refs.MiniMaxH3ImageReference(image.copy())
    if path.suffix.lower() in VIDEO:
        ref = refs.MiniMaxH3VideoReference.from_file(str(path))
        w, h, n = geometry or media(path, scan=Scan())[2]
        if ref.frames.shape != (n, h, w, 3) or ref.fps != FPS:
            raise ValueError(f"{path.name} · {ref.frames.shape} @ {ref.fps} FPS · "
                             f"Se esperaba / Expected ({n}, {h}, {w}, 3) @ {FPS} FPS")
        if geometry and not ref.has_audio:
            raise ValueError(f"{path.name} · audio")
    else:
        ref = refs.MiniMaxH3AudioReference.from_file(str(path))
    if ref.has_audio and (ref.sample_rate != RATE or ref.audio.shape[0] != 2):
        ref.audio = corrected(path)
        ref.sample_rate = RATE
    return ref


def conditions(c, item, target):
    if c["mode"] == "i2va":
        with Image.open(pr.local(item.first_image)) as image:
            if image.size != item.geometry[:2] or image.mode != "RGB":
                raise ValueError(f"I2VA · {item.first_image} · RGB {item.geometry[0]}×{item.geometry[1]}")
            return [image.copy()], []
    images = [Image.fromarray(target.frames[0 if a == "first" else -1]) for a in pr.ANCHORS.get(c["mode"], ())]
    return images, [decode(pr.local(p)) for p in item.refs]


def text_pass(c, tasks):
    if pr.native(c):
        from .conditioning import qwen
        processor = Qwen3VLProcessor.from_pretrained(pr.ASSETS / "processor", local_files_only=True)
        tokenizer = Qwen2TokenizerFast.from_pretrained(pr.ASSETS / "processor", local_files_only=True)
        processor.tokenizer = tokenizer
        encoder = qwen(c, DEVICE)
    else:
        root = pr.local(c["models"])
        processor = Qwen3VLProcessor.from_pretrained(root / "processor", local_files_only=True)
        tokenizer = Qwen2TokenizerFast.from_pretrained(root / "tokenizer", local_files_only=True)
        processor.tokenizer = tokenizer
        budgets = {i: int(torch.cuda.mem_get_info(i)[0] * .70) for i in range(c["gpus"])}
        budgets["cpu"] = "38GiB"
        encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            pr.component_path(c, "text_encoder"), local_files_only=True, dtype=torch.bfloat16, use_safetensors=True,
            device_map="auto", max_memory=budgets, offload_folder=str(pr.local("qwen-offload", pr.local(c["cache"])))
        ).eval()
    components = SimpleNamespace(text_encoder=encoder, tokenizer=tokenizer, processor=processor,
                                 _execution_device=DEVICE, text_encoder_layer=50, text_tag=1, video_tag=0, fps=FPS)
    step = enc.MiniMaxH3Ref2VATextEncoderStep() if c["mode"] == "ref2va" else enc.MiniMaxH3FL2VATextEncoderStep()
    for i, (item, path) in enumerate(tasks, 1):
        print(f"Qwen3-VL · {i}/{len(tasks)}")
        target = decode(pr.local(item.video), item.geometry) if c["mode"] in pr.ANCHORS and not item.first_image else None
        images, references = conditions(c, item, target)
        prompt = pr.local(item.caption).read_text(encoding="utf-8-sig").strip()
        state = PipelineState(values=dict(prompt=prompt, keyframes=images, normalized_references=references))
        _, state = step(components, state)
        store(path, {"text": state.get("prompt_embeds"), "tags": state.get("text_token_tags")})
        del target, images, references, state


def visual(vae, frames):
    pixels = torch.from_numpy(frames).permute(3, 0, 1, 2).unsqueeze(0).to(DEVICE)
    return enc.encode_vae_condition(vae, pixels, (.485, .456, .406), (.229, .224, .225))


def sound(vae, waveform, length=None):
    if length is not None:
        if abs(waveform.shape[-1] - length) > 32000 / FPS:
            raise ValueError("Audio / video sync")
        waveform = waveform[:, :length]
    z = vae.encode(waveform[:, None].to(DEVICE), return_dict=False)[0].mode().float().cpu().transpose(1, 2)
    if length is not None:
        required = length // 800
        if abs(z.shape[1] - required) > 1:
            raise ValueError("Audio latents / video sync")
        if z.shape[1] < required:
            raise ValueError("Audio demasiado corto / Audio too short")
        z = z[:, :required]
    return ((z - torch.tensor(vae.config.latents_mean)) / torch.tensor(vae.config.latents_std)).reshape(-1, 32)


def pack(c, item, tags, vae, audio_vae):
    target = decode(pr.local(item.video), item.geometry)
    images, references = conditions(c, item, target)
    z = visual(vae, target.frames)
    frames = item.geometry[2]
    audio_len = audio_latent_num_frames(frames)
    audio = sound(audio_vae, target.audio, audio_len * 800)
    videos = [visual(vae, np.array(image)[None]) for image in images]
    sounds = []
    for ref in references:
        if ref.kind != "audio":
            videos.append(visual(vae, np.array(ref.image)[None] if ref.kind == "image" else ref.frames))
        if ref.has_audio:
            sounds.append(sound(audio_vae, ref.audio))
    dims = (*z.shape[2:], audio_len, PATCH, 2, 2, 0)
    if references:
        packed = layout.MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
            tags, references, videos, sounds, *dims)
    else:
        packed = layout.MiniMaxH3PrepareLayoutStep.build_packed_sequence(tags, *dims, pr.ANCHORS.get(c["mode"], ()))
    pos, kinds, vi, ai, ti, nv, na = packed
    video_rows = torch.cat([layout.patchify_video_latents(v, PATCH) for v in [*videos, z]])
    audio_rows = torch.cat([*sounds, audio])
    if video_rows.shape != (len(vi), 96) or audio_rows.shape != (len(ai), 32):
        raise ValueError(f"H3 · {item.video} · layout")
    return dict(video=video_rows, audio=audio_rows, positions=pos, token_tags=kinds, video_indices=vi,
                audio_indices=ai, text_indices=ti, prefix=torch.tensor([nv, na]))


def av_pass(c, report, tasks):
    if pr.native(c):
        from .conditioning import vae as native_vae
        vae = native_vae(c, DEVICE)
        audio = native_vae(c, DEVICE, audio=True)
    else:
        vae = AutoencoderKLMiniMaxH3.from_pretrained(pr.component_path(c, "vae"), local_files_only=True, use_safetensors=True,
                                                     torch_dtype=torch.bfloat16).eval()
        del vae.decoder
        vae.to(DEVICE)
        audio = AutoencoderKLMiniMaxH3Audio.from_pretrained(pr.component_path(c, "audio_vae"), local_files_only=True,
                                                            use_safetensors=True).eval().to(DEVICE)
    for i, (item, path) in enumerate(tasks, 1):
        print(f"VAE · {i}/{len(tasks)}")
        tags = load_file(str(cache_file(c, report, item, True)))["tags"]
        store(path, pack(c, item, tags, vae, audio))


@torch.no_grad()
def prepare(c, report):
    for text in (True, False):
        tasks = []
        for item in report.items:
            path = cache_file(c, report, item, text)
            if c["refresh"] or not valid_entry(path, text):
                tasks.append((item, path))
        if tasks:
            if text:
                text_pass(c, tasks)
            else:
                av_pass(c, report, tasks)
            gc.collect()
            torch.cuda.empty_cache()
