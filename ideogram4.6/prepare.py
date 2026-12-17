import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

from .dataset import cache_stamp, inspect_dataset
from .geometry import NATIVE, bucket_size
from .formats import FORMAT, MODELS, QWEN, VAE, model_directory
from trainer_app.weights import check_name


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(folder, *parts):
    tag = hashlib.sha256(json.dumps([FORMAT, *parts]).encode()).hexdigest()
    return f"{folder}/{tag}.safetensors"


def image_pixels(path, dims, reference, stamp):
    bucket_size(dims, reference)
    with open(path, "rb") as stream, Image.open(stream) as src:
        stat = os.fstat(stream.fileno())
        if (src.size != tuple(dims) or src.mode != "RGB" or
                (stat.st_size, stat.st_mtime_ns) != tuple(stamp)):
            raise ValueError(f"Image changed after review: {path}")
        return np.array(src, dtype=np.uint8)


def plan(args):
    report = inspect_dataset(args.data, args.include)
    empty = getattr(args, "empty_text", False)
    if report.issues:
        raise ValueError("\n".join(report.issues))
    models = Path(os.path.abspath(args.models))
    qwen, vae = getattr(args, "text_encoder_file", QWEN), getattr(args, "vae_file", VAE)
    if args.reviewed_index:
        stamp = cache_stamp(report.items, models, Path.cwd(), qwen, vae)
        if args.reviewed_index != f"index-{stamp}{'-dropout' if empty else ''}.json":
            raise ValueError("Los archivos cambiaron después de la revisión")
    hashes = {qwen: digest(models / qwen), vae: digest(models / vae)}
    items, texts, images, known = [], {}, {}, {}

    def latent(path, dims, ref, stamp):
        if path not in known:
            known[path] = key("latents", hashes[vae], digest(Path(path)), dims, NATIVE)
        rel = known[path]
        images[rel] = (Path(os.path.relpath(path)).as_posix(), dims, ref, stamp)
        return rel

    for row in report.items:
        refs, text = row["refs"], row["text"]
        rel = key("text", hashes[qwen], text, bool(refs))
        texts[rel] = (text, bool(refs))
        image = latent(row["target"], row["source_size"], False, row["files"][0])
        references = [latent(p, dims, True, stamp) for p, dims, stamp in
                      zip(refs, row["ref_sizes"], row["files"][1:], strict=True)]
        items.append(dict(text=rel, target=image, refs=references,
                          source_size=row["source_size"], ref_sizes=row["ref_sizes"]))
    names = {row["person"] for row in report.items}
    dataset = next(iter(names)) if len(names) == 1 else Path(args.data).resolve().name
    index = dict(format=FORMAT, examples=items, encoders=hashes, geometry=NATIVE, dataset=dataset)
    if empty:
        index["empty_text"] = key("text", hashes[qwen], "", False)
        texts[index["empty_text"]] = ("", False)
    return index, texts, images


def store(path, value):
    value = value.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    if not torch.isfinite(value).all():
        raise ValueError(f"Entrada de caché no finita: {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{uuid.uuid4().hex}.part")
    save_file({"value": value}, tmp, metadata={"format": FORMAT})
    os.replace(tmp, path)


@torch.inference_mode()
def encode(args):
    from .encoders import FluxEncoder, QwenText, caption_ids, load_encoder, tokenizer

    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("La caché requiere una GPU CUDA con soporte BF16")
    device = torch.device("cuda")
    if args.stage == "text":
        codec = tokenizer()
        model = load_encoder(QwenText, args.models / args.text_encoder_file, device)
        for n, (rel, (caption, editing)) in enumerate(jobs.items(), 1):
            print(f"Qwen · texto {n}/{len(jobs)}", flush=True)
            ids = caption_ids(codec, caption, editing)
            text = model(ids)
            if text.shape != (len(ids), 53248):
                raise ValueError("Representación inesperada de Qwen3-VL")
            store(args.cache / rel, text)
            del text
    else:
        vae = load_encoder(FluxEncoder, args.models / args.vae_file, device)
        for n, (rel, job) in enumerate(jobs.items(), 1):
            path, dims, _, _ = job
            print(f"VAE · imagen {n}/{len(jobs)} · {dims}", flush=True)
            pixels = torch.from_numpy(image_pixels(*job)).to(device, torch.float32).div_(255)[None]
            latent = vae(pixels)
            if latent.shape != (1, 128, dims[1] // 16, dims[0] // 16):
                raise ValueError(f"Latente VAE incompatible: {path}")
            store(args.cache / rel, latent[0])
            del pixels, latent


def main():
    parser = argparse.ArgumentParser(description=(
        'Caché local de Ideogram 4.6. Los codificadores se ejecutan en procesos separados.\n'
        '\n'
        'python -m ideogram46_trainer.prepare --data dataset\n'
        'Cada imagen debe tener un archivo .txt del mismo nombre en su carpeta.\n'
    ))
    parser.add_argument("--models", type=model_directory, default=MODELS)
    parser.add_argument("--text-encoder-file", type=check_name, default=QWEN)
    parser.add_argument("--vae-file", type=check_name, default=VAE)
    parser.add_argument("--data", type=Path, help="Carpeta de imágenes o de personajes")
    parser.add_argument("--include", action="append", default=[], help="Nombre de personaje que se incluirá")
    parser.add_argument("--reviewed-index", help=argparse.SUPPRESS)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--size", type=int, choices=[0], default=0, help=argparse.SUPPRESS)
    parser.add_argument("--index-name", default="index.json")
    parser.add_argument("--empty-text", action="store_true", help="Codificar el texto vacío para el descarte")
    parser.add_argument("--refresh", choices=("text", "images", "all"))
    parser.add_argument("--stage", choices=["text", "images"], help=argparse.SUPPRESS)
    parser.add_argument("--jobs", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stage:
        encode(args)
        return
    if args.data is None:
        roots = [p for p in (Path("dataset"), Path("datasets")) if p.is_dir()]
        if len(roots) != 1:
            parser.error("Selecciona explícitamente --data")
        args.data = roots[0]
    if args.reviewed_index:
        args.index_name = args.reviewed_index
    if Path(args.index_name).name != args.index_name or not args.index_name.endswith(".json"):
        parser.error("Nombre de índice inválido")
    print("Identificando pesos y datos…", flush=True)
    index, texts, images = plan(args)
    args.cache.mkdir(exist_ok=True, parents=True)
    for stage, jobs in (("text", texts), ("images", images)):
        pending = {rel: v for rel, v in jobs.items()
                   if args.refresh in (stage, "all") or not (args.cache / rel).is_file()}
        print(f"{stage} · {len(pending)} pendientes de {len(jobs)}", flush=True)
        if pending:
            path = args.cache / f".jobs-{uuid.uuid4().hex}.json"
            try:
                path.write_text(json.dumps(pending), encoding="utf-8")
                subprocess.run([sys.executable, "-u", "-m", "ideogram46_trainer.prepare",
                                "--stage", stage, "--cache", str(args.cache),
                                "--models", str(args.models), "--jobs", str(path),
                                "--text-encoder-file=" + args.text_encoder_file,
                                "--vae-file=" + args.vae_file], check=True)
            finally:
                path.unlink(missing_ok=True)
    tmp = args.cache / f".index-{uuid.uuid4().hex}.part"
    tmp.write_text(json.dumps(index, indent=2), encoding="utf-8")
    os.replace(tmp, args.cache / args.index_name)
    print(f"Caché preparada · {len(index['examples'])} ejemplos", flush=True)


if __name__ == "__main__":
    main()
