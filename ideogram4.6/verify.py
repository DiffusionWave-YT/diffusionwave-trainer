import argparse
import json
import math
import os
from pathlib import Path
import shutil
import uuid

import torch
from safetensors.torch import load_file

from .data import file_hash
from .formats import DIT, MODEL_ID, MODELS, weight_path
from .output import LoraOutput
from .runtime import Worker, inventory, materialize, projections


def tolerance(value):
    n = float(value)
    if not math.isfinite(n) or n < 0:
        raise argparse.ArgumentTypeError("Tolerancia inválida")
    return n


def validate_lora(model, weights, config):
    layers = {prefix: getattr(group, name) for prefix, group, name in projections(model)}
    targets = set(config.get("targets", layers))
    if not targets or not targets.issubset(layers):
        raise ValueError("Selección de proyecciones LoRA no válida")
    if weights.keys() != {f"{p}.{s}" for p in targets
                          for s in ("alpha", "lora_up.weight", "lora_down.weight")}:
        raise ValueError("LoRA incompleto o con claves ajenas")
    rank = config["rank"]
    for prefix in targets:
        layer = layers[prefix]
        a, b, alpha = (weights[f"{prefix}.{s}"] for s in ("lora_down.weight", "lora_up.weight", "alpha"))
        if (rank <= 0 or a.shape != (rank, layer.in_features) or b.shape != (layer.out_features, rank)
                or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16
                or alpha.ndim != 0 or alpha.dtype != torch.float32 or alpha.item() <= 0
                or not math.isclose(alpha.item(), config["alpha"], rel_tol=1e-6)
                or not all(torch.isfinite(v).all() for v in (a, b, alpha))):
            raise ValueError(f"Tensor de LoRA incompatible: {prefix}")
    return {k: layers[k] for k in sorted(targets)}


@torch.no_grad()
def apply_lora(layers, weights):
    for prefix, layer in layers.items():
        base = layer.weight
        a, b = (weights[f"{prefix}.lora_{s}.weight"].to(base.device, torch.float32) for s in ("down", "up"))
        scale = weights[f"{prefix}.alpha"].item() / a.shape[0]
        base.copy_(base.float().addmm_(b, a, alpha=scale))


def verified_output(path, output_name=None):
    run = path.parent.parent
    if path.name.startswith("dit_bf16-"):
        config = run / "config.json"
        if not output_name and config.is_file():
            output_name = json.loads(config.read_text(encoding="utf-8")).get("output_name")
        if output_name:
            step = int(path.stem.removeprefix("dit_bf16-"))
            return LoraOutput.for_model(Path("output"), MODEL_ID, output_name, False, full=True).file(step)
    return Path("exports") / run.name / path.name


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=(
        'Verificación local del candidato mediante las predicciones guardadas del DiT.\n'
        '\n'
        'python -m ideogram46_trainer.verify --candidate ARCHIVO --atol A --rtol R\n'
    ))
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--base", type=weight_path, default=MODELS / DIT)
    parser.add_argument("--output-name", help="Nombre del dataset para un DiT completo de una ejecución anterior")
    parser.add_argument("--atol", type=tolerance, required=True)
    parser.add_argument("--rtol", type=tolerance, required=True)
    args = parser.parse_args()
    path = args.candidate.resolve(strict=True)
    if path.parent.name != "staging" or path.suffix != ".safetensors":
        parser.error("Selecciona un candidato de runs/<id>/staging")
    lora = path.name.startswith("lora-")
    if not lora and not path.name.startswith("dit_bf16-"):
        parser.error("Tipo de candidato desconocido")
    if lora and args.output_name:
        parser.error("--output-name solo se admite para el DiT completo")
    output = verified_output(path, args.output_name)
    if output.exists():
        raise FileExistsError(output)
    device = torch.device("cuda")
    source = args.base if lora else path
    print("Verificando estructura del DiT…", flush=True)
    model = inventory(source, recompute=False)
    if lora:
        config = json.loads((path.parent.parent / "config.json").read_text(encoding="utf-8"))
        weights = load_file(path, device="cpu")
        layers = validate_lora(model, weights, config)
        if config["weights"] != file_hash(args.base):
            raise ValueError("El DiT base no coincide con la ejecución")
    model = materialize(model, source, Worker(0, 1, device), 0, 0, False, targets=()).eval()
    probe = load_file(path.parent.parent / "validation" / f"{path.stem}.probe.safetensors", device="cpu")
    x, text = probe["x"].to(device), probe["text"].to(device)
    refs = [probe[f"ref_{i}"].to(device) for i in range(sum(k.startswith("ref_") for k in probe))]
    def compare(level, key):
        print(f"Comparando {key}…", flush=True)
        sigma = torch.tensor([level / 10], device=device)
        result = model(x, 1 - sigma, text, refs)
        target = probe[key].float()
        if not torch.isfinite(target).all() or not torch.isfinite(result).all():
            raise FloatingPointError(key)
        torch.testing.assert_close(result.float().cpu(), target, atol=args.atol, rtol=args.rtol)

    if lora:
        compare(5, "base")
        apply_lora(layers, weights)
    for level in (1, 5, 9):
        compare(level, f"velocity_{level}")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(f".{uuid.uuid4().hex}.part")
    try:
        shutil.copyfile(path, tmp)
        os.link(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    print(output)


if __name__ == "__main__":
    main()
