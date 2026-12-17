import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from .checkpoint import LoRAEMA, restore, save_checkpoint, save_lora, stage, start_stage
from .retention import CheckpointRetention
from .output import LoraOutput
from .phases import source_signature, stage_numbering, validate_stage
from .data import Stream, collate, conditioned_batches, file_hash, load_index
from .formats import DIT, MODEL_ID, MODELS, weight_path
from .model import BLOCKS, PARAMETERS
from .optimization import (CURVES, OPTIMIZERS, SHIFT_CURVES, SHIFT_DEFAULTS, ShiftSchedule,
                           DEFAULT_LR_FINAL, learning_rate, optimization_signature,
                           DWExponential, DW_LIMITS, DW_SHAPES, SAMPLERS,
                           LORA_DEFAULTS, build_optimizer, recipe_signature, shifted_sigma)
from .runtime import clip_gradients, inventory, materialize, projections, workers
from .schedule import Numbering, resume_position, schedule


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("Debe ser un entero positivo")
    return n


def scalar(value):
    n = float(value)
    if not math.isfinite(n) or n <= 0:
        raise argparse.ArgumentTypeError("Debe ser un número positivo finito")
    return n


def parser():
    root = argparse.ArgumentParser(description=(
        'Entradas explícitas, tras instalar el paquete en el entorno CUDA.\n'
        '\n'
        'ideogram46 inspect --weights models/ideogram4.6/ideogram_4.6_bf16.safetensors\n'
        'ideogram46 lora --index cache/index.json --run runs/local --steps N\n'
        'torchrun --standalone --nproc-per-node=8 -m ideogram46_trainer.cli full --index cache/index.json --run runs/server --steps N\n'
    ), formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = root.add_subparsers(dest="mode", required=True)
    for mode in ("inspect", "full", "lora"):
        sub = modes.add_parser(mode)
        sub.add_argument("--weights", type=weight_path, default=MODELS / DIT)
        sub.add_argument("--index", type=Path, required=mode != "inspect")
        if mode == "inspect":
            continue
        full = mode == "full"
        sub.add_argument("--run", type=Path, required=True, help="Directorio nuevo de ejecución")
        sub.add_argument("--steps", type=positive, required=full, help="Total de actualizaciones")
        saves = sub.add_mutually_exclusive_group()
        saves.add_argument("--no-checkpoints", action="store_true", help="Omitir los checkpoints de reanudación")
        sub.add_argument("--keep-checkpoints", type=positive, default=0,
                         help="Conservar solo los N checkpoints más recientes de esta ejecución")
        saves.add_argument("--save-every", type=positive, default=1000, help="Guardar cada N actualizaciones")
        sub.set_defaults(epochs=None, repeats=1, save_every_epochs=None, lora_every_epochs=0, lora_every_steps=0,
                         optimizer="adamw",
                         lr_curve="constant", warmup=0, lr_end_percent=10, **SHIFT_DEFAULTS)
        sub.add_argument("--output-name", help="Nombre del dataset para los archivos de salida")
        sub.add_argument("--shift", type=scalar, default=1., help="Shift inicial de sigma. 1 = neutro")
        sub.add_argument("--shift-curve", choices=SHIFT_CURVES)
        sub.add_argument("--shift-final", type=scalar)
        sub.add_argument("--shift-start-percent", type=int)
        sub.add_argument("--shift-end-percent", type=int)
        sub.add_argument("--shift-stage", action="append", nargs=2, metavar=("PERCENT", "SHIFT"))
        origin = sub.add_mutually_exclusive_group()
        origin.add_argument("--resume", type=Path, help="Carpeta de un paso completo")
        sub.set_defaults(stage_source=None, keep_optimizer=False, **LORA_DEFAULTS)
        sub.add_argument("--timestep-sampling", choices=tuple(SAMPLERS))
        sub.add_argument("--dw-shape", choices=tuple(DW_SHAPES))
        for key in DW_LIMITS:
            sub.add_argument("--" + key.replace("_", "-"), type=float)
        sub.add_argument("--logit-mean", type=float)
        sub.add_argument("--logit-std", type=scalar)
        sub.add_argument("--batch-size", type=positive, default=1, help="Máximo de imágenes por GPU y pase")
        sub.add_argument("--accumulate", type=positive, default=1 if full else 4)
        sub.add_argument("--lr", type=scalar, default=1e-6 if full else 5e-5)
        sub.add_argument("--lr-curve", choices=CURVES)
        sub.add_argument("--warmup", type=int, help="Actualizaciones de calentamiento lineal")
        sub.add_argument("--lr-end-percent", type=int, help="Porcentaje final para lineal, coseno y cuadrática")
        sub.add_argument("--lr-final", type=scalar, default=DEFAULT_LR_FINAL,
                         help="Tasa final absoluta para la curva exponencial")
        sub.add_argument("--clip", type=scalar, default=1.0)
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--recompute", action=argparse.BooleanOptionalAction, default=not full)
        if full:
            sub.add_argument("--reshard", action=argparse.BooleanOptionalAction, default=False,
                             help="Liberar cada bloque después del forward y reagruparlo en backward")
            sub.set_defaults(rank=None, alpha=None)
        else:
            origin.add_argument("--stage-source", type=Path, help="Checkpoint o LoRA para iniciar otra etapa")
            sub.add_argument("--keep-optimizer", action="store_true", help="Heredar momentos del checkpoint")
            sub.add_argument("--rank", type=positive, default=16)
            sub.add_argument("--caption-dropout", type=float)
            sub.add_argument("--ema", action="store_true")
            sub.add_argument("--ema-decay", type=scalar)
            sub.add_argument("--ema-cpu", action="store_true", default=False)
            sub.add_argument("--alpha", type=scalar, default=16.0)
            sub.add_argument("--targets", nargs="+")
            sub.add_argument("--adapter", type=weight_path)
            sub.add_argument("--strength", type=scalar, default=1.0)
            sub.add_argument("--beta1", type=float, default=0.9)
            sub.add_argument("--beta2", type=float, default=0.999)
            sub.add_argument("--eps", type=scalar, default=1e-8)
            sub.add_argument("--decay", type=float, default=0.0)
            sub.add_argument("--optimizer", choices=tuple(OPTIMIZERS))
            sub.add_argument("--epochs", type=positive, help="Épocas totales, tiene prioridad sobre --steps")
            sub.add_argument("--repeats", type=positive, default=1, help="Pasadas por el dataset en cada época")
            lora_saves = sub.add_mutually_exclusive_group()
            lora_saves.add_argument("--lora-every-epochs", type=positive, help="Guardar LoRA cada N épocas completas")
            lora_saves.add_argument("--lora-every-steps", type=positive, help="Guardar LoRA cada N pasos del optimizador")
            saves.add_argument("--save-every-epochs", type=positive, help="Guardar cada N épocas completas")
            sub.add_argument("--stage-final", action="store_true", help="Preparar validación del LoRA final")
            sub.add_argument("--stage-every-save", action="store_true",
                             help="Preparar un LoRA para validación en cada guardado programado")
            sub.add_argument("--control", type=Path)
            sub.set_defaults(reshard=False)
    return root


def sample_noise(target, positions, seed, shift, sampling="uniform", mean=1., std=1., config=None):
    if sampling not in SAMPLERS:
        raise ValueError(sampling)
    dw = DWExponential.from_config(config or {}) if sampling == "dw_exp" else None
    generator = torch.Generator(device=target.device)
    noise = torch.empty_like(target, dtype=torch.float32)
    levels = []
    for sample, position in zip(noise, positions, strict=True):
        generator.manual_seed((seed + position) % (2**63))
        torch.randn(sample.shape, device=target.device, generator=generator, out=sample)
        if dw:
            levels.append(dw.sample(random.Random(f"dw_exp/{seed}/{position}").random()))
            continue
        if sampling == "logit_normal":
            levels.append(torch.randn((1,), generator=generator, device=target.device).mul_(std).add_(mean).sigmoid_())
            continue
        group, slot = divmod(position, 4)
        strata = [0, 1, 2, 3]
        random.Random(f"{seed}/{group}").shuffle(strata)
        u = torch.rand((1,), generator=generator, device=target.device)
        levels.append((strata[slot] + u) * 0.25)
    sigma = torch.tensor(levels, device=target.device, dtype=torch.float32) if dw else torch.cat(levels)
    sigma = sigma.clamp(1e-7, 1 - 1e-7)
    if shift != 1:
        sigma = shifted_sigma(sigma, shift).clamp(1e-7, 1 - 1e-7)
    return noise, sigma


def flow_loss(model, example, seed, positions, shift, padding, sampling="uniform", mean=1., std=1., config=None):
    text, target, refs = example
    noise, sigma = sample_noise(target, positions, seed, shift, sampling, mean, std, config)
    z = target.float()
    x = torch.lerp(z, noise, sigma[:, None, None, None]).to(torch.bfloat16)
    prediction = model(x, 1 - sigma, text, refs, text_padding=padding)
    return (prediction.float() - (z - noise)).square().mean()


def shift_schedule(args):
    config = vars(args).copy()
    if args.shift_stage:
        if args.shift_curve != "staged":
            raise ValueError("--shift-stage requiere --shift-curve staged")
        config["shift_stages"] = [[int(p), float(v)] for p, v in args.shift_stage]
    return ShiftSchedule.from_config(config)


def profile(args, worker):
    result = {
        "schema": 1, "mode": args.mode, "world": worker.world,
        "seed": args.seed, "lr": args.lr, "accumulate": args.accumulate,
        "rank": args.rank, "alpha": args.alpha, "clip": args.clip,
        "reshard": args.reshard, "recompute": args.recompute,
        "index": file_hash(args.index), "weights": file_hash(args.weights),
        "microbatch": args.batch_size,
    }
    result.update(optimization_signature(args.optimizer, args.lr_curve, args.warmup,
                                         args.lr_end_percent, args.shift, args.steps, args.lr_final))
    result.update(shift_schedule(args).signature(args.steps))
    result.update(recipe_signature(vars(args)))
    if args.mode == "lora":
        if args.repeats != 1:
            result["repeats"] = args.repeats
        if args.targets:
            result["targets"] = sorted(set(args.targets))
        if args.adapter:
            result.update(adapter=file_hash(args.adapter), strength=args.strength)
        if args.optimizer == "adafactor":
            result.update(decay=args.decay)
        elif (args.beta1, args.beta2, args.eps, args.decay) != (0.9, 0.999, 1e-8, 0.0):
            result.update(beta1=args.beta1, beta2=args.beta2, eps=args.eps, decay=args.decay)
    return result


def request(control):
    if control and control.is_file():
        command = control.read_text(encoding="utf-8").strip()
        control.unlink(missing_ok=True)
        return command
    return None


def train(args, worker, model, rows):
    full = worker.world > 1
    control = None if full else args.control
    if not full:
        if args.targets and not set(args.targets) <= {p for p, _, _ in projections(model)}:
            raise ValueError("Proyección LoRA desconocida")
        if not (0 <= args.beta1 < 1 and 0 <= args.beta2 < 1 and 0 <= args.decay < math.inf):
            raise ValueError("Configuración de optimizador no válida")
    start = offset = 0
    base = stage_numbering(args.stage_source) if args.stage_source else Numbering()
    if args.resume:
        info = json.loads((args.resume / "complete.json").read_text(encoding="utf-8"))
        base = Numbering.from_marker(info)
        start, offset = info["step"] - base.steps, resume_position(args.resume, info)
    plan = schedule(len(rows) * args.repeats, args.batch_size * args.accumulate * worker.world,
                    args.epochs or args.steps, bool(args.epochs),
                    args.save_every_epochs or args.save_every, bool(args.save_every_epochs), start, offset,
                    lora_every=args.lora_every_epochs or args.lora_every_steps,
                    lora_by_epoch=not args.lora_every_steps, save_checkpoints=not args.no_checkpoints, base=base)
    stage_final = full or args.stage_final or args.stage_every_save
    if not plan.save_checkpoints and not stage_final and not plan.lora_saves:
        raise ValueError("El plan no guarda pesos. Ajusta el intervalo de LoRA o activa los checkpoints.")
    output = None
    if full:
        args.output_name = args.output_name or rows.dataset
        if args.output_name:
            dest = LoraOutput.for_model(Path("output"), MODEL_ID, args.output_name, False, full=True)
            conflict = dest.conflict([plan.steps])
            if conflict:
                raise FileExistsError(conflict)
    if plan.lora_every:
        output = LoraOutput.for_model(Path("output"), MODEL_ID, args.output_name, plan.lora_by_epoch)
        conflict = output.conflict(plan.lora_saves, include_ema=args.ema)
        if conflict:
            raise FileExistsError(f"El LoRA ya existe: {conflict}")
    args.steps = plan.steps
    shifts = shift_schedule(args)
    if start >= args.steps:
        raise ValueError("La duración debe superar el progreso del checkpoint")
    if not 0 <= args.warmup < args.steps or not 0 <= args.lr_end_percent <= 100:
        raise ValueError("Revisa el calentamiento y el porcentaje final de LR")
    print("Verificando las huellas de los archivos…", flush=True)
    signature = profile(args, worker)
    if args.resume and info["signature"] != signature:
        raise ValueError("El perfil, el plan de LR, los datos, los pesos o la topología han cambiado")
    if args.stage_source:
        validate_stage(source_signature(args.stage_source), signature, args.keep_optimizer)
    if worker.world > 1:
        import torch.distributed as dist
        profiles = [None] * worker.world
        dist.all_gather_object(profiles, signature)
        if any(item != signature for item in profiles):
            raise ValueError("Los procesos no comparten perfil, datos y pesos")
    if worker.rank == 0:
        print(json.dumps({"parameters": PARAMETERS, "world": worker.world,
                          "profile": args.mode, "batch": plan.batch, "microbatch": args.batch_size,
                          "device": torch.cuda.get_device_name(worker.device)}), flush=True)
    torch.manual_seed(args.seed)
    model = materialize(model, args.weights, worker, args.rank, args.alpha, args.reshard,
                        **({} if full else dict(targets=args.targets, adapter=args.adapter,
                                                strength=args.strength)))
    params = [p for p in model.parameters() if p.requires_grad]
    if not full and any(p.dtype != torch.float32 for p in params):
        raise ValueError("Los parámetros entrenables LoRA deben ser FP32")
    optimizer = build_optimizer(params, vars(args), backend="ideogram")
    ema = None
    if args.resume:
        if args.ema:
            ema = LoRAEMA(model, args.ema_decay, args.ema_cpu)
        if restore(args.resume, model, optimizer, signature, worker, ema=ema) != info:
            raise ValueError("El checkpoint cambió mientras se leía")
    elif args.stage_source:
        start_stage(args.stage_source, model, optimizer, signature, worker, args.keep_optimizer)
        print("Nueva etapa LoRA · " + ("optimizador conservado" if args.keep_optimizer else "optimizador nuevo"),
              flush=True)
    if args.ema and not args.resume:
        ema = LoRAEMA(model, args.ema_decay, args.ema_cpu)
    if worker.rank == 0:
        args.run.mkdir(exist_ok=False, parents=True)
        (args.run / "config.json").write_text(
            json.dumps(dict(signature, **base.fields(), steps=args.steps, start=start, start_position=offset,
                            end_position=plan.total, epoch_size=plan.epoch_size, epochs=args.epochs,
                            save_every=plan.interval, save_epochs=plan.save_epochs,
                            save_checkpoints=plan.save_checkpoints, keep_checkpoints=args.keep_checkpoints,
                            stage_final=stage_final, stage_every_save=not full and args.stage_every_save,
                            lora_every_epochs=args.lora_every_epochs, lora_every_steps=args.lora_every_steps,
                            stage_source=Path(os.path.relpath(args.stage_source)).as_posix() if args.stage_source else "",
                            keep_optimizer=args.keep_optimizer, output_name=args.output_name), indent=2), encoding="utf-8")
    worker.barrier()
    retention = CheckpointRetention(args.run, args.keep_checkpoints, worker.world)
    stream = Stream(rows, args.seed)
    model.train()
    first = offset
    for step in range(start, args.steps):
        then = time.monotonic()
        lr = learning_rate(step, args.steps, args.lr, args.lr_curve, args.warmup, args.lr_end_percent, args.lr_final)
        shift = shifts.value(step, args.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        count = plan.batch_size(first) // worker.world
        optimizer.zero_grad(set_to_none=True)
        stats = torch.zeros(2, device=worker.device)
        largest = 0
        batches = stream.batches(first, count, args.batch_size, worker.rank, worker.world)
        groups = (group for batch in batches
                  for group in conditioned_batches(rows, batch, args.seed, args.caption_dropout))
        for positions, items in groups:
            example, padding = collate(items, worker.device)
            loss = flow_loss(model, example, args.seed, positions, shift, padding,
                             args.timestep_sampling, args.logit_mean, args.logit_std, vars(args))
            weighted = loss * (len(items) / count)
            weighted.backward()
            stats[0] += weighted.detach()
            largest = max(largest, len(items))
            if example[2]:
                stats[1] += 1
            del example, padding, loss, weighted
        worker.sum(stats)
        if not torch.isfinite(stats[0]):
            raise FloatingPointError("Pérdida no finita")
        if worker.world > 1 and not stats[1].item():
            for param in model.ref_latent_proj.parameters():
                param.grad = None
        norm = clip_gradients(params, worker, args.clip)
        optimizer.step()
        if ema is not None:
            ema.update()
        done = step + 1
        global_step = base.steps + done
        first += count * worker.world
        if worker.rank == 0:
            line = json.dumps({"step": global_step, **base.fields(), "lr": lr, "shift": shift,
                               "loss": stats[0].item() / worker.world,
                               "position": first, "epoch_size": plan.epoch_size, "epochs": args.epochs,
                               "grad_norm": norm.item(), "batch": count * worker.world, "microbatch": largest,
                               "seconds": time.monotonic() - then,
                               "vram": torch.cuda.max_memory_allocated() / 2**30})
            print(line, flush=True)
            with (args.run / "metrics.jsonl").open("a", encoding="utf-8") as log:
                log.write(line + "\n")
        command = request(control)
        scheduled = plan.due(done, first)
        if plan.due(done, first, command):
            optimizer.zero_grad(set_to_none=True)
            save_checkpoint(args.run, model, optimizer, done, signature, worker, first, plan.epoch_size, base=base, ema=ema)
            print(f"Checkpoint guardado · paso {global_step}", flush=True)
            if worker.rank == 0:
                retention.after_save(global_step)
        if output and plan.lora_due(done, first):
            save_lora(output, model, worker, global_step, base.epochs + first // plan.epoch_size, ema=ema)
        if not full and args.stage_every_save and scheduled and done < args.steps and command != "stop":
            stage(args.run, model, worker, global_step, stream.example(0, worker.device))
            model.train()
        if command == "pause" and done < args.steps:
            print("PAUSED" if plan.save_checkpoints else "PAUSED_MEMORY", flush=True)
            while command not in ("continue", "stop"):
                time.sleep(0.25)
                command = request(control)
        if command == "stop":
            print("STOPPED" if plan.save_checkpoints else "STOPPED_WITHOUT_CHECKPOINT", flush=True)
            return
    if stage_final:
        print("Generando candidato y controles de paridad…", flush=True)
        stage(args.run, model, worker, base.steps + args.steps, stream.example(0, worker.device))


def main():
    options = parser()
    args = options.parse_args()
    if args.mode != "inspect":
        try:
            shift_schedule(args)
            recipe_signature(vars(args))
        except ValueError as exc:
            options.error(str(exc))
    if args.mode == "lora" and args.keep_optimizer and not args.stage_source:
        options.error("--keep-optimizer requiere --stage-source")
    if args.mode != "inspect" and args.no_checkpoints and (args.keep_checkpoints or getattr(args, "stage_every_save", False)):
        options.error("--no-checkpoints es incompatible con --keep-checkpoints y --stage-every-save")
    if args.mode == "lora" and not (args.epochs or args.steps):
        options.error("Selecciona --epochs o --steps")
    if args.mode == "lora" and bool(args.lora_every_epochs or args.lora_every_steps) != bool(args.output_name):
        options.error("Usa --output-name con --lora-every-epochs o --lora-every-steps")
    model = inventory(args.weights, getattr(args, "recompute", False))
    rows = load_index(args.index) if args.index else []
    if getattr(args, "caption_dropout", 0) and rows.empty_text is None:
        options.error("Prepara la caché con --empty-text antes de usar caption dropout")
    if args.mode == "inspect":
        print(json.dumps({"blocks": BLOCKS, "parameters": PARAMETERS,
                          "tensors": len(model.state_dict()), "cached_examples": len(rows)}))
        return
    if args.run.exists():
        raise FileExistsError("Elige un directorio nuevo, también al reanudar")
    if not 0 <= args.seed < 2**63 or (args.rank and args.rank > 4608):
        raise ValueError("Semilla o rango LoRA inválido")
    with workers(args.mode == "full") as worker, torch.autocast(device_type="cuda", enabled=False):
        train(args, worker, model, rows)


if __name__ == "__main__":
    main()
