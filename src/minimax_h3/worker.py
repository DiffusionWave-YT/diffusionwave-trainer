import argparse
import json
import os
import random
import time
from uuid import uuid4

from ideogram46_trainer.optimization import learning_rate, build_optimizer
from ideogram46_trainer.retention import CheckpointRetention
from . import project as pr
from .dataset import ready, review
from .geometry import microbatches


def order(items, repeat, seed, epoch):
    buckets = {}
    for item in items:
        buckets.setdefault(item.geometry, []).append(item)
    rng = random.Random(seed + epoch)
    groups = list(buckets.values())
    rng.shuffle(groups)
    result = []
    for group in groups:
        group = group * repeat
        rng.shuffle(group)
        result.extend(group)
    return result


def command(path):
    if path is None or not path.is_file():
        return ""
    value = path.read_text(encoding="utf-8").strip()
    path.unlink()
    return value


def train(c, report, job, control, full):
    import torch
    from .model import Engine
    from .export import publish

    run, signature = pr.plan(c, len(report.items), report.key, full)
    pr.check_space(c, run, full)
    job.mkdir(parents=True, exist_ok=False)
    pr.save(job / "profile.toml", c)
    pr.atomic(job / "config.json", json.dumps({"model": pr.ID, "full": full, "steps": run.steps}).encode())
    retention = CheckpointRetention(job, c["keep_checkpoints"] if c["prune_checkpoints"] else 0, 1)
    torch.manual_seed(c["seed"])
    rng = torch.Generator(device="cuda:0").manual_seed(c["seed"])
    print(f"H3 · {pr.variant(c)} · {run.steps} steps")
    if pr.native(c):
        print(f"Ref2VA · Pruned INT8 ConvRot · Training Adapter v3 × {c['adapter_strength']} · LoRA")
    model = Engine(c, full)
    trainable = dict(model.trainable.named_parameters())
    master = {k: p if p.dtype == torch.float32 else torch.nn.Parameter(p.detach().float()) for k, p in trainable.items()}
    optim = build_optimizer(master.values(), c, backend="h3")
    def sync():
        with torch.no_grad():
            for name, param in trainable.items():
                if param is not master[name]:
                    param.copy_(master[name])

    if c["resume"]:
        checkpoint = pr.local("rank-00.pt", pr.local(c["resume"]))
        loaded = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
        if (loaded["signature"], loaded["step"], loaded["position"]) != (signature, run.start, run.offset):
            raise ValueError("Checkpoint H3")
        if loaded["params"].keys() != master.keys():
            raise ValueError("H3 · checkpoint parameters")
        with torch.no_grad():
            for name, param in master.items():
                param.copy_(loaded["params"][name])
        sync()
        optim.load_state_dict(loaded["optimizer"])
        rng.set_state(loaded["rng"])
        del loaded

    def save(step, position):
        folder = job / "checkpoints" / f"step-{step:08d}"
        folder.mkdir(exist_ok=False, parents=True)
        marker = dict(signature=signature, step=step, position=position, full=full)
        torch.save(dict(**marker, params={k: v.detach() for k, v in master.items()},
                        optimizer=optim.state_dict(), rng=rng.get_state()), folder / "rank-00.pt")
        pr.atomic(folder / "complete.json", json.dumps(marker).encode())
        retention.after_save(step)
        print(f"Checkpoint guardado · {step}")

    position, epoch = run.offset, -1
    with (job / "metrics.jsonl").open("x", encoding="utf-8", buffering=1) as metrics:
        for step in range(run.start + 1, run.steps + 1):
            started = time.monotonic()
            lr = learning_rate(step-1, run.steps, c["lr"], c["lr_curve"], c["warmup"], c["lr_end_percent"], c["lr_final"])
            for group in optim.param_groups:
                group["lr"] = lr
            optim.zero_grad(set_to_none=True)
            model.trainable.zero_grad(set_to_none=True)
            batch = run.batch_size(position)
            losses = torch.zeros(3, device="cuda:0")
            pending = []
            for _ in range(batch):
                current, index = divmod(position, run.epoch_size)
                if current != epoch:
                    epoch = current
                    items = order(report.items, c["repeats"], c["seed"], current)
                pending.append(items[index])
                position += 1
            for bucket in microbatches(pending, c["batch_size"]):
                for subbatch in model.groups(report, bucket):
                    weight = len(subbatch) / batch
                    loss, video, audio = model.loss(subbatch, rng)
                    if not torch.isfinite(loss):
                        raise ValueError("H3 · loss NaN/Inf")
                    (loss * weight).backward()
                    losses += torch.stack((loss.detach(), video, audio)) * weight
            for name, param in trainable.items():
                if param.grad is None:
                    raise ValueError("H3 · no gradient · " + name)
                if param is not master[name]:
                    master[name].grad = param.grad.float()
                    param.grad = None
            norm = torch.nn.utils.clip_grad_norm_(list(master.values()), c["clip"], error_if_nonfinite=True)
            optim.step()
            sync()
            for gpu in range(c["gpus"]):
                torch.cuda.synchronize(gpu)
            row = dict(step=step, position=position, epoch_size=run.epoch_size, batch=batch, lr=lr,
                       loss=losses[0].item(), video_loss=losses[1].item(), audio_loss=losses[2].item(),
                       grad_norm=float(norm), seconds=time.monotonic()-started,
                       vram=max(torch.cuda.max_memory_allocated(i) for i in range(c["gpus"])) / 2**30)
            line = json.dumps(row, allow_nan=False)
            metrics.write(line + "\n")
            print(line, flush=True)
            cmd = command(control)
            if run.lora_due(step, position):
                number = position // run.epoch_size if run.lora_by_epoch else step
                publish(model, pr.output(c).file(number), step)
            if run.due(step, position, cmd):
                save(step, position)
            if cmd == "pause":
                print("PAUSED" if run.save_checkpoints else "PAUSED_MEMORY", flush=True)
                while cmd not in ("continue", "stop"):
                    time.sleep(.3)
                    cmd = command(control)
            if cmd == "stop":
                print("STOPPED" if run.save_checkpoints else "STOPPED_WITHOUT_CHECKPOINT")
                return
    if full:
        publish(model, pr.full_export(c, run), run.steps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["cache", "train", "full"])
    parser.add_argument("profile")
    parser.add_argument("--reviewed")
    parser.add_argument("--control")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    c = pr.read(pr.local(args.profile))
    report = review(c)
    if report.issues:
        raise ValueError("\n".join(report.issues[:20]))
    if args.reviewed and args.reviewed != report.key:
        raise ValueError("Dataset o pesos modificados / Dataset or weights changed")
    import torch
    if torch.cuda.device_count() < c["gpus"]:
        raise ValueError("GPU CUDA")
    for gpu in range(c["gpus"]):
        with torch.cuda.device(gpu):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError("BF16")
    if args.action == "cache":
        from .prepare import prepare
        prepare(c, report)
        if not ready(c, report):
            raise ValueError("H3 · cache")
        return
    if not ready(c, report):
        raise ValueError("Prepara la caché / Prepare cache")
    control = pr.local(args.control) if args.control else None
    if control and not control.is_relative_to(pr.local("configs/local/jobs")):
        raise ValueError("control")
    job = pr.local(f"{c['name']}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:6]}", pr.RUNS)
    train(c, report, job, control, args.action == "full")


if __name__ == "__main__":
    main()
