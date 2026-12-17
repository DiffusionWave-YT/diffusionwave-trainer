import argparse
import json
import os
import random
import time
from uuid import uuid4

from ideogram46_trainer.optimization import ShiftSchedule, learning_rate, build_optimizer
from ideogram46_trainer.retention import CheckpointRetention
from . import project as pr
from . import cache


def epoch_order(c, rows, epoch):
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(tuple(row["source_size"]), []).append(index)
    rng = random.Random(c["seed"] + epoch)
    batches = list(groups.values())
    rng.shuffle(batches)
    order = []
    for group in batches:
        repeated = group * c["repeats"]
        rng.shuffle(repeated)
        order.extend(repeated)
    return order


def batches(c, rows, order, position, batch):
    pending = []
    for pos in range(position, position + batch):
        epoch, slot = divmod(pos, len(rows)*c["repeats"])
        if epoch not in order:
            order.clear()
            order[epoch] = epoch_order(c, rows, epoch)
        index = order[epoch][slot]
        if pending and (len(pending) == c["batch_size"] or
                        rows[index]["source_size"] != rows[pending[0][1]]["source_size"]):
            yield pending
            pending = []
        pending.append((pos, index))
    if pending:
        yield pending


def read_batch(c, batch, entries):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from safetensors.torch import load_file
    loaded = {}

    def read(path):
        if path not in loaded:
            loaded[path] = load_file(str(path))["value"]
        return loaded[path]

    rows, empty = entries
    texts, images, positions = [], [], []
    for pos, index in batch:
        text, image = rows[index]
        if empty and random.Random(f"k2/{c['seed']}/{pos}").random() < c["caption_dropout"]:
            text = empty
        texts.append(read(text))
        images.append(read(image))
        positions.append(pos)
    if len(positions) == 1:
        return texts[0].unsqueeze(0), images[0].unsqueeze(0), None, positions
    lengths = [len(t) for t in texts]
    valid = None
    if min(lengths) != max(lengths):
        valid = torch.arange(max(lengths))[None] < torch.tensor(lengths)[:, None]
    text = torch.stack(texts) if valid is None else pad_sequence(texts, batch_first=True)
    return text, torch.stack(images), valid, positions


def flow_loss(net, c, batch, entries, shift):
    import torch
    from ideogram46_trainer.cli import sample_noise
    from .model import patches
    text, images, valid, positions = read_batch(c, batch, entries)
    if valid is not None:
        valid = valid.to("cuda:0")
    text = text.to("cuda:0")
    z = images.to("cuda:0", torch.float32)
    noise, sigma = sample_noise(z, positions, c["seed"], shift, c["timestep_sampling"], c["logit_mean"], c["logit_std"], c)
    noisy = torch.lerp(z, noise, sigma[:, None, None, None])
    prediction = net(noisy.bfloat16(), sigma, text, valid)
    return (prediction.float() - patches(noise - z).to(prediction.device)).square().mean()


def command(path):
    if path is None or not path.is_file():
        return ""
    cmd = path.read_text(encoding="utf-8").strip()
    path.unlink()
    return cmd


def train(c, report, control):
    import torch
    from ideogram46_trainer.checkpoint import LoRAEMA
    from .model import load_model
    from .export import publish
    run, signature = pr.plan(c, report)
    pr.check_space(c, run)
    out = pr.output(c)
    rows = cache.entries(c, report)
    job = pr.local(f"runs/krea2/{c['name']}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:6]}")
    job.mkdir(parents=True, exist_ok=False)
    pr.save(job / "profile.toml", c)
    pr.atomic(job / "config.json", json.dumps(dict(model=pr.ID, full=c["full"], steps=run.steps)).encode())
    retention = CheckpointRetention(job, c["keep_checkpoints"] if c["prune_checkpoints"] else 0, 1)
    torch.manual_seed(c["seed"])
    print(f"Krea 2 · {'Full Fine-Tuning' if c['full'] else 'LoRA'} · {c['gpus']} GPU · {run.steps} steps")
    net = load_model(c, pr.weight(c, "dit_file"))
    params = {k: v for k, v in net.named_parameters() if v.requires_grad}
    if sum(p.numel() for p in params.values()) != pr.count(c):
        raise ValueError("Krea 2 · trainable parameter count")
    optim = build_optimizer(params.values(), c, backend="krea2")
    ema = LoRAEMA(net, c["ema_decay"], c["ema_cpu"]) if c["ema"] else None
    if c["resume"]:
        previous = torch.load(pr.local("rank-00.pt", pr.local(c["resume"])), weights_only=True, mmap=True, map_location="cpu")
        if (previous["signature"], previous["step"], previous["position"]) != (signature, run.start, run.offset):
            raise ValueError("Krea 2 · checkpoint")
        if previous["params"].keys() != params.keys():
            raise ValueError("Krea 2 · checkpoint parameters")
        with torch.no_grad():
            for key, value in params.items():
                if previous["params"][key].shape != value.shape:
                    raise ValueError(key)
                value.copy_(previous["params"][key])
        optim.load_state_dict(previous["optimizer"])
        if ema:
            ema.load(previous["ema"])
        del previous

    def save(step, position):
        folder = job / "checkpoints" / f"step-{step:08d}"
        folder.mkdir(parents=True, exist_ok=False)
        marker = dict(step=step, position=position, signature=signature, full=c["full"])
        torch.save(dict(**marker, params={k: v.detach() for k, v in params.items()},
                        optimizer=optim.state_dict(), ema=ema.state_dict() if ema else None), folder / "rank-00.pt")
        pr.atomic(folder / "complete.json", json.dumps(marker).encode())
        retention.after_save(step)
        print(f"Checkpoint guardado · {step}", flush=True)

    shifts = ShiftSchedule.from_config(c)
    position, order = run.offset, {}
    with (job / "metrics.jsonl").open("x", encoding="utf-8", buffering=1) as metrics:
        for step in range(run.start+1, run.steps+1):
            started = time.monotonic()
            lr = learning_rate(step-1, run.steps, c["lr"], c["lr_curve"], c["warmup"], c["lr_end_percent"], c["lr_final"])
            shift = shifts.value(step-1, run.steps)
            for group in optim.param_groups:
                group["lr"] = lr
            optim.zero_grad(set_to_none=True)
            n = run.batch_size(position)
            total_loss = 0.
            for group in batches(c, report.items, order, position, n):
                loss = flow_loss(net, c, group, rows, shift) * (len(group) / n)
                if not torch.isfinite(loss):
                    raise ValueError("Krea 2 · loss NaN/Inf")
                loss.backward()
                total_loss += loss.item()
            position += n
            if any(v.grad is None for v in params.values()):
                raise ValueError("Krea 2 · missing gradient")
            norm = torch.nn.utils.clip_grad_norm_(list(params.values()), c["clip"], error_if_nonfinite=True)
            optim.step()
            if ema:
                ema.update()
            for gpu in range(c["gpus"]):
                torch.cuda.synchronize(gpu)
            vram = [torch.cuda.max_memory_allocated(i)/2**30 for i in range(c["gpus"])]
            line = json.dumps(dict(step=step, position=position, epoch_size=run.epoch_size, batch=n, lr=lr, shift=shift,
                                   loss=total_loss, grad_norm=norm.item(), seconds=time.monotonic()-started,
                                   vram=max(vram), **{f"gpu_{i}_gib": v for i, v in enumerate(vram)}), allow_nan=False)
            metrics.write(line + "\n")
            print(line, flush=True)
            cmd = command(control)
            if run.due(step, position, cmd):
                save(step, position)
            if run.lora_due(step, position):
                number = position // run.epoch_size if run.lora_by_epoch else step
                publish(out.file(number), params, c, step)
                if ema:
                    publish(out.averaged().file(number), ema.state_dict(), c, step, ema=True)
            if cmd == "pause":
                print("PAUSED" if run.save_checkpoints else "PAUSED_MEMORY", flush=True)
                while cmd not in ("continue", "stop"):
                    time.sleep(.3)
                    cmd = command(control)
            if cmd == "stop":
                print("STOPPED" if run.save_checkpoints else "STOPPED_WITHOUT_CHECKPOINT")
                return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("cache", "train", "full", "lora"))
    parser.add_argument("profile")
    parser.add_argument("--reviewed")
    parser.add_argument("--control")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    c = pr.read(pr.local(args.profile))
    if args.action in ("full", "lora") and c["full"] != (args.action == "full"):
        parser.error("Krea 2 · el modo debe coincidir con el perfil / mode must match the profile")
    report = pr.review(c)
    if report.issues:
        raise ValueError("\n".join(report.issues[:20]))
    if args.reviewed and report.key != args.reviewed:
        raise ValueError("Dataset o pesos modificados / Dataset or weights changed")
    import torch
    devices = 1 if args.action == "cache" else c["gpus"]
    if torch.cuda.device_count() < devices:
        raise ValueError(f"Krea 2 · {devices} GPU CUDA required")
    for gpu in range(devices):
        with torch.cuda.device(gpu):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError("Krea 2 · BF16")
    if args.action == "cache":
        cache.prepare(c, report)
    if not cache.ready(c, report):
        raise ValueError("Prepara la caché / Prepare cache")
    if args.action != "cache":
        if c["full"]:
            for i, minimum in enumerate(pr.full_memory(c)):
                free, _ = torch.cuda.mem_get_info(i)
                if free < minimum:
                    raise ValueError(f"Krea 2 · GPU {i} · VRAM libre / free {free/2**30:.1f} GiB · "
                                     f"mínimo sin activaciones / minimum before activations {minimum/2**30:.1f} GiB")
        control = pr.local(args.control) if args.control else None
        if control and (not control.is_relative_to(pr.local("configs/local/jobs")) or control.name != "control"):
            parser.error("control")
        train(c, report, control)


if __name__ == "__main__":
    main()
