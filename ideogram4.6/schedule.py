from dataclasses import dataclass


def ceil_div(n, d):
    return (n + d - 1) // d


def resume_position(folder, info):
    if "position" in info:
        return info["position"]
    import json
    prev = json.loads((folder.parent.parent / "config.json").read_text(encoding="utf-8"))
    batch = prev.get("microbatch", 1) * prev["accumulate"] * prev.get("world", 1)
    offset = prev.get("start_position", 0) + (info["step"] - prev.get("start", 0)) * batch
    return min(offset, prev.get("end_position") or offset)


@dataclass(frozen=True)
class Numbering:
    steps: int = 0
    epochs: int = 0

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.steps, self.epochs)):
            raise ValueError("Invalid stage counters")

    @classmethod
    def from_marker(cls, info):
        base = cls(info.get("step_base", 0), info.get("epoch_base", 0))
        if info["step"] < base.steps:
            raise ValueError("Invalid checkpoint step")
        return base

    def fields(self):
        return {"step_base": self.steps, "epoch_base": self.epochs}


@dataclass(frozen=True)
class Schedule:
    start: int
    offset: int
    steps: int
    total: int
    epoch_size: int
    batch: int
    split: bool
    interval: int
    save_epochs: bool
    lora_every: int = 0
    lora_by_epoch: bool = True
    save_checkpoints: bool = True
    base: Numbering = Numbering()

    @property
    def lora_saves(self):
        if not self.lora_every:
            return range(0)
        if self.lora_by_epoch:
            start, end = self.offset // self.epoch_size, self.total // self.epoch_size
        else:
            start, end = self.start, self.steps
        first = (start // self.lora_every + 1) * self.lora_every
        base = self.base.epochs if self.lora_by_epoch else self.base.steps
        return range(base + first, base + end + 1, self.lora_every)

    def lora_due(self, step, position):
        if not self.lora_by_epoch:
            return self.base.steps + step in self.lora_saves
        epoch, partial = divmod(position, self.epoch_size)
        return not partial and self.base.epochs + epoch in self.lora_saves

    def batch_size(self, position):
        if self.split:
            return min(self.batch, self.epoch_size - position % self.epoch_size)
        return self.batch

    def due(self, step, position, command=None):
        if not self.save_checkpoints:
            return False
        if command in ("save", "pause", "stop"):
            return True
        if step == self.steps:
            return True
        if self.save_epochs:
            return position % (self.epoch_size * self.interval) == 0
        return step % self.interval == 0

    @property
    def checkpoints(self):
        if not self.save_checkpoints or self.steps <= self.start:
            return 0
        if self.save_epochs:
            stride = self.epoch_size * self.interval
            return ceil_div(self.total, stride) - self.offset // stride
        return ceil_div(self.steps, self.interval) - self.start // self.interval


def schedule(epoch_size, batch, duration, epochs, interval, save_epochs, start=0, offset=0, *,
             lora_every=0, lora_by_epoch=True, save_checkpoints=True, base=Numbering()):
    if min(epoch_size, batch, duration, interval) < 1 or min(start, offset, lora_every) < 0:
        raise ValueError("Invalid schedule")
    save_epochs = save_epochs and save_checkpoints
    split = epochs or save_epochs or (bool(lora_every) and lora_by_epoch)
    remaining = epoch_size - offset % epoch_size
    first_steps = ceil_div(remaining, batch)
    per_epoch = ceil_div(epoch_size, batch)
    if epochs:
        total = duration * epoch_size
        steps = start
        if total > offset:
            steps += first_steps + (duration - offset // epoch_size - 1) * per_epoch
    else:
        steps = duration
        pending = max(0, steps - start)
        if not split or pending < first_steps:
            total = offset + pending * batch
        else:
            complete, tail = divmod(pending - first_steps, per_epoch)
            total = offset + remaining + complete * epoch_size + tail * batch
    return Schedule(start, offset, steps, total, epoch_size, batch, split, interval, save_epochs,
                    lora_every, lora_by_epoch, save_checkpoints, base)
