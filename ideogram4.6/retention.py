from collections import deque
import json


class CheckpointRetention:
    def __init__(self, run, keep, world):
        if keep < 0 or world < 1:
            raise ValueError("Invalid checkpoint retention")
        self.root = run.resolve() / "checkpoints"
        self.keep = keep
        self.files = ("complete.json", *(f"rank-{i:02d}.pt" for i in range(world)))
        self.saved = deque()

    def snapshot(self, step):
        folder = self.root / f"step-{step:08d}"
        if folder.resolve(strict=True) != folder or {p.name for p in folder.iterdir()} != set(self.files):
            raise ValueError("Unexpected checkpoint directory")
        stamps = []
        for name in self.files:
            path = folder / name
            if not path.is_file() or path.is_symlink():
                raise ValueError("Unexpected checkpoint file")
            stat = path.stat()
            if not stat.st_size:
                raise ValueError("Empty checkpoint file")
            stamps.append((stat.st_ino, stat.st_size, stat.st_mtime_ns))
        info = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
        if not isinstance(info, dict) or info.get("step") != step:
            raise ValueError("Invalid checkpoint marker")
        return folder, stamps

    def after_save(self, step):
        if not self.keep:
            return
        try:
            if self.saved and step <= self.saved[-1][0]:
                raise ValueError("Non-increasing checkpoint step")
            self.saved.append((step, self.snapshot(step)))
            if len(self.saved) <= self.keep:
                return
            old, snapshot = self.saved.popleft()
            if self.snapshot(old) != snapshot:
                raise ValueError("Checkpoint changed since save")
            folder, _ = snapshot
            for name in self.files:
                (folder / name).unlink()
            folder.rmdir()
            print(f"Checkpoint eliminado · paso {old}", flush=True)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Advertencia de limpieza de checkpoints · {exc}", flush=True)
