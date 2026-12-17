from dataclasses import dataclass, replace
from pathlib import Path
import re


@dataclass(frozen=True)
class LoraOutput:
    root: Path
    name: str
    by_epoch: bool = True
    ema: bool = False
    full: bool = False

    @classmethod
    def for_model(cls, root, model_id, name, by_epoch, *, full=False):
        if not re.fullmatch(r"[\w-][\w.-]*", model_id):
            raise ValueError(model_id)
        folder = root / model_id
        if root.is_symlink() or folder.is_symlink() or folder.resolve() != root.resolve() / model_id:
            raise ValueError(f"Ruta de salida no válida: {folder}")
        return cls(folder, name, by_epoch, full=full)

    def __post_init__(self):
        if (not self.name or self.name.endswith((".", " ")) or
                re.search(r'[<>:"/\\|?*\x00-\x1f]', self.name) or
                self.name.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL",
                    *(f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10))}):
            raise ValueError(f"Nombre de dataset no válido para la salida: {self.name!r}")

    @property
    def folder(self):
        parts = [self.name, "finetuning" if self.full else "lora"]
        if self.ema:
            parts.append("ema")
        folder = self.root
        for name in parts:
            sub = folder / name
            if sub.is_symlink() or sub.resolve() != folder.resolve() / name:
                raise ValueError(f"Ruta de salida no válida: {sub}")
            folder = sub
        return folder

    def averaged(self):
        return replace(self, ema=True)

    @property
    def unit(self):
        return "epoch" if self.by_epoch else "steps"

    @property
    def prefix(self):
        marker = "_ema" if self.ema else ""
        return f"{self.name}{marker}_{self.unit}_"

    def file(self, number):
        return self.folder / f"{self.prefix}{number:010d}.safetensors"

    def files(self, *, include_ema=True):
        folder = self.folder
        names = [p.name for p in sorted(folder.glob("*.safetensors"))
                 if p.is_file() and not p.is_symlink()]
        if include_ema and not self.full:
            names.extend("ema/" + p.name for p in sorted(self.averaged().folder.glob("*.safetensors"))
                         if p.is_file() and not p.is_symlink())
        return names

    def conflict(self, numbers, *, include_ema=False):
        if include_ema:
            return self.conflict(numbers) or self.averaged().conflict(numbers)
        folder = self.folder
        if not numbers or not folder.exists():
            return None
        prefix = re.escape(self.prefix)
        pattern = re.compile(prefix + r"([0-9]{10}|[1-9][0-9]{10,})\.safetensors", re.IGNORECASE)
        for path in folder.iterdir():
            match = pattern.fullmatch(path.name)
            if match and int(match[1]) in numbers:
                return path
        return None
