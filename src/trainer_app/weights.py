from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Component:
    key: str
    label: str
    default: str
    tensors: tuple = ()
    count: int = 0
    directory: bool = False
    optional: bool = False

    def matches(self, data):
        return (not self.count or len(data) == self.count) and all(
            key in data and tuple(data[key]["shape"]) == shape for key, shape in self.tensors)


def check_name(name, directory=False):
    if (not isinstance(name, str) or not name.strip() or name in (".", "..")
            or name != name.strip() or name.endswith(".") or any(ch in name for ch in "/\\:\0")
            or (not directory and not name.lower().endswith(".safetensors"))):
        raise ValueError("Nombre de componente no válido / Invalid component name")
    return name


def path_for(folder, name, directory=False):
    path = Path(folder) / check_name(name, directory)
    if path.is_symlink() or path.resolve().parent != Path(folder).resolve():
        raise ValueError("Ruta de componente no válida / Invalid component path")
    return path


def header(path):
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 32_000_000:
            raise ValueError(path.name)
        data = json.loads(stream.read(size))
    if not isinstance(data, dict):
        raise ValueError(path.name)
    data.pop("__metadata__", None)
    try:
        if not data or max(v["data_offsets"][1] for v in data.values()) + size + 8 != path.stat().st_size:
            raise ValueError(path.name)
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(path.name) from exc
    return data


def validate(folder, spec, name):
    path = path_for(folder, name)
    try:
        data = header(path)
        if not spec.matches(data):
            raise ValueError(name)
        return data
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{spec.label} · {name} · archivo ausente o incompatible / missing or incompatible file") from exc


def choices(folder, specs, selected, *, classify=None):
    rows = {s.key: dict(key=s.key, label=s.label, selected=selected[s.key], optional=s.optional,
                        directory=s.directory, options=[]) for s in specs}
    if not folder.is_dir():
        return list(rows.values())
    for path in sorted(folder.iterdir(), key=lambda p: p.name.casefold()):
        if path.name.startswith(".") or path.is_symlink():
            continue
        try:
            directory = path.is_dir()
            if not any(s.directory == directory for s in specs):
                continue
            path_for(folder, path.name, directory)
            if directory:
                if not (path / "config.json").is_file():
                    continue
                data = {}
            else:
                if not path.is_file():
                    continue
                data = header(path)
            for s in specs:
                if s.directory != directory or not s.matches(data):
                    continue
                extra = classify(s, data, path) if classify else {}
                if extra is not None:
                    rows[s.key]["options"].append(dict(name=path.name, size=None if directory else path.stat().st_size,
                                                       **extra))
        except (OSError, ValueError, KeyError, TypeError, IndexError, RecursionError):
            continue
    return list(rows.values())
