from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import struct

from PIL import Image

from .geometry import NATIVE, bucket_size
from .formats import FORMAT, QWEN, VAE

FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}
UNSUPPORTED = {".gif", ".bmp", ".avif", ".heic", ".heif", ".tiff", ".tif", ".jxl", ".jfif", ".svg"}


def _webp(stream, length):
    riff, size, kind = struct.unpack("<4sI4s", stream.read(12))
    if riff != b"RIFF" or kind != b"WEBP" or size + 8 != length:
        raise ValueError
    dims, exif, rgb = None, None, True
    while stream.tell() < length:
        chunk, n = struct.unpack("<4sI", stream.read(8))
        end = stream.tell() + n + n % 2
        if end > length:
            raise ValueError
        if chunk == b"VP8X":
            if n != 10:
                raise ValueError
            rgb = not (stream.read(1)[0] & 0x12)
        elif chunk == b"VP8 ":
            head = stream.read(10)
            if n < 10 or head[3:6] != b"\x9d\x01\x2a":
                raise ValueError
            dims = tuple(d & 0x3fff for d in struct.unpack("<HH", head[6:]))
        elif chunk == b"VP8L":
            if n < 5 or stream.read(1) != b"\x2f":
                raise ValueError
            bits, = struct.unpack("<I", stream.read(4))
            dims = ((bits & 16383) + 1, ((bits >> 14) & 16383) + 1)
            rgb = rgb and not (bits & (1 << 28))
        elif chunk == b"EXIF":
            if n > 16 * 1024 * 1024:
                raise ValueError
            exif = stream.read(n)
        elif chunk in (b"ALPH", b"ANIM", b"ANMF"):
            rgb = False
        stream.seek(end)
    if not dims:
        raise ValueError
    return dims, rgb, exif


def image_header(path):
    with path.open("rb") as stream:
        stat = os.fstat(stream.fileno())
        kind = FORMATS[path.suffix.lower()]
        if kind == "WEBP":
            dims, rgb, exif = _webp(stream, stat.st_size)
        else:
            if kind == "PNG":
                head = stream.read(26)
                stream.seek(0)
            with Image.open(stream, formats=[kind]) as image:
                dims = image.size
                rgb = image.mode == "RGB" and "transparency" not in image.info
                if kind == "PNG":
                    rgb = rgb and head[24] == 8 and getattr(image, "n_frames", 1) == 1
                exif = image.info.get("exif")
        orientation = 1
        if exif:
            metadata = Image.Exif()
            metadata.load(exif)
            orientation = metadata.get(274, 1)
        return dims, rgb, orientation, (stat.st_size, stat.st_mtime_ns)


@dataclass
class Report:
    items: list = field(default_factory=list)
    issues: list = field(default_factory=list)
    groups: Counter = field(default_factory=Counter)
    checked: int = 0


def _identity(s, *args):
    return s.format(*args)


def cache_stamp(items, models, root, text_encoder=QWEN, vae=VAE):
    def relative(path):
        return Path(os.path.relpath(path, root)).as_posix()

    records = []
    for path in sorted((models / text_encoder, models / vae)):
        stat = path.stat()
        records.append((relative(path), stat.st_size, stat.st_mtime_ns))
    rows = [dict(item, target=relative(item["target"]), refs=[relative(p) for p in item["refs"]])
            if "target" in item else item for item in items]
    content = json.dumps([FORMAT, NATIVE, rows, records], sort_keys=True).encode()
    return hashlib.sha256(content).hexdigest()[:24]


def inspect_dataset(source, include=(), *, t=_identity, progress=None, cancelled=None):
    report = Report()
    root = Path(os.path.abspath(source))
    if not source or not root.is_dir():
        raise ValueError(t("Selecciona una carpeta de imágenes."))
    errors = report.issues
    rows = []
    folders, loose = [], []
    with os.scandir(root) as listing:
        for entry in listing:
            if entry.is_dir():
                folders.append(Path(entry.path))
            elif (not include or root.name in include) and os.path.splitext(entry.name)[1].lower() in (*FORMATS, *UNSUPPORTED, ".txt"):
                loose.append(entry.name)
    if not folders:
        folders = [root]
    elif not include:
        errors.extend(f"{name} · " + t("Se requiere una subcarpeta de personaje") for name in loose)
    folders.sort()
    for folder in folders:
        if include and folder.name not in include:
            continue
        names = loose if folder == root else []
        if folder != root:
            with os.scandir(folder) as listing:
                for entry in listing:
                    if entry.is_file():
                        names.append(entry.name)
                    elif entry.is_dir():
                        errors.append(f"{folder.name}/{entry.name} · " + t("Subcarpeta anidada no admitida"))
        names.sort()
        captions, images = {}, {}
        for name in names:
            stem, ext = os.path.splitext(name)
            ext = ext.lower()
            if ext == ".txt":
                captions.setdefault(stem.casefold(), []).append(name)
            elif ext in FORMATS:
                images.setdefault(stem.casefold(), []).append(name)
            elif ext in UNSUPPORTED:
                errors.append(f"{folder.name}/{name} · " + t("Formato no admitido"))
        for stem, names in images.items():
            if cancelled and cancelled():
                return None
            matches = captions.pop(stem, [])
            if len(names) != 1 or len(matches) > 1:
                errors.append(f"{folder.name}/" + ", ".join(names + matches) + " · " +
                              t("Nombre de imagen ambiguo"))
            for name in names:
                rows.append((folder / name, folder / matches[0] if matches else None))
        for group in captions.values():
            errors.extend(t("{} · Texto sin imagen", f"{folder.name}/{name}") for name in group)
    if include:
        errors.extend(t("No existe {}", name) for name in sorted(set(include) - {p.name for p in folders}))

    def check(pair):
        path, caption = pair
        problems = []
        try:
            dims, rgb, orientation, stamp = image_header(path)
        except (OSError, ValueError, SyntaxError, struct.error, IndexError, TypeError,
                Image.DecompressionBombError, OverflowError) as exc:
            problems.append(t("Cabecera ilegible o archivo ausente") + f" ({type(exc).__name__})")
        else:
            if not rgb:
                problems.append(t("Se requiere una imagen RGB de 8 bits sin transparencia ni animación"))
            if orientation != 1:
                problems.append(t("Orientación EXIF {} · guardar con orientación normal", orientation))
            try:
                bucket_size(dims)
            except ValueError:
                problems.append(t("{} × {} · ambos lados deben ser múltiplos de 16", *dims))
        if caption is None:
            problems.append(t("Falta el archivo .txt"))
        else:
            try:
                text = caption.read_text(encoding="utf-8-sig").strip()
            except (OSError, UnicodeError):
                problems.append(t("No se puede leer el .txt en UTF-8"))
            else:
                if not text or "<|im_" in text:
                    problems.append(t("Caption vacío o con plantilla manual"))
        if problems:
            return None, f"{path.relative_to(root)} · " + " · ".join(problems)
        return dict(target=str(path), refs=[], text=text, person=path.parent.name,
                    files=[list(stamp)], source_size=list(dims), ref_sizes=[]), None

    total = len(rows)
    if progress:
        progress(0, total)
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 2)) as pool:
        for start in range(0, total, 256):
            if cancelled and cancelled():
                return None
            for item, issue in pool.map(check, rows[start:start+256]):
                report.checked += 1
                if issue:
                    errors.append(issue)
                else:
                    report.groups[(tuple(item["source_size"]),)] += 1
                    report.items.append(item)
            if progress:
                progress(report.checked, total)
    if not rows and not errors:
        errors.append(t("No hay ejemplos válidos en la selección."))
    if errors:
        report.items.clear()
        report.groups.clear()
    return report
