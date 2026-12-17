from bisect import bisect_left
from collections import Counter

from trainer_app.language import language

FPS = 24
SIDE = 32
STRIDE = 17
OFFSET = 5
MAX_SECONDS = 15
TARGET_FRAMES = tuple(n for n in range(3 * FPS, MAX_SECONDS * FPS + 1) if n % STRIDE == OFFSET)
REFERENCE_FRAMES = tuple(n for n in range(2 * FPS, MAX_SECONDS * FPS + 1) if n % STRIDE == OFFSET)


def tr(es, en):
    return en if language() == "en" else es


def spatial_errors(width, height):
    errors = []
    if width <= 0 or height <= 0 or width % SIDE or height % SIDE:
        errors.append(f"{width}×{height} · " + tr("Ambos lados deben ser múltiplos de 32",
                                                 "Both dimensions must be multiples of 32"))
    if width > 4 * height or height > 4 * width:
        errors.append(f"{width}×{height} · " + tr("Proporción permitida", "Allowed aspect ratio") + " 1:4 – 4:1")
    return errors


def frame_error(count, target):
    allowed = TARGET_FRAMES if target else REFERENCE_FRAMES
    if count in allowed:
        return None
    i = bisect_left(allowed, count)
    adjacent = " / ".join(map(str, allowed[max(0, i - 1):i + 1]))
    return (f"{count} " + tr("fotogramas", "frames") + f" · 17 × n + 5 ({allowed[0]}–{allowed[-1]}) · "
            + tr("Opciones cercanas", "Nearest valid counts") + f" {adjacent}")


def frame_count(container, stream):
    declared = stream.frames
    tick = float(stream.time_base or 0)
    tolerance = min(tick, 0.25 / FPS) + 1e-8
    if declared and stream.duration and tick and stream.base_rate in (None, FPS):
        if abs(stream.duration * tick - declared / FPS) <= tolerance:
            return declared
    unknown = tr("No se puede verificar el número de fotogramas", "Cannot verify frame count")
    if not tick or tick > 1 / FPS:
        raise ValueError(unknown)
    times = []
    for packet in container.demux(stream):
        if not packet.size:
            continue
        if packet.pts is None or packet.is_corrupt:
            raise ValueError(unknown)
        times.append(packet.pts)
        if len(times) > MAX_SECONDS * FPS:
            raise ValueError(tr("Vídeo de más de 15 s", "Video longer than 15 s"))
    if not times or (declared and declared != len(times)):
        raise ValueError(unknown)
    times.sort()
    if len(set(times)) != len(times) or any(
        abs((pts - times[0]) * tick - i / FPS) > tolerance for i, pts in enumerate(times)
    ):
        raise ValueError(tr("Marcas de tiempo irregulares. Se requieren 24 FPS constantes",
                            "Irregular timestamps. Constant 24 FPS required"))
    return len(times)


def bucket_rows(items):
    counts = Counter(item.geometry for item in items)
    return [dict(width=w, height=h, frames=f, count=count,
                 tokens=(w // SIDE) * (h // SIDE) * (((f - OFFSET) // STRIDE) * 5 + 2))
            for (w, h, f), count in sorted(counts.items())]


def microbatches(items, limit):
    start = 0
    for index, item in enumerate(items):
        if index - start == limit or item.geometry != items[start].geometry:
            yield items[start:index]
            start = index
    if start < len(items):
        yield items[start:]
