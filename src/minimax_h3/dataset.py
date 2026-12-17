from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from ideogram46_trainer.dataset import image_header
from trainer_app.language import language, set_language
from .geometry import FPS, frame_count, frame_error, spatial_errors, tr
from . import project as pr
from .audio import RATE, Scan

VIDEO = {".mp4", ".mov", ".mkv", ".webm"}
AUDIO = {".wav", ".flac", ".m4a", ".ogg"}
IMAGE = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class Item:
    video: str
    caption: str
    refs: tuple
    geometry: tuple
    key: str
    first_image: str = ""


@dataclass
class Report:
    items: list
    issues: list
    key: str
    weights: str
    repairs: tuple = ()
    corrected: int = 0


def image_size(path):
    (width, height), rgb, orientation, _ = image_header(path)
    errors = spatial_errors(width, height)
    if not rgb or orientation != 1:
        errors.append("RGB · EXIF 1")
    if errors:
        raise ValueError(" · ".join(errors))
    return width, height


def media(path, target=False, *, scan=None):
    ext = path.suffix.lower()
    if ext in IMAGE:
        image_size(path)
        return "image", 0, ()
    if ext not in AUDIO | VIDEO:
        raise ValueError("Formato / Format")
    import av
    with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        videos, audios = container.streams.video, container.streams.audio
        if len(videos) != int(ext in VIDEO) or len(audios) > 1:
            raise ValueError("Pistas de vídeo/audio / Video or audio streams")
        errors = []
        if (target or ext in AUDIO) and not audios:
            errors.append(tr("Falta audio estéreo a 32 kHz", "Missing 32 kHz stereo audio"))
        geom = ()
        duration = None
        if videos:
            v = videos[0]
            w, h = v.width or 0, v.height or 0
            errors.extend(spatial_errors(w, h))
            rate = v.average_rate or v.guessed_rate
            if rate != FPS:
                errors.append(f"{rate or '?'} FPS · " + tr("Se requieren 24 FPS constantes", "Constant 24 FPS required"))
            if v.metadata.get("rotate", "0") != "0":
                errors.append(tr("Rotación", "Rotation") + f" {v.metadata['rotate']}°")
            try:
                frames = v.frames if rate != FPS and v.frames else frame_count(container, v)
                if problem := frame_error(frames, target):
                    errors.append(problem)
                if rate == FPS:
                    duration = frames / FPS
                geom = w, h, frames
            except ValueError as exc:
                errors.append(str(exc))
        if audios:
            a = audios[0]
            seconds = float(a.duration * a.time_base) if a.duration else (container.duration or 0) / av.time_base
            hz, channels = a.codec_context.sample_rate, a.codec_context.channels
            if (hz != RATE or channels != 2) and not (scan and scan.check(path, hz, channels, seconds)):
                errors.append(f"{hz} Hz · {channels} ch → {RATE} Hz · 2 ch")
            if not videos:
                duration = seconds
                if not 2 <= seconds <= 15:
                    errors.append(f"Audio {seconds:.3f} s · 2–15 s")
            elif duration is not None and abs(seconds - duration) > 1 / FPS:
                errors.append(f"Audio {seconds:.3f} s · " + tr("vídeo", "video") + f" {duration:.3f} s")
            if videos and a.start_time is not None and v.start_time is not None and abs(
                    a.start_time * a.time_base - v.start_time * v.time_base) > 1 / FPS:
                errors.append(tr("Audio y vídeo desincronizados", "Audio and video are out of sync"))
        if errors:
            raise ValueError(" | ".join(errors))
        return ("video" if videos else "audio"), duration, geom


def reference_files(path, matches, split):
    if not matches:
        expected = f"refs/{path.stem}" if split else f"{path.stem}.jpg / {path.stem}.refs/"
        raise ValueError(expected + " · " + tr("Falta la referencia", "Missing reference"))
    if len(matches) > 1:
        raise ValueError(tr("Referencia duplicada", "Duplicate reference") + " · " +
                         ", ".join(sorted(p.name for p in matches)))
    ref = matches[0]
    if ref.suffix.lower() != ".refs":
        return ref.parent, matches
    directory = pr.local(ref.name, path.parent)
    names = sorted(directory.iterdir(), key=lambda p: (p.name.casefold(), p.name))
    if not 1 <= len(names) <= 12:
        raise ValueError(f"Ref2VA · {directory.name}/ · 1–12 referencias / references")
    return directory, names


def inspect_one(path, mode, images=(), *, captions=(), split=False, scan=None):
    issues = []
    label = f"video/{path.name}" if split else path.name
    try:
        base = path.parent
        video = pr.local(path.name, base)
        caption = None
        if mode != "ref2va":
            caption = pr.local(path.with_suffix(".txt").name, base)
        elif not captions:
            missing = ("txt/" if split else "") + path.stem + ".txt"
            issues.append(missing + " · " + tr("Falta la descripción", "Missing caption"))
        elif len(captions) > 1:
            issues.append(tr("Descripción duplicada", "Duplicate caption") + " · " +
                          ", ".join(sorted(p.name for p in captions)))
        else:
            caption = pr.local(captions[0].name, captions[0].parent)
        if caption:
            caption_label = f"txt/{caption.name}" if split else caption.name
            try:
                if not caption.is_file() or not caption.read_text(encoding="utf-8-sig").strip():
                    issues.append(f"{caption_label} · Falta el archivo o está vacío / Missing or empty caption (UTF-8)")
            except UnicodeDecodeError:
                issues.append(f"{caption_label} · Se requiere UTF-8 / UTF-8 required")
        try:
            _, _, geometry = media(video, True, scan=scan)
        except Exception as exc:
            issues.append(str(exc))
            geometry = ()
        first_image = None
        if mode == "i2va":
            if not images:
                raise ValueError(f"I2VA · Falta imagen inicial / Missing first image · {path.stem}.png (.jpg, .jpeg, .webp)")
            if len(images) != 1:
                raise ValueError("I2VA · Usa una sola imagen inicial / Use only one first image · " +
                                 ", ".join(sorted(p.name for p in images)))
            first_image = pr.local(images[0].name, base)
        if first_image:
            try:
                w, h = image_size(first_image)
            except Exception as exc:
                raise ValueError(f"I2VA · {first_image.name} · {exc}") from exc
            if geometry and (w, h) != geometry[:2]:
                raise ValueError(f"I2VA · {first_image.name} {w}×{h} · Se requiere / Required {geometry[0]}×{geometry[1]}")
        refs = []
        if mode == "ref2va":
            directory, names = reference_files(path, images, split)
            counts, seconds = Counter(), Counter()
            for p in names:
                ref = pr.local(p.name, directory)
                try:
                    kind, duration, _ = media(ref, scan=scan)
                except Exception as exc:
                    issues.extend(f"{directory.name}/{p.name} · {reason}" for reason in str(exc).split(" | "))
                    continue
                counts[kind] += 1
                seconds[kind] += duration
                if counts[kind] > (9 if kind == "image" else 3) or seconds[kind] > 15 + 1e-6:
                    raise ValueError(f"{kind} · límite de referencias / reference limit")
                refs.append(ref)
            if not counts["image"] and not counts["video"] and len(refs) == len(names):
                raise ValueError("Ref2VA · incluye una imagen o vídeo / include an image or video")
        if issues:
            return f"{label} · " + " | ".join(issues)
        sources = (video, caption, first_image) if first_image else (video, caption, *refs)
        stamps = [pr.stamp(p) for p in sources]
        if scan:
            stamps.extend(scan.applied)
        key = pr.digest([pr.VERSION, mode, geometry, stamps])
        return Item(pr.rel(video), pr.rel(caption), tuple(map(pr.rel, refs)), geometry, key,
                    pr.rel(first_image) if first_image else "")
    except Exception as exc:
        return f"{label} · " + " | ".join([*issues, str(exc) or type(exc).__name__])


def review(c, progress=lambda *_: None, cancelled=lambda: False, *, dataset_only=False):
    weights = ""
    if not dataset_only:
        pr.inventory(c, True)
        weights = pr.model_key(c)
    folder = pr.folder(c)
    targets, images, captions = [], defaultdict(list), defaultdict(list)
    items, issues = [], []
    ref2va = c["mode"] == "ref2va"
    split = ref2va and any((folder / k).is_dir() for k in ("video", "txt", "refs"))
    if split:
        dirs = {k: pr.local(k, folder) for k in ("video", "txt", "refs")}
        missing = [k + "/" for k, d in dirs.items() if not d.is_dir()]
        if missing:
            raise ValueError(tr("Faltan carpetas de Ref2VA", "Missing Ref2VA folders") + " · " + ", ".join(missing))
        if any(p.suffix.lower() in VIDEO and p.is_file() for p in folder.iterdir()):
            raise ValueError(tr("Usa un solo formato de Ref2VA. Hay vídeos en la raíz y una carpeta video/.",
                                "Use one Ref2VA layout. Found videos at the root and a video/ folder."))
        for k, extensions, index in (("txt", {".txt"}, captions), ("refs", IMAGE | VIDEO | AUDIO, images)):
            for path in dirs[k].iterdir():
                if cancelled():
                    return None
                if path.suffix.lower() in extensions and path.is_file():
                    index[path.stem.casefold()].append(path)
        folder = dirs["video"]
    for path in folder.iterdir():
        if cancelled():
            return None
        ext = path.suffix.lower()
        if ext in VIDEO and path.is_file():
            targets.append(path)
        elif not split and c["mode"] in ("i2va", "ref2va") and ext in IMAGE and path.is_file():
            images[path.stem.casefold()].append(path)
        elif ref2va and not split:
            if ext == ".txt" and path.is_file():
                captions[path.stem.casefold()].append(path)
            elif ext == ".refs" and path.is_dir():
                images[path.stem.casefold()].append(path)
    targets.sort()
    if not targets:
        raise ValueError("Selecciona una carpeta con vídeos / Choose a folder containing videos")
    stems = Counter(p.stem.casefold() for p in targets)
    if ref2va:
        for k, index in (("txt", captions), ("refs", images)):
            for stem in sorted(index.keys() - stems.keys()):
                for path in index[stem]:
                    label = f"{k}/{path.name}" if split else path.name
                    issues.append(label + " · " + tr("Sin vídeo correspondiente", "No matching video"))

    repairs = {}
    corrected = 0

    def inspect(path):
        scan = Scan()
        stem = path.stem.casefold()
        if stems[stem] > 1:
            return f"{path.name} · " + tr("Nombre base duplicado", "Duplicate clip name"), scan
        return inspect_one(path, c["mode"], images.get(stem, ()), captions=captions.get(stem, ()),
                           split=split, scan=scan), scan

    with ThreadPoolExecutor(max_workers=6, initializer=set_language, initargs=(language(),)) as pool:
        for start in range(0, len(targets), 48):
            for done, (result, scan) in enumerate(pool.map(inspect, targets[start:start+48]), start + 1):
                if cancelled():
                    return None
                (issues if isinstance(result, str) else items).append(result)
                repairs.update((track.key, track) for track in scan.pending)
                corrected += len(scan.applied)
                progress(done, len(targets))
    return Report(items, issues, pr.digest([weights, [i.key for i in items]]), weights,
                  tuple(repairs.values()), corrected)


def cache_file(c, report, item, text=False):
    key = pr.digest([report.weights, item.key])
    return pr.local(key + (".text.safetensors" if text else ".av.safetensors"), pr.local(c["cache"]))


def valid_entry(path, text):
    from safetensors import safe_open, SafetensorError
    if not path.is_file():
        return False
    try:
        with safe_open(str(path), framework="numpy") as f:
            if (f.metadata() or {}).get("id") != path.name:
                return False
            fields = {"text", "tags"} if text else {"video", "audio", "positions", "video_indices",
                                                    "text_indices", "audio_indices", "token_tags", "prefix"}
            return fields.issubset(f.keys())
    except (OSError, SafetensorError):
        return False


def ready(c, report):
    if not report.weights or report.issues or not report.items:
        return False
    for item in report.items:
        for text in (False, True):
            path = cache_file(c, report, item, text)
            if not valid_entry(path, text):
                return False
    return True
