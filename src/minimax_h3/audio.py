from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import os
from uuid import uuid4

from safetensors import safe_open, SafetensorError
from trainer_app.language import language, set_language
from . import project as pr
from .geometry import FPS, MAX_SECONDS, tr

RATE = 32000
VERSION = "h3-stereo-f32-v1"


@dataclass(frozen=True)
class Track:
    source: str
    key: str
    seconds: float

    @classmethod
    def identify(cls, path, seconds):
        stamp = pr.stamp(path)
        return cls(stamp[0], pr.digest([VERSION, stamp]), seconds)

    def destination(self):
        return pr.local(f"cache/minimax_h3/audio/{self.key[:2]}/{self.key}.safetensors")

    def valid(self, path):
        if not path.is_file():
            return False
        try:
            with safe_open(str(path), framework="numpy") as f:
                if f.metadata() != {"source": self.key, "rate": str(RATE)} or f.keys() != ["audio"]:
                    return False
                audio = f.get_slice("audio")
                dims = audio.get_shape()
                return (audio.get_dtype() == "F32" and len(dims) == 2 and dims[0] == 2
                        and abs(dims[1] / RATE - self.seconds) <= 1 / FPS)
        except (OSError, SafetensorError):
            return False


@dataclass
class Scan:
    pending: list = field(default_factory=list)
    applied: list = field(default_factory=list)

    def check(self, path, rate, channels, seconds):
        if rate == RATE and channels == 2:
            return True
        if not rate or rate <= 0 or channels not in (1, 2) or not 0 < seconds <= MAX_SECONDS + 1 / FPS:
            return False
        track = Track.identify(path, seconds)
        dest = track.destination()
        if track.valid(dest):
            self.applied.append(pr.stamp(dest))
            return True
        self.pending.append(track)
        return False


def corrected(path):
    import torch
    track = Track.identify(path, 0)
    with safe_open(str(track.destination()), framework="pt", device="cpu") as f:
        if f.metadata() != {"source": track.key, "rate": str(RATE)}:
            raise ValueError(path.name)
        audio = f.get_tensor("audio")
        if audio.ndim != 2 or audio.shape[0] != 2 or audio.dtype != torch.float32:
            raise ValueError(path.name)
        return audio


def convert(track, cancelled):
    import av
    import numpy as np
    from safetensors.numpy import save_file

    path = pr.local(track.source)
    if Track.identify(path, track.seconds) != track:
        raise ValueError(tr("El archivo cambió. Vuelve a verificar.", "File changed. Verify again."))
    dest = track.destination()
    if track.valid(dest):
        return
    with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        stream, = container.streams.audio
        channels = stream.codec_context.channels
        if channels not in (1, 2):
            raise ValueError("Mono / stereo")
        resampler = av.AudioResampler(format="fltp", layout="mono" if channels == 1 else "stereo", rate=RATE)
        limit = round((track.seconds + 1 / FPS) * RATE)
        samples = np.empty((2, limit), dtype=np.float32)
        used = 0

        def append(frame):
            nonlocal used
            for block in resampler.resample(frame):
                end = used + block.samples
                if end > limit:
                    raise ValueError(tr("Audio más largo de lo previsto", "Audio longer than expected"))
                samples[:, used:end] = block.to_ndarray()
                used = end

        for frame in container.decode(stream):
            if cancelled():
                return
            if frame.is_corrupt:
                raise ValueError(tr("Audio dañado", "Corrupt audio"))
            append(frame)
        append(None)
    data = np.ascontiguousarray(samples[:, :used])
    if not used or abs(used / RATE - track.seconds) > 1 / FPS or not np.isfinite(data).all():
        raise ValueError(tr("Revisa la duración y el audio", "Check duration and audio"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(f".{uuid4().hex}.part")
    try:
        save_file({"audio": data}, str(temp), metadata={"source": track.key, "rate": str(RATE)})
        if not track.valid(temp) or Track.identify(path, track.seconds) != track:
            raise ValueError(tr("Vuelve a verificar el archivo", "Verify the file again"))
        if not cancelled():
            os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)


def repair(tracks, progress, cancelled):
    failures = []
    workers = min(len(tracks), 6, max(1, (os.cpu_count() or 2) // 2))
    total = len(tracks)
    done = 0
    progress(0, total, 0)
    if not total:
        return failures
    with ThreadPoolExecutor(max_workers=workers, initializer=set_language, initargs=(language(),)) as pool:
        for start in range(0, total, workers * 3):
            if cancelled():
                break
            jobs = {pool.submit(convert, track, cancelled): track for track in tracks[start:start+workers * 3]}
            for job in as_completed(jobs):
                if cancelled():
                    for pending in jobs:
                        pending.cancel()
                    return failures
                try:
                    job.result()
                except Exception as exc:
                    failures.append(f"{jobs[job].source} · {exc}")
                done += 1
                progress(done, total, len(failures))
    return failures
