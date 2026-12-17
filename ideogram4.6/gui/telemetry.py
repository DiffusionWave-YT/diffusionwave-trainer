import csv
import ctypes
from dataclasses import dataclass
import math
import sys
from pathlib import Path


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                ("other", ctypes.c_uint64 * 5)]


def memory_status():
    if sys.platform == "linux":
        try:
            data = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
            return MemoryStatus(total=int(data["MemTotal"].split()[0]) * 1024,
                                available=int(data["MemAvailable"].split()[0]) * 1024)
        except (OSError, KeyError, ValueError, IndexError):
            return None
    if sys.platform != "win32":
        return None
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) and status.total:
        return status
    return None


def system_times():
    if sys.platform == "linux":
        try:
            with Path("/proc/stat").open() as stream:
                cpu = list(map(int, stream.readline().split()[1:9]))
            return cpu[3] + cpu[4], sum(cpu)
        except (OSError, ValueError, IndexError):
            return None
    if sys.platform != "win32":
        return None
    idle, kernel, user = (ctypes.c_uint64() for _ in range(3))
    if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return idle.value, kernel.value + user.value
    return None


def cpu_percent(previous, current):
    if previous is None or current is None:
        return None
    elapsed = current[1] - previous[1]
    idle = current[0] - previous[0]
    if elapsed > 0 and 0 <= idle <= elapsed:
        return 100 * (elapsed - idle) / elapsed
    return None


@dataclass(frozen=True)
class GPU:
    name: str = ""
    total: float | None = None
    free: float | None = None
    used: float | None = None
    utilization: float | None = None
    temperature: float | None = None

    @property
    def vram_percent(self):
        if self.total and self.used is not None and self.used <= self.total:
            return 100 * self.used / self.total
        return None


def parse_gpu(output):
    row = next(csv.reader(output.splitlines(), skipinitialspace=True), [])
    if len(row) != 6:
        return GPU()

    def number(field, divisor=1):
        try:
            value = float(field) / divisor
        except ValueError:
            return None
        return value if math.isfinite(value) and value >= 0 else None

    name, total, free, used, load, temp = row
    total = number(total, 1024)
    free = number(free, 1024)
    if not total or free is None or free > total:
        free = None
    load = number(load)
    return GPU(name.strip().removeprefix("NVIDIA GeForce "), total, free, number(used, 1024),
               load if load is not None and load <= 100 else None, number(temp))
