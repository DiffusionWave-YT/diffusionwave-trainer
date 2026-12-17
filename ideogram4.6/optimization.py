import math
from dataclasses import dataclass

OPTIMIZERS = {"adamw": "AdamW", "adamw8bit": "AdamW 8-bit", "adam": "Adam", "radam": "RAdam",
              "adafactor": "Adafactor", "adamw_adv": "AdamW_adv · BF16"}
ADAM_FIELDS = ("beta1", "beta2", "eps")
CURVES = ("constant", "linear", "cosine", "quadratic", "exponential")
DEFAULT_LR_FINAL = 5e-6
BNB_MIN_SIZE = 4096
SHIFT_CURVES = ("constant", "linear", "cosine", "exponential", "staged")
SHIFT_DEFAULTS = dict(shift_curve="constant", shift_final=0.5, shift_start_percent=0,
                      shift_end_percent=100, shift_stages=[[25, 1.5], [50, 1.0], [75, 0.5]])
SAMPLERS = {"uniform": "Uniforme estratificado", "logit_normal": "Logit-Normal", "dw_exp": "DW-expotencial"}
DW_SHAPES = {"peak": "Pico ajustable", "rising": "Ascendente", "falling": "Descendente", "bell": "Campana exponencial"}
BELL_DEFAULTS = dict(dw_start=1., dw_height=10., dw_end=1., dw_center=.5)
DW_DEFAULTS = dict(dw_shape="peak", dw_peak=.5, dw_left=5., dw_right=5., dw_uniform=20., **BELL_DEFAULTS)
DW_LIMITS = dict(dw_peak=1., dw_left=40., dw_right=40., dw_uniform=100.,
                 dw_start=100., dw_height=100., dw_end=100., dw_center=1.)
LORA_DEFAULTS = dict(timestep_sampling="uniform", logit_mean=1., logit_std=1., **DW_DEFAULTS,
                     caption_dropout=0., ema=False, ema_decay=.999, ema_cpu=True)


def dw_settings(c):
    values = {k: c.get(k, v) for k, v in DW_DEFAULTS.items()}
    if (any(type(values[k]) not in (int, float) or not 0 <= values[k] <= DW_LIMITS[k] for k in BELL_DEFAULTS)
            or not 0 < values["dw_center"] < 1 or values["dw_height"] <= 0
            or max(values["dw_start"], values["dw_end"]) > values["dw_height"]):
        raise ValueError("Usa pesos de 0 a 100. El pico debe ser positivo, igual o superior a ambos extremos y estar entre 0 y 1.")
    if (values["dw_shape"] not in DW_SHAPES or any(
            type(values[k]) not in (int, float) or not 0 <= values[k] <= limit for k, limit in DW_LIMITS.items())):
        raise ValueError("DW-expotencial · Pico 0–1, pendientes 0–40 y mezcla uniforme 0–100 %.")
    if values["dw_shape"] == "bell":
        return {k: values[k] for k in ("dw_shape", "dw_left", "dw_right", *BELL_DEFAULTS)}
    for key in BELL_DEFAULTS:
        del values[key]
    if values["dw_shape"] != "peak":
        del values["dw_peak"]
        del values["dw_right" if values["dw_shape"] == "rising" else "dw_left"]
    return values


def _area(length, rate):
    return -math.expm1(-rate * length) / rate if rate else length


def _bell_area(t, rate, edge):
    if rate < 1e-5:
        area = t - t**3/3 + rate * (t**5/5 - t**3/3) / 2
    else:
        root = math.sqrt(rate)
        area = (math.sqrt(math.pi) * math.erf(root*t) / (2*root) - t*math.exp(-rate)) / -math.expm1(-rate)
    return edge*t + (1-edge)*area


@dataclass(frozen=True)
class DWBell:
    peak: float
    left: float
    right: float
    start: float
    end: float
    left_area: float
    total: float

    @classmethod
    def from_settings(cls, v):
        peak, left, right = v["dw_center"], v["dw_left"], v["dw_right"]
        start, end = v["dw_start"] / v["dw_height"], v["dw_end"] / v["dw_height"]
        area = peak * _bell_area(1., left, start)
        return cls(peak, left, right, start, end, area, area + (1-peak)*_bell_area(1., right, end))

    def cdf(self, x):
        if x <= 0 or x >= 1:
            return float(x >= 1)
        if x < self.peak:
            mass = self.left_area - self.peak * _bell_area((self.peak-x)/self.peak, self.left, self.start)
        else:
            width = 1-self.peak
            mass = self.left_area + width * _bell_area((x-self.peak)/width, self.right, self.end)
        return min(1., max(0., mass / self.total))

    def sample(self, u):
        if u <= 0 or u >= 1:
            return float(u >= 1)
        lo, hi = 0., 1.
        for _ in range(36):
            mid = (lo + hi)/2
            if self.cdf(mid) < u:
                lo = mid
            else:
                hi = mid
        return (lo + hi)/2


@dataclass(frozen=True)
class DWExponential:
    peak: float
    left: float
    right: float
    uniform: float
    left_area: float
    total: float

    @classmethod
    def from_config(cls, c):
        values = dw_settings(c)
        if values["dw_shape"] == "bell":
            return DWBell.from_settings(values)
        peak = values.get("dw_peak", 1. if values["dw_shape"] == "rising" else 0.)
        left, right = values.get("dw_left", 0.), values.get("dw_right", 0.)
        area = _area(peak, left)
        return cls(peak, left, right, values["dw_uniform"] / 100, area, area + _area(1 - peak, right))

    def cdf(self, x):
        if x <= 0 or x >= 1:
            return float(x >= 1)
        if x < self.peak:
            mass = math.exp(-self.left * (self.peak - x)) * _area(x, self.left)
        else:
            mass = self.left_area + _area(x - self.peak, self.right)
        return self.uniform * x + (1 - self.uniform) * mass / self.total

    def sample(self, u):
        if u < self.uniform or self.uniform == 1:
            return u / self.uniform
        area = (u - self.uniform) / (1 - self.uniform) * self.total
        delta = area - self.left_area
        rate = self.left if delta < 0 else self.right
        if rate == 0:
            return min(1., max(0., self.peak + delta))
        if rate * abs(delta) >= 1:
            return float(delta > 0)
        distance = -math.log1p(-rate * abs(delta)) / rate
        return min(1., max(0., self.peak + math.copysign(distance, delta)))


def recipe_signature(c):
    if (c["timestep_sampling"] not in SAMPLERS
            or not math.isfinite(c["logit_mean"]) or not math.isfinite(c["logit_std"])
            or c["logit_std"] <= 0):
        raise ValueError("Revisa el muestreo y usa una desviación positiva.")
    if not 0 <= c["caption_dropout"] <= 1 or not 0 < c["ema_decay"] < 1:
        raise ValueError("El descarte admite de 0 a 1. El decaimiento EMA debe ser mayor que 0 y menor que 1.")
    fields = {}
    dw = dw_settings(c)
    if c["timestep_sampling"] == "dw_exp":
        fields.update(timestep_sampling="dw_exp", **dw)
    if c["timestep_sampling"] == "logit_normal":
        fields.update(timestep_sampling="logit_normal", logit_mean=c["logit_mean"], logit_std=c["logit_std"])
    if c["caption_dropout"]:
        fields["caption_dropout"] = c["caption_dropout"]
    if c["ema"]:
        fields["ema_decay"] = c["ema_decay"]
    return fields


def noise_distribution(c, shifts, steps, bins=40):
    recipe_signature(c)
    if steps < 1:
        return []
    n = 1 if shifts.curve == "constant" else min(steps, 201)
    totals = [0.] * bins
    logit = c["timestep_sampling"] == "logit_normal"
    dw = DWExponential.from_config(c) if c["timestep_sampling"] == "dw_exp" else None
    for i in range(n):
        shift = shifts.value(round(i * (steps - 1) / max(n - 1, 1)), steps)
        previous = 0.
        for k in range(1, bins + 1):
            if k == bins:
                cdf = 1.
            elif logit:
                z = (math.log(k / (bins - k)) - math.log(shift) - c["logit_mean"]) / c["logit_std"]
                cdf = .5 * math.erfc(-z / math.sqrt(2))
            else:
                cdf = k / (k + shift * (bins - k))
                if dw:
                    cdf = dw.cdf(cdf)
            totals[k - 1] += (cdf - previous) * 100 / n
            previous = cdf
    return [round(x, 10) for x in totals]


@dataclass(frozen=True)
class ShiftSchedule:
    initial: float
    curve: str
    final: float
    start: int
    end: int
    stages: tuple

    @classmethod
    def from_config(cls, c):
        def positive(value):
            return type(value) in (int, float) and math.isfinite(value) and value > 0

        if c["shift_curve"] not in SHIFT_CURVES or not all(positive(c[k]) for k in ("shift", "shift_final")):
            raise ValueError("Elige una curva de Shift y valores positivos.")
        start, end = c["shift_start_percent"], c["shift_end_percent"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= 100:
            raise ValueError("El inicio debe ser menor que el fin, entre 0 y 100 %.")
        rows = c["shift_stages"]
        stages = []
        if not isinstance(rows, list) or len(rows) > 100 or (not rows and c["shift_curve"] == "staged"):
            raise ValueError("Define entre 1 y 100 cambios de Shift.")
        for row in rows:
            if (not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int
                    or not (stages[-1][0] if stages else 0) < row[0] <= 100 or not positive(row[1])):
                raise ValueError("Usa porcentajes crecientes del 1 al 100 y valores de Shift positivos.")
            stages.append((row[0], float(row[1])))
        return cls(c["shift"], c["shift_curve"], c["shift_final"], start, end, tuple(stages))

    def value(self, step, steps):
        if not 0 <= step < steps:
            raise ValueError("Invalid Shift step")
        if self.curve == "constant" or steps == 1:
            return self.initial
        scaled, span = step * 100, steps - 1
        if self.curve == "staged":
            for percent, value in reversed(self.stages):
                if scaled >= percent * span:
                    return value
            return self.initial
        if scaled <= self.start * span:
            return self.initial
        if scaled >= self.end * span:
            return self.final
        progress = (scaled - self.start * span) / ((self.end - self.start) * span)
        if self.curve == "exponential":
            return math.exp((1 - progress) * math.log(self.initial) + progress * math.log(self.final))
        if self.curve == "cosine":
            progress = (1 - math.cos(math.pi * progress)) / 2
        return (1 - progress) * self.initial + progress * self.final

    def signature(self, steps):
        if self.curve == "constant":
            return {}
        options = dict(curve=self.curve, steps=steps)
        if self.curve == "staged":
            options["stages"] = [list(row) for row in self.stages]
        else:
            options.update(final=self.final, start=self.start, end=self.end)
        return {"shift_schedule": options}

    def preview(self, steps):
        if steps <= 0:
            return []
        span = steps - 1
        if self.curve == "staged":
            indices = {0, span, *((pct * span + 99) // 100 for pct, _ in self.stages)}
        elif self.curve == "constant":
            indices = {0, span}
        else:
            lo, hi = self.start * span // 100, (self.end * span + 99) // 100
            indices = {0, span, *(lo + i * (hi - lo) // 160 for i in range(161))}
        points = []
        for i in sorted(indices):
            x, y = i / max(1, span), self.value(i, steps)
            if self.curve == "staged" and points and points[-1][1] != y:
                points.append([x, points[-1][1]])
            points.append([x, y])
        return points


def optimizer_class(name):
    import torch
    if name == "adafactor":
        return torch.optim.Adafactor
    if name == "adamw_adv":
        from adv_optm import AdamW_adv
        return AdamW_adv
    if name != "adamw8bit":
        return {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam, "radam": torch.optim.RAdam}[name]
    try:
        import bitsandbytes as bnb
        if not getattr(bnb.cextension.lib, "compiled_with_cuda", False):
            raise RuntimeError("bitsandbytes CUDA backend unavailable")
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        raise RuntimeError("AdamW 8-bit requires bitsandbytes with CUDA in the trainer environment. "
                           "Install the bnb extra or select AdamW.") from exc
    return bnb.optim.AdamW8bit


def build_optimizer(params, c, *, backend):
    name = c["optimizer"]
    cls = optimizer_class(name)
    params = list(params)
    options = dict(lr=c["lr"], weight_decay=c.get("decay", 0.))
    if name == "adafactor":
        return cls(params, **options, foreach=False)
    options.update(betas=(c.get("beta1", .9), c.get("beta2", .999)), eps=c.get("eps", 1e-8))
    if name == "adamw_adv":
        from adv_optm.util.param_update import get_generator
        optim = cls(params, **options, state_precision="bf16_sr", stochastic_rounding=True)
        devices = sorted({p.device for p in params}, key=str)
        generators = [get_generator(device) for device in devices]
        for i, generator in enumerate(generators):
            generator.manual_seed(c["seed"] + i)

        def save_rounding(opt, state):
            state["rounding_rng"] = [g.get_state() for g in generators]

        def load_rounding(opt, state):
            saved = state.get("rounding_rng", ())
            if len(saved) != len(generators) or any(g.get("state_precision") != "bf16_sr" for g in state["param_groups"]):
                raise ValueError("AdamW_adv · checkpoint incompatible / incompatible checkpoint")
            for generator, value in zip(generators, saved, strict=True):
                generator.set_state(value.cpu())

        optim.register_state_dict_post_hook(save_rounding)
        optim.register_load_state_dict_pre_hook(load_rounding)
        return optim
    if name == "adamw8bit":
        if backend == "ideogram":
            options["min_8bit_size"] = BNB_MIN_SIZE
    elif backend != "h3":
        options["foreach"] = False
        if backend == "ideogram" and name in ("adamw", "adam"):
            options["fused"] = False
    return cls(params, **options)


def optimizer_storage(c, parameters, factors):
    if c["optimizer"] == "adafactor":
        return 4 * factors
    if c["optimizer"] == "adamw_adv":
        return (4 if c["beta1"] else 2) * parameters
    return (2 if c["optimizer"] == "adamw8bit" else 8) * parameters


def lora_state_bytes(c, projections):
    dims = sum(projections[p] for p in c["projections"])
    return optimizer_storage(c, c["rank"] * dims, dims + 2 * len(c["projections"]) * c["rank"])


def optimization_signature(name, curve, warmup, end_percent, shift, steps, lr_final=DEFAULT_LR_FINAL):
    fields = {"optimizer": "AdamW-fp32" if name == "adamw" else name}
    if curve == "exponential":
        fields.update(lr_curve=curve, lr_final=lr_final, lr_steps=steps)
    elif curve != "constant":
        fields.update(lr_curve=curve, lr_end_percent=end_percent, lr_steps=steps)
    if warmup:
        fields["warmup"] = warmup
    if shift != 1:
        fields["shift"] = shift
    return fields


def learning_rate(step, steps, peak, curve, warmup, end_percent, lr_final=DEFAULT_LR_FINAL):
    if not 0 <= step < steps or not 0 <= warmup < steps or not 0 <= end_percent <= 100:
        raise ValueError("Invalid LR schedule")
    if curve == "exponential" and not (0 < peak < math.inf and 0 < lr_final < math.inf):
        raise ValueError("Exponential LR requires positive finite rates")
    if step < warmup:
        return peak * ((step + 1) / warmup)
    if curve == "constant" or steps == 1:
        return peak
    top = max(0, warmup - 1)
    progress = (step - top) / (steps - 1 - top)
    if curve == "exponential":
        if progress == 0 or peak == lr_final:
            return peak
        if progress == 1:
            return lr_final
        return math.exp((1 - progress) * math.log(peak) + progress * math.log(lr_final))
    if curve == "linear":
        factor = 1 - progress
    elif curve == "cosine":
        factor = (1 + math.cos(math.pi * progress)) / 2
    elif curve == "quadratic":
        factor = (1 - progress) ** 2
    else:
        raise ValueError("Unknown LR schedule")
    floor = end_percent / 100
    return peak * (floor + (1 - floor) * factor)


def lr_preview(c, steps, limit=160):
    n = min(steps, limit)
    return [learning_rate(i * (steps - 1) // max(1, n - 1), steps, c["lr"], c["lr_curve"],
                          c["warmup"], c["lr_end_percent"], c["lr_final"]) for i in range(n)]


def shifted_sigma(sigma, shift):
    if shift == 1.0:
        return sigma
    scaled = sigma * shift
    return scaled / ((1 - sigma) + scaled)
