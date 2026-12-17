import json
from safetensors import safe_open, SafetensorError

PROJECTIONS = {"attn.qkv_proj": (21504, 5376), "attn.out_proj": (5376, 7168),
               "mlp.fc1": (28672, 5376), "mlp.fc2": (5376, 14336)}
QWEN = {"self_attn.q_proj": (8192, 5120), "self_attn.k_proj": (1024, 5120),
        "self_attn.v_proj": (1024, 5120), "self_attn.o_proj": (5120, 8192),
        "mlp.gate_proj": (25600, 5120), "mlp.up_proj": (25600, 5120), "mlp.down_proj": (5120, 25600)}


def projections():
    for prefix, count in (("blocks", 50), ("token_refiner.blocks", 2)):
        for i in range(count):
            for part, shape in PROJECTIONS.items():
                yield f"{prefix}.{i}.{part}", shape


def check_format(raw):
    meta = json.loads(raw)
    if (not isinstance(meta, dict) or meta.get("format") != "int8_tensorwise"
            or meta.get("convrot") is not True or meta.get("convrot_groupsize") != 256):
        raise ValueError("INT8 ConvRot · 256")


def validate(name, path):
    try:
        with safe_open(str(path), framework="numpy") as f:
            verify(name, f)
    except SafetensorError as exc:
        raise ValueError(str(exc)) from exc


def verify(name, f):
    keys = set(f.keys())

    def check(key, shape, dtype=None):
        if key not in keys:
            raise ValueError(key)
        t = f.get_slice(key)
        if tuple(t.get_shape()) != shape or (dtype and t.get_dtype() != dtype):
            raise ValueError(key)

    def quant(stem, shape):
        check(stem + ".weight", shape, "I8")
        check(stem + ".weight_scale", (shape[0], 1), "F32")
        key = stem + ".comfy_quant"
        if key not in keys or f.get_slice(key).get_dtype() != "U8":
            raise ValueError(key)
        dims = f.get_slice(key).get_shape()
        if len(dims) != 1 or not 0 < dims[0] <= 1024:
            raise ValueError(key)
        check_format(f.get_tensor(key).tobytes())

    if name == "adapter_v3":
        if (f.metadata() or {}).get("ss_base_model_version") != "minimax_h3_ref2va" or len(keys) != 416:
            raise ValueError("Ref2VA v3 · rank 32")
        for stem, (rows, cols) in projections():
            check(f"diffusion_model.{stem}.lora_A.weight", (32, cols), "BF16")
            check(f"diffusion_model.{stem}.lora_B.weight", (rows, 32), "BF16")
    elif name == "transformer_ref":
        check("adaln_t_table", (1025, 8), "F32")
        check("final_layer.adaln_proj.linear.weight", (10752, 8))
        for i in range(50):
            check(f"blocks.{i}.adaln_proj.linear.weight", (96768, 8))
        for stem, shape in projections():
            if stem.startswith("blocks."):
                quant(stem, shape)
            else:
                check(stem + ".weight", shape, "BF16")
    elif name == "text_encoder":
        check("model.embed_tokens.weight", (151936, 5120))
        check("visual.patch_embed.proj.weight", (1152, 3, 2, 16, 16))
        for i in range(50):
            for part, shape in QWEN.items():
                quant(f"model.layers.{i}.{part}", shape)
    elif name == "vae":
        check("encoder.conv_in.weight", (128, 3, 3, 3, 3))
        check("latents_mean", (24,))
        check("latents_std", (24,))
    elif name == "audio_vae":
        check("encoder.block.0.weight", (64, 1, 7))
        check("latents_mean", (32,))
        check("latents_std", (32,))
