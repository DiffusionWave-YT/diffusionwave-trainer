from pathlib import Path

FORMAT = "ideogram46-local-v2"
MODEL_ID = "ideogram4.6"
MODELS = Path("models") / MODEL_ID
DIT = "ideogram_4.6_bf16.safetensors"
QWEN = "qwen3vl_8b_bf16.safetensors"
VAE = "flux2-vae.safetensors"
AUX = ("", "fizgig_ideogram_4.6_training_adapter.safetensors",
       "fizgig_ideogram_4.6_training_adapter_v2.safetensors",
       "ostris_ideogram46_training_adapter_v1.safetensors")


def model_directory(value):
    folder = Path(value)
    nested = folder / MODELS.name
    if folder.name.lower() == "models" and nested.is_dir():
        return nested
    return folder


def weight_path(value):
    path = Path(value)
    if path.name in (DIT, QWEN, VAE, *AUX[1:]) and not path.is_file():
        return model_directory(path.parent) / path.name
    return path
