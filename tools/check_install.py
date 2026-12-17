from importlib.util import find_spec
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def check_desktop():
    from trainer_app import ROOT as app_root
    from trainer_app.launcher import Launcher, STYLE, configure_app
    from ideogram46_trainer.gui.window import Window

    if app_root != ROOT or not (ROOT / "trainer.pyw").is_file() or not callable(Window):
        raise RuntimeError("Trainer directory not found.")
    if "--desktop" in sys.argv:
        from PySide6.QtWidgets import QApplication
        app = QApplication(["DiffusionWave", "-platform", "offscreen"])
        configure_app(app)
        app.setStyleSheet(STYLE)
        window = Launcher()
        app.processEvents()
        window.close()
        print("Model catalog started successfully.")


def main():
    linux = "--linux" in sys.argv
    modules = ("trainer_app", "ideogram46_trainer", "krea2", "torch", "safetensors", "tokenizers", "adv_optm",
               "numpy", "PIL", "tomli_w", "bitsandbytes", "tornado", "minimax_h3", "diffusers", "transformers", "av", "accelerate", "torchvision")
    if not linux:
        modules += ("PySide6",)
    if sys.version_info[:2] != (3, 13) or any(find_spec(name) is None for name in modules):
        return 1
    if "--quick" in sys.argv:
        return 0
    if "--desktop" in sys.argv:
        check_desktop()
        return 0

    import os
    import sysconfig
    site = Path(sysconfig.get_path("purelib"))
    env = ROOT / (".venv-linux" if linux else ".venv")
    if Path(sys.prefix).resolve() != env or not site.resolve().is_relative_to(env):
        raise RuntimeError("Run the installer from the trainer folder.")
    (site / "diffusionwave_src.pth").write_text(os.path.relpath(ROOT / "src", site) + "\n", encoding="ascii")

    import torch
    import bitsandbytes
    from ideogram46_trainer import cli, prepare, verify
    from trainer_app.presets import install_profiles

    if torch.version.cuda not in (("12.8", "13.0") if linux else ("13.0",)) or not all(callable(m.main) for m in (cli, prepare, verify)):
        raise RuntimeError("Check the PyTorch CUDA installation and training engine.")
    if not linux:
        check_desktop()
    print(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | bitsandbytes {bitsandbytes.__version__}")
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("CUDA is unavailable. Check your GPU and NVIDIA driver before training.")
    for folder in ("models/ideogram4.6", "profiles/ideogram4.6", "models/minimax_h3", "profiles/minimax_h3",
                   "models/models_krea2", "profiles/krea2", "cache", "output", "runs"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    if not (ROOT / "datasets").is_dir():
        (ROOT / "dataset").mkdir(exist_ok=True)
    install_profiles(ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
