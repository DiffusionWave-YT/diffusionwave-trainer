from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class Model:
    name: str
    module: str
    desktop: str
    server: str = ""

    def create_window(self, on_back):
        return import_module(self.module).Window(on_back=on_back)


MODELS = (
    Model("Ideogram 4.6", "ideogram46_trainer.gui.window", "LoRA", "Full Fine-Tuning"),
)
