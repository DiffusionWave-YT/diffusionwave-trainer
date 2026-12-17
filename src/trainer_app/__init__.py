from pathlib import Path

_source = Path(__file__).resolve().parents[1]
ROOT = _source.parent if _source.name == "src" else Path.cwd()
LOCAL = ROOT / "configs" / "local"
