import sys
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def add_stage(stage: str) -> None:
    """stages/<stage>/adapters を、<stage>_adapters の名前で import できるようにする"""
    pkg = module_from_spec(ModuleSpec(f"{stage}_adapters", None, is_package=True))
    pkg.__path__ = [str(ROOT / "stages" / stage / "adapters")]
    sys.modules[pkg.__name__] = pkg


for name in ("assemble", "refs", "translate", "tts"):
    add_stage(name)
