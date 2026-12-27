# stages/ と configs/default.yaml を dub_core/_bundle/ として同梱する

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

KEEP_SUFFIX = {".py", ".toml", ".lock", ".yaml", ".yml", ".json", ".txt", ".md", ".patch", ".flac"}
SKIP_DIRS = {".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}


class BundleHook(BuildHookInterface):
    """stages/ と configs/ をパッケージに入れる"""

    def initialize(self, version, build_data):
        if version == "editable":  # リポジトリを直接参照する
            return
        root = Path(self.root)
        in_sdist = root / "_bundle"
        src = in_sdist if in_sdist.is_dir() else root.parent.parent
        if not (src / "stages").is_dir():
            raise RuntimeError(f"stages/ が見つかりません: {src}")
        prefix = "dub_core/_bundle" if self.target_name == "wheel" else "_bundle"
        files = [src / "configs" / "default.yaml", *sorted((src / "stages").rglob("*"))]
        for f in files:
            rel = f.relative_to(src)
            if not f.is_file() or SKIP_DIRS & set(rel.parts):
                continue
            if f.suffix in KEEP_SUFFIX or f.name == ".python-version":
                build_data["force_include"][str(f)] = f"{prefix}/{rel.as_posix()}"
