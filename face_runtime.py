"""Load the current core version even when Streamlit retains imported modules."""
import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

_LOCK = threading.RLock()


def load_runtime():
    directory = Path(__file__).resolve().parent / "face_core"
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    name = "_face_blur_core_" + digest.hexdigest()[:20]
    with _LOCK:
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                name, directory / "__init__.py", submodule_search_locations=[str(directory)]
            )
            package = importlib.util.module_from_spec(spec)
            sys.modules[name] = package
            try:
                spec.loader.exec_module(package)
            except Exception:
                sys.modules.pop(name, None)
                raise
        return SimpleNamespace(**{
            part: importlib.import_module(f"{name}.{part}")
            for part in ("media", "pipeline", "search", "stream_writer")
        })
