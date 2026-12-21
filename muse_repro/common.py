import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "85eea1587164cd24eb6223d3d0243aca955af980"
DATASET_REPO = "TaoBao-MM/Taobao-MM"


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    durable = path.name != "progress.json"
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            if durable:
                os.fsync(handle.fileno())
        os.replace(temporary, path)
        if durable:
            parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
    finally:
        temporary.unlink(missing_ok=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def identity(config, revision):
    # Bind resume to the actual sources in this checkout, independent of its path.
    files = [p for folder in ("muse_repro", "vendor/MUSE")
             for p in (ROOT / folder).rglob("*.py")]
    files.extend(ROOT / "configs" / name for name in ("dataset.lock.json", "data_inventory.remote.json"))
    spec = {"config": config, "dataset_revision": revision, "upstream_commit": UPSTREAM_COMMIT,
            "sources": {str(p.relative_to(ROOT)): sha256_file(p) for p in files}}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def memory_snapshot():
    import resource
    import psutil

    return {
        "rss_bytes": psutil.Process().memory_info().rss,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }
