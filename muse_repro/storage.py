"""Serialize this project's large writes and retain a fixed free-space margin."""
from contextlib import contextmanager
import fcntl
import shutil


def tensor_bytes(value):
    if hasattr(value, "numel") and hasattr(value, "element_size"):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(item) for item in value)
    return 0


@contextmanager
def write_budget(directory, size, purpose):
    required = size + (8 << 30) + (16 << 20)
    with (directory.parents[1] / ".large-write.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if shutil.disk_usage(directory).free < required:
            raise OSError(f"Insufficient space for {purpose}: need {required} free bytes")
        yield
