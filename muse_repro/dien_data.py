"""A bounded, resumable negative population from positive TRAIN targets only."""
import fcntl
import json
import os

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT, atomic_json, now, sha256_file
from .data import verified_files

DIRECTORY = ROOT / "data/taobao-mm/derived"


def remap(keys, values):
    positions = np.searchsorted(keys, values)
    inside = positions < len(keys)
    valid = inside.copy()
    valid[inside] &= keys[positions[inside]] == values[inside]
    return np.where(valid, positions + 1, 0).astype(np.int32)


def append_positive_pairs(record, item_keys, category_keys):
    arrays = {name: record.column(record.schema.get_field_index(name)) for name in ("205", "206", "label_0")}
    labels = np.asarray(arrays["label_0"].to_pylist(), dtype=np.int8)
    if labels.shape != (record.num_rows, 2) or not np.all(labels.sum(1) == 1) or not np.all((labels == 0) | (labels == 1)):
        raise ValueError("Negative population requires binary one-hot training labels")
    positive = labels[:, 1] == 1
    items = remap(item_keys, arrays["205"].to_numpy(zero_copy_only=False)[positive])
    categories = remap(category_keys, arrays["206"].to_numpy(zero_copy_only=False)[positive])
    # OOV items cannot supply a distinct meaningful negative embedding.
    keep = items != 0
    return np.stack((items[keep], categories[keep]), axis=1)


def ensure_catalog():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    lock = (DIRECTORY / "dien_negative_pairs.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    manifest = json.loads((ROOT / "configs/dataset.lock.json").read_text())
    finished = DIRECTORY / "dien_negative_pairs.json"
    destination = DIRECTORY / "dien_negative_pairs.npy"
    if finished.exists():
        saved = json.loads(finished.read_text())
        if saved["revision"] != manifest["revision"] or destination.stat().st_size != saved["bytes"]:
            raise ValueError("Negative population revision/size mismatch")
        return {**saved, "path": destination}
    paths = verified_files(train_only=True)["train"]
    expected = json.loads((ROOT / "configs/data_inventory.remote.json").read_text())["splits"]["train"]["rows"]
    progress = DIRECTORY / "dien_negative_pairs.progress.json"
    partial = DIRECTORY / "dien_negative_pairs.partial.npy"
    state = json.loads(progress.read_text()) if progress.exists() else {"revision": manifest["revision"], "shards": 0, "train_rows": 0, "pairs": 0}
    if state["revision"] != manifest["revision"]:
        raise ValueError("Negative population partial belongs to another revision")
    # Recover a crash after the final rename but before the commit metadata write.
    source = destination if destination.exists() and not partial.exists() and state["shards"] == len(paths) else partial
    pool = np.lib.format.open_memmap(source, mode="r+" if source.exists() else "w+", dtype=np.int32, shape=(expected, 2))
    if pool.shape != (expected, 2) or pool.dtype != np.int32:
        raise ValueError("Negative population partial has an incompatible header")
    maps = ROOT / "data/taobao-mm/feature_map"
    item_keys = np.load(maps / "150_2_180_sorted_map_p90.npy", mmap_mode="r")
    category_keys = np.load(maps / "151_2_180_sorted_map.npy", mmap_mode="r")
    for shard_index in range(state["shards"], len(paths)):
        path = paths[shard_index]
        parquet = pq.ParquetFile(path)
        for record in parquet.iter_batches(batch_size=65536, columns=["205", "206", "label_0"], use_threads=False):
            pairs = append_positive_pairs(record, item_keys, category_keys)
            cursor = state["pairs"]
            pool[cursor:cursor + len(pairs)] = pairs
            state["pairs"] += len(pairs)
            state["train_rows"] += record.num_rows
        pool.flush()
        state.update(shards=shard_index + 1, updated_at=now())
        atomic_json(progress, state)
        print(json.dumps(state), flush=True)
    if state["train_rows"] != expected or state["pairs"] < 2:
        raise ValueError("Negative population has incomplete train coverage")
    pool.flush()
    del pool
    if source != destination:
        os.replace(partial, destination)
    state.update(bytes=destination.stat().st_size, sha256=sha256_file(destination),
                 policy="Positive training targets with empirical multiplicity, p90-known item IDs, paired observed categories; no test rows",
                 capacity_rows=expected, dtype="int32", shape=[expected, 2], complete=True)
    atomic_json(finished, state)
    return {**state, "path": destination}


if __name__ == "__main__":
    print(json.dumps(ensure_catalog(), indent=2, default=str))
