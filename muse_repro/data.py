"""Bounded Arrow batches, stable file/row order and no discarded shard or tail."""
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .common import ROOT
from .download import selected_files

SCALARS = ["129_1", "205", "130_1", "130_2", "130_3", "130_4", "130_5", "206", "213", "214"]
SEQUENCES = ["150_2_180", "151_2_180"]
COLUMNS = ["label_0"] + SCALARS + SEQUENCES


def padded_list(array, length):
    if array.null_count:
        raise ValueError("Null history list; samples must not be silently filtered")
    offsets = array.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    counts = np.diff(offsets)
    output = np.zeros((len(array), length), dtype=np.int64)
    if offsets[-1] > offsets[0]:
        values = array.values.slice(int(offsets[0]), int(offsets[-1] - offsets[0]))
        if values.null_count:
            raise ValueError("Null history item")
        values = values.to_numpy(zero_copy_only=False)
        rows = np.repeat(np.arange(len(array)), counts)
        positions = np.arange(len(values)) - np.repeat(offsets[:-1] - offsets[0], counts)
        positions += np.repeat(length - counts, counts)
        valid = positions >= 0
        output[rows[valid], positions[valid]] = values[valid]
    return output


def convert_batch(record, max_seq_len=1000):
    arrays = {name: record.column(record.schema.get_field_index(name)) for name in COLUMNS}
    result = {}
    for key in SCALARS:
        if arrays[key].null_count:
            raise ValueError(f"Null scalar: {key}")
        result[key] = torch.from_numpy(arrays[key].to_numpy(zero_copy_only=False).astype(np.int64, copy=True))
    for key in SEQUENCES:
        result[key] = torch.from_numpy(padded_list(arrays[key], max_seq_len))
    if not np.array_equal(np.diff(arrays[SEQUENCES[0]].offsets), np.diff(arrays[SEQUENCES[1]].offsets)):
        raise ValueError("Item/category history lengths differ")
    labels = np.asarray(arrays["label_0"].to_pylist(), dtype=np.int64)
    if labels.shape != (record.num_rows, 2) or not np.all((labels == 0) | (labels == 1)) or not np.all(labels.sum(1) == 1):
        raise ValueError("Expected binary one-hot labels")
    result["label"] = torch.from_numpy(labels)
    return result


def verified_files(bootstrap=False, train_only=False):
    manifest = json.loads((ROOT / "configs/dataset.lock.json").read_text())
    splits = {"train": [], "test": []}
    for entry in selected_files(manifest, bootstrap):
        split = entry["path"].split("/")[0]
        if train_only and split == "test":
            continue
        path = ROOT / "data/taobao-mm" / entry["path"]
        marker = path.with_name(path.name + ".verified.json")
        if not path.is_file() or not marker.is_file():
            raise FileNotFoundError(f"Missing verified file: {path}. Run python -m muse_repro.download first.")
        saved = json.loads(marker.read_text())
        if (saved["revision"] != manifest["revision"] or saved["sha256"] != entry["sha256"]
                or path.stat().st_size != entry["size"]):
            raise ValueError(f"Verification mismatch: {path}")
        if path.suffix == ".parquet":
            splits[split].append(path)
    return {name: sorted(paths) for name, paths in splits.items()}


def check_inventory(splits, inventory):
    for split, paths in splits.items():
        expected = inventory["splits"][split]
        rows = [pq.ParquetFile(path).metadata.num_rows for path in paths]
        if rows != [s["rows"] for s in expected["shards"]] or sum(rows) != expected["rows"]:
            raise ValueError(f"Local {split} coverage differs from the pinned inventory")


def batches(paths, batch_size=1000, max_seq_len=1000, start_row=0, limit=None):
    """Start at a global row cursor, skip whole row groups, combine shard tails."""
    if batch_size < 1 or start_row < 0:
        raise ValueError("Invalid batch size/cursor")
    skipped = 0
    consumed = start_row
    emitted = 0
    pending = []
    pending_size = 0
    for path in paths:
        parquet = pq.ParquetFile(path)
        rows = parquet.metadata.num_rows
        if skipped + rows <= start_row:
            skipped += rows
            continue
        local_start = max(0, start_row - skipped)
        group_start = 0
        for group in range(parquet.num_row_groups):
            group_rows = parquet.metadata.row_group(group).num_rows
            if group_start + group_rows <= local_start:
                group_start += group_rows
                continue
            position = group_start
            for record in parquet.iter_batches(batch_size=batch_size, row_groups=[group], columns=COLUMNS, use_threads=False):
                record_end = position + record.num_rows
                if record_end <= local_start:
                    position = record_end
                    continue
                if position < local_start:
                    record = record.slice(local_start - position)
                position = record_end
                offset = 0
                while offset < record.num_rows:
                    take = min(batch_size - pending_size, record.num_rows - offset)
                    if limit is not None:
                        take = min(take, limit - emitted - pending_size)
                    if take <= 0:
                        break
                    pending.append(convert_batch(record.slice(offset, take), max_seq_len))
                    pending_size += take
                    offset += take
                    if pending_size == batch_size or (limit is not None and emitted + pending_size == limit):
                        output = pending[0] if len(pending) == 1 else {key: torch.cat([x[key] for x in pending]) for key in pending[0]}
                        consumed += pending_size
                        emitted += pending_size
                        yield output, consumed
                        pending = []
                        pending_size = 0
                        if limit is not None and emitted >= limit:
                            return
            group_start += group_rows
        skipped += rows
    if pending:
        output = pending[0] if len(pending) == 1 else {key: torch.cat([x[key] for x in pending]) for key in pending[0]}
        yield output, consumed + pending_size

