"""Predeclared train-exposure and pre-GSU history groups, using existing predictions."""
import csv
import gc

import numpy as np
import pyarrow.parquet as pq

from .base import MAIN, METHODS, OUT, PROJECT, all_metrics, atomic_json, log, now, predictions, read, shards

FREQUENCY_EDGES = np.array([0, 4, 19, 99, 499], dtype=np.int64)
FREQUENCY_LABELS = ("unseen (0)", "1-4", "5-19", "20-99", "100-499", "500+")
LENGTH_EDGES = np.array([0, 49, 199, 499, 999], dtype=np.int64)
LENGTH_LABELS = ("0", "1-49", "50-199", "200-499", "500-999", "1000")


def prepare_frequency():
    finished = OUT / "train_item_frequency.json"
    if finished.exists():
        return read(finished)
    expected = read(PROJECT / "configs/data_inventory.remote.json")["splits"]["train"]["rows"]
    population = np.lib.format.open_memmap(OUT / "train_exposure_items_sorted.npy", mode="w+", dtype=np.int64, shape=(expected,))
    cursor = 0
    for index, path in enumerate(shards("train")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=262144, columns=["205"], use_threads=False):
            n = len(batch)
            population[cursor:cursor+n] = batch.column(0).to_numpy(zero_copy_only=False)
            cursor += n
        if index % 10 == 0:
            log("train_exposure_count_scan", shards=index+1, rows=cursor, total_rows=expected)
    assert cursor == expected
    population.flush()
    population.sort(kind="quicksort")
    population.flush()
    items, counts = np.unique(population, return_counts=True)
    np.save(OUT / "train_frequency_items.npy", items)
    np.save(OUT / "train_frequency_counts.npy", counts.astype(np.int32))
    result = {"completed_at": now(), "train_exposures": cursor, "distinct_items": len(items), "count_sum": int(counts.sum()),
              "definition": "Raw target item 205 exposure counts from every training row, including positive and negative labels; test labels never used",
              "quantiles_over_distinct_train_items": {str(q):float(np.quantile(counts,q)) for q in (0,.1,.25,.5,.75,.9,.99,1)},
              "frequency_edges": FREQUENCY_EDGES.tolist(), "frequency_labels": FREQUENCY_LABELS}
    atomic_json(finished, result)
    return result


def prepare_histories():
    finished = OUT / "history_lengths.json"
    if finished.exists():
        return read(finished)
    expected = read(PROJECT / "configs/data_inventory.remote.json")["splits"]["test"]["rows"]
    effective = np.lib.format.open_memmap(OUT / "test_history_lengths.npy", mode="w+", dtype=np.int32, shape=(expected,))
    original = np.lib.format.open_memmap(OUT / "test_raw_history_lengths.npy", mode="w+", dtype=np.int32, shape=(expected,))
    cursor = 0
    for index, path in enumerate(shards("test")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["150_2_180", "151_2_180"], use_threads=False):
            item = batch.column(0)
            category = batch.column(1)
            assert not item.null_count and not category.null_count
            offsets = item.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
            counts = np.diff(offsets)
            assert np.array_equal(counts, np.diff(category.offsets.to_numpy(zero_copy_only=False)))
            start, end = int(offsets[0]), int(offsets[-1])
            values = item.values.slice(start, end-start)
            assert not values.null_count
            values = values.to_numpy(zero_copy_only=False)
            zeros = np.empty(len(values)+1, dtype=np.int32)
            zeros[0] = 0
            np.cumsum(values == 0, dtype=np.int32, out=zeros[1:])
            left, right = offsets[:-1]-start, offsets[1:]-start
            raw_valid = counts - (zeros[right] - zeros[left])
            clipped_left = np.maximum(left, right-1000)
            clipped_valid = np.minimum(counts, 1000) - (zeros[right] - zeros[clipped_left])
            n = len(batch)
            effective[cursor:cursor+n] = clipped_valid
            original[cursor:cursor+n] = raw_valid
            cursor += n
        effective.flush()
        original.flush()
        if index % 3 == 0:
            log("test_history_length_scan", shards=index+1, rows=cursor, total_rows=expected)
    assert cursor == expected
    unique, counts = np.unique(effective, return_counts=True)
    summary = {"completed_at": now(), "rows": cursor, "definition": "Number of raw nonzero item IDs after loader last-1000 truncation, before p90 lookup and SCL GSU; OOV is not padding",
               "item_category_lengths_aligned_all_rows": True, "min": int(effective.min()), "max":int(effective.max()),
               "raw_min":int(original.min()), "raw_max":int(original.max()), "distinct_lengths":len(unique),
               "histogram": {str(int(x)):int(n) for x,n in zip(unique,counts)},
               "length_edges":LENGTH_EDGES.tolist(), "length_labels":LENGTH_LABELS,
               "unidentified": "No behavior timestamps are present in public processed columns; chronology cannot be verified against real time"}
    atomic_json(finished, summary)
    return summary


def groups():
    item = np.load(OUT / "test_items.npy", mmap_mode="r")
    keys = np.load(OUT / "train_frequency_items.npy", mmap_mode="r")
    counts = np.load(OUT / "train_frequency_counts.npy", mmap_mode="r")
    frequency = np.lib.format.open_memmap(OUT / "test_target_train_frequency.npy", mode="w+", dtype=np.int32, shape=item.shape)
    for start in range(0,len(item),262144):
        values = item[start:start+262144]
        index = np.searchsorted(keys,values)
        in_bounds = index < len(keys)
        known = in_bounds.copy()
        known[in_bounds] &= keys[index[in_bounds]] == values[in_bounds]
        chunk = np.zeros(len(values),dtype=np.int32)
        chunk[known] = counts[index[known]]
        frequency[start:start+len(values)] = chunk
    frequency.flush()
    length = np.load(OUT / "test_history_lengths.npy",mmap_mode="r")
    frequency_group = np.searchsorted(FREQUENCY_EDGES,frequency,side="left").astype(np.uint8)
    length_group = np.searchsorted(LENGTH_EDGES,length,side="left").astype(np.uint8)
    np.save(OUT / "frequency_group.npy",frequency_group)
    np.save(OUT / "length_group.npy",length_group)
    return (("train_item_exposure",frequency_group,FREQUENCY_LABELS),("pre_gsu_history_length",length_group,LENGTH_LABELS))


def analyze_groups():
    datasets = {method: predictions(method) for method in METHODS}
    rows = []
    for grouping, assignments, labels in groups():
        for index,label in enumerate(labels):
            keep = np.flatnonzero(assignments == index)
            for method in METHODS:
                values = datasets[method]
                if len(keep) == len(assignments):
                    measured = read(OUT / "main_validation.json")["methods"][method]["metrics_recomputed"].copy()
                else:
                    measured, _ = all_metrics(values["uid"][keep],values["label"][keep],values["score"][keep])
                row = {"grouping":grouping,"group":label,"group_index":index,"method":method,**measured}
                rows.append(row)
                log("group_metrics", grouping=grouping, group=label, method=method, samples=len(keep), gauc=row["gauc"])
                gc.collect()
    improvements = []
    for grouping in ("train_item_exposure","pre_gsu_history_length"):
        subset = [row for row in rows if row["grouping"] == grouping]
        for muse in [row for row in subset if row["method"] == "muse"]:
            for baseline in [row for row in subset if row["group_index"] == muse["group_index"] and row["method"] != "muse"]:
                valid = muse["gauc"] is not None and baseline["gauc"] is not None
                improvements.append({"grouping":grouping,"group":muse["group"],"group_index":muse["group_index"],"baseline":baseline["method"],
                    "samples":muse["samples"],"gauc_absolute_gain":muse["gauc"]-baseline["gauc"] if valid else None,
                    "gauc_relative_gain_percent":100*(muse["gauc"]-baseline["gauc"])/baseline["gauc"] if valid and baseline["gauc"] else None,
                    "auc_absolute_gain":muse["auc"]-baseline["auc"] if muse["auc"] is not None and baseline["auc"] is not None else None,
                    "logloss_relative_reduction_percent":100*(baseline["logloss"]-muse["logloss"])/baseline["logloss"] if baseline["logloss"] else None})
    result = {"completed_at":now(),"rows":rows,"muse_improvements":improvements,
              "protocol":"GAUC groups users within each subset and weights only valid-user impressions in that subset; no test-based group tuning",
              "predeclared_groups":read(PROJECT / "configs/analysis_protocol.json")}
    atomic_json(OUT / "group_metrics.json",result)
    with (OUT / "group_metrics.csv").open("w",newline="",encoding="utf-8-sig") as handle:
        keys = sorted(set(key for row in rows for key in row))
        writer = csv.DictWriter(handle,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    return result


def main():
    prepare_frequency()
    prepare_histories()
    analyze_groups()
    log("group_analysis_complete")


if __name__ == "__main__":
    main()
