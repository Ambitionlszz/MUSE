"""Validate full main experiment coverage, predictions and metrics without retraining."""
import gc

import numpy as np
import pyarrow.parquet as pq

from .base import MAIN, METHODS, OUT, PROJECT, all_metrics, atomic_json, log, now, predictions, rank_users, read, shards, validate_rank_reference


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    validate_rank_reference()
    base = read(PROJECT / "configs/base.json")
    plan = read(PROJECT / "configs/data_inventory.remote.json")
    ntrain, ntest = (plan["splits"][name]["rows"] for name in ("train", "test"))
    revision = read(PROJECT / "configs/dataset.lock.json")["revision"]
    arrays = {method: predictions(method) for method in METHODS}
    baseline = arrays["muse"]
    protocol = ("seed", "epochs", "embedding_dim", "max_seq_len", "keep_top", "micro_batch_size", "effective_batch_size", "dense_lr", "sparse_lr", "adamw_weight_decay", "adam_betas", "adam_eps", "precision", "shuffle", "item_id_p90", "scl_emb_p90")
    review = {"started_at": now(), "passed": False, "revision": revision, "methods": {}, "data_alignment": {}}
    for method, values in arrays.items():
        directory = MAIN / f"{method}_seed42"
        config, result, checkpoint = (read(directory / name) for name in ("config.json", "results.json", "checkpoint.json"))
        assert all(config[key] == base[key] for key in protocol), method
        assert config["identity"] == result["identity"] == checkpoint["identity"]
        assert config["method"] == method and result["dataset_revision"] == revision and not result["smoke"]
        assert result["training"]["train_complete"] and checkpoint["train_complete"]
        assert result["training"]["train_rows"] == checkpoint["train_rows"] == ntrain
        assert result["training"]["optimizer_steps"] == checkpoint["optimizer_steps"] == (ntrain + 7999) // 8000
        assert result["evaluation"]["evaluation_rows"] == ntest
        for name, dtype in (("uid", np.int64), ("label", np.uint8), ("score", np.float32)):
            assert values[name].shape == (ntest,) and values[name].dtype == dtype
        for start in range(0, ntest, 1_000_000):
            end = min(ntest, start + 1_000_000)
            assert np.array_equal(values["uid"][start:end], baseline["uid"][start:end])
            assert np.array_equal(values["label"][start:end], baseline["label"][start:end])
            assert np.isfinite(values["score"][start:end]).all()
            assert ((values["score"][start:end] >= 0) & (values["score"][start:end] <= 1)).all()
        review["methods"][method] = {"identity": result["identity"], "train_rows": ntrain, "test_rows": ntest}
        log("main_metadata_verified", method=method)
    count = 0
    items = np.lib.format.open_memmap(OUT / "test_items.npy", mode="w+", dtype=np.int64, shape=(ntest,))
    for path in shards("test"):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=65536, columns=["129_1", "205", "label_0"], use_threads=False):
            end = count + len(batch)
            uid = batch.column(0).to_numpy(zero_copy_only=False)
            item = batch.column(1).to_numpy(zero_copy_only=False)
            labels = np.asarray(batch.column(2).values.to_numpy()).reshape(-1, 2)
            assert np.array_equal(uid, baseline["uid"][count:end])
            assert np.array_equal(labels[:, 1], baseline["label"][count:end])
            assert np.all(labels.sum(1) == 1)
            items[count:end] = item
            count = end
    items.flush()
    assert count == ntest
    review["data_alignment"] = {"rows": count, "uid_and_label_match_all_methods_and_raw_test": True, "order": "pinned manifest sorted shard order, parquet row order"}
    atomic_json(OUT / "main_coverage_alignment.json", {"passed": True, "completed_at": now(), "review": review})
    for method in METHODS:
        values = arrays[method]
        result = read(MAIN / f"{method}_seed42/results.json")
        measured, stat = all_metrics(values["uid"], values["label"], values["score"])
        for source, destination in (("gauc", "gauc"), ("auc", "auc"), ("logloss", "logloss")):
            assert abs(measured[source] - result["evaluation"][destination]) < 1e-11, (method, source)
        valid = (stat["positive"] > 0) & (stat["positive"] < stat["count"])
        np.savez(OUT / f"user_stats_{method}.npz", uid=stat["uid"], count=stat["count"], positive=stat["positive"],
                 contribution=stat["auc"] * np.where(valid, stat["count"], 0), denominator=np.where(valid, stat["count"], 0))
        strict_sum, strict_n = 0.0, 0
        for start in range(0, ntest, base["micro_batch_size"]):
            end = min(start + base["micro_batch_size"], ntest)
            part = rank_users(values["uid"][start:end], values["label"][start:end], values["score"][start:end])
            keep = (part["positive"] > 0) & (part["positive"] < part["count"])
            strict_sum += np.sum(part["strict_auc"][keep] * part["count"][keep])
            strict_n += int(part["count"][keep].sum())
        official = strict_sum / strict_n
        assert abs(official - result["evaluation"]["official_behavior"]["batch_gauc_strict_ties"]) < 1e-11
        measured["official_batch_gauc_recomputed"] = float(official)
        measured["official_batch_valid_impressions"] = strict_n
        measured["tie_contribution_to_global_gauc"] = measured["gauc"] - measured["global_strict_ties_gauc"]
        measured["global_vs_batch_boundary_difference_strict_ties"] = measured["global_strict_ties_gauc"] - official
        review["methods"][method]["metrics_recomputed"] = measured
        log("main_metrics_verified", method=method, gauc=measured["gauc"], official_batch_gauc=official)
        del stat
        gc.collect()
        atomic_json(OUT / "main_validation.partial.json", review)
    review["passed"] = True
    review["completed_at"] = now()
    atomic_json(OUT / "main_validation.json", review)
    log("main_validation_complete", passed=True)


if __name__ == "__main__":
    main()
