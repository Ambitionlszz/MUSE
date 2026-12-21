"""One independent GPU experiment, optimizer-boundary resume and full evaluation."""
import argparse
import fcntl
import gc
import json
import os
import random
import signal
import sys
import time
import traceback

import numpy as np
import pyarrow as pa
import torch

from .common import ROOT, UPSTREAM_COMMIT, atomic_json, identity, memory_snapshot, now, sha256_file
from .data import batches, check_inventory, verified_files
from .multiseed import BASE, EXPERIMENTS, INVENTORY, REVISION, SEEDS, VARIANTS, Run, verify_initialization
from .metrics import OfficialMetrics, evaluate_predictions
from .model import create_models

STOP = False


def stop_requested(signum, frame):
    global STOP
    STOP = True


def event(directory, phase, **kwargs):
    item = {"time": now(), "phase": phase, **kwargs}
    print(json.dumps(item, ensure_ascii=False, allow_nan=False), flush=True)
    with (directory / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(directory, embedding, dense, dense_opt, sparse_opt, state, config, fingerprint):
    if config.get("smoke"):
        atomic_json(directory / "smoke_state.json", {"identity":fingerprint,**state,
                    "note":"GPU smoke validates optimization and evaluation; full weights/optimizer archives are retained only for full experiments"})
        return
    temporary = directory / "checkpoint.tmp.pt"
    payload = {"format": 1, "identity": fingerprint, "config": config, "state": state,
               "embedding": embedding.state_dict(), "dense": dense.state_dict(),
               "dense_optimizer": dense_opt.state_dict(), "sparse_optimizer": sparse_opt.state_dict(), "rng": rng_state()}
    from .storage import tensor_bytes, write_budget
    with write_budget(directory, tensor_bytes(payload), "checkpoint"):
        torch.save(payload, temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, directory / "checkpoint.pt")
        atomic_json(directory / "checkpoint.json", {"saved_at": now(), "identity": fingerprint, **state})
    event(directory, "checkpoint", **state)


def activate_models(embedding, dense):
    embedding.defer_cuda = False
    embedding.move_feature_map_to_cuda(True, True)
    embedding.to("cuda:0")
    dense.to("cuda:0")
    gc.collect()


def memory_guard(config):
    snapshot = memory_snapshot()
    if snapshot["rss_bytes"] > config["max_process_rss_gib"] * (1 << 30):
        raise MemoryError(f"Configured memory budget exceeded: {snapshot}")
    return snapshot


def train(directory, config, fingerprint, embedding, dense, forward, dense_opt, sparse_opt, state, train_files, total_rows):
    embedding.train()
    dense.train()
    effective = config["effective_batch_size"]
    if effective % config["micro_batch_size"]:
        raise ValueError("micro_batch_size must divide effective_batch_size")
    dense_opt.zero_grad(set_to_none=True)
    sparse_opt.zero_grad(set_to_none=True)
    accumulated = 0
    weighted_loss = 0.0
    step_started = time.monotonic()
    wall_started = step_started
    previous_wall = state.get("training_wall_seconds", 0.0)
    benchmark_rows = 0
    benchmark_seconds = 0.0
    throughput = state.get("stable_samples_per_second")
    torch.cuda.reset_peak_memory_stats()
    estimate_rows = INVENTORY["splits"]["train"]["rows"]
    for raw, cursor in batches(train_files, batch_size=config["micro_batch_size"], max_seq_len=config["max_seq_len"], start_row=state["train_rows"], limit=total_rows - state["train_rows"]):
        count = len(raw["label"])
        group_size = min(effective, total_rows - (cursor - count - accumulated))
        loss, prop = forward(raw)
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Nonfinite loss")
        (loss.sum() * (count / group_size)).backward()
        weighted_loss += float(loss.detach().sum()) * count
        accumulated += count
        del loss, prop, raw
        if accumulated < group_size:
            continue
        if accumulated != group_size:
            raise ValueError("Optimizer boundary mismatch")
        sparse_nonzeros = 0
        for parameter in embedding.get_sparse_parameters():
            if parameter.grad is not None:
                if not parameter.grad.is_sparse:
                    raise TypeError("Sparse embedding has dense gradient")
                parameter.grad = parameter.grad.coalesce()
                sparse_nonzeros += parameter.grad._nnz()
                if not torch.isfinite(parameter.grad.values()).all():
                    raise FloatingPointError("Nonfinite sparse gradient")
        for parameter in dense.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError("Nonfinite dense gradient")
        dense_opt.step()
        sparse_opt.step()
        if state["optimizer_steps"] == 0:
            populated = [x for x in sparse_opt.state.values() if "exp_avg" in x]
            if not populated or not sparse_nonzeros:
                raise RuntimeError("SparseAdam did not initialize/update its moments")
            if not any(bool(x["exp_avg"].count_nonzero()) for x in populated):
                raise RuntimeError("SparseAdam moments remained zero")
            event(directory, "sparseadam_validated", parameter_states=len(populated), sparse_gradient_rows=sparse_nonzeros)
        dense_opt.zero_grad(set_to_none=True)
        sparse_opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        seconds = time.monotonic() - step_started
        state["train_rows"] = cursor
        state["optimizer_steps"] += 1
        state["training_seconds"] += seconds
        state["training_wall_seconds"] = previous_wall + time.monotonic() - wall_started
        state["loss_sum"] += weighted_loss
        if state["optimizer_steps"] > 2:
            benchmark_rows += accumulated
            benchmark_seconds += seconds
        snapshot = memory_guard(config)
        throughput = benchmark_rows / benchmark_seconds if benchmark_seconds else None
        event(directory, "train", optimizer_step=state["optimizer_steps"], train_rows=cursor, batch_rows=accumulated,
              loss=weighted_loss / accumulated, step_seconds=seconds, samples_per_second=accumulated / seconds,
              stable_samples_per_second=throughput, estimated_full_epoch_hours=(estimate_rows / throughput / 3600 if throughput else None),
              gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(), gpu_reserved_bytes=torch.cuda.memory_reserved(), **snapshot)
        atomic_json(directory / "progress.json", {"phase": "training", "updated_at": now(), **state, "total_train_rows": total_rows, "stable_samples_per_second": throughput,
                                                    "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(), **snapshot})
        if STOP or state["optimizer_steps"] % config["checkpoint_every_steps"] == 0:
            save_checkpoint(directory, embedding, dense, dense_opt, sparse_opt, state, config, fingerprint)
        accumulated = 0
        weighted_loss = 0.0
        step_started = time.monotonic()
        if STOP:
            atomic_json(directory / "status.json", {"phase": "paused", "reason": "signal; optimizer-boundary checkpoint saved", **state})
            return False
    if state["train_rows"] != total_rows or accumulated:
        raise RuntimeError("Training did not consume every planned row")
    state["train_complete"] = True
    state["stable_samples_per_second"] = throughput if total_rows else None
    state["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    state["peak_rss_bytes"] = memory_snapshot()["peak_rss_bytes"]
    save_checkpoint(directory, embedding, dense, dense_opt, sparse_opt, state, config, fingerprint)
    state["training_wall_seconds"] = previous_wall + time.monotonic() - wall_started
    return True


@torch.no_grad()
def evaluate(directory, config, fingerprint, embedding, dense, forward, test_files, total_rows):
    embedding.eval()
    dense.eval()
    progress_path = directory / "evaluation_progress.json"
    saved = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    if saved and (saved["identity"] != fingerprint or saved["total_rows"] != total_rows):
        raise ValueError("Evaluation cursor belongs to a different experiment")
    cursor = saved.get("rows", 0)
    predictions = {}
    for name, dtype in (("uid", np.int64), ("label", np.uint8), ("score", np.float32)):
        path = directory / f"predictions_{name}.npy"
        predictions[name] = np.lib.format.open_memmap(path, mode="r+" if saved else "w+", dtype=dtype, shape=(total_rows,))
    official = OfficialMetrics()
    if saved:
        official.tp = np.asarray(saved["official"]["tp"], dtype=np.int64)
        official.fp = np.asarray(saved["official"]["fp"], dtype=np.int64)
        for key in ("positives", "negatives", "weighted", "valid_impressions"):
            setattr(official, key, saved["official"][key])
    start = time.monotonic()
    elapsed = saved.get("elapsed_seconds", 0.0)
    offset = cursor
    def flush_progress():
        for value in predictions.values():
            value.flush()
        snapshot = {"tp": official.tp.tolist(), "fp": official.fp.tolist(), "positives": official.positives, "negatives": official.negatives, "weighted": official.weighted, "valid_impressions": official.valid_impressions}
        atomic_json(progress_path, {"identity": fingerprint, "rows": cursor, "total_rows": total_rows,
                                   "elapsed_seconds": elapsed + time.monotonic() - start, "official": snapshot})
    for index, (raw, end) in enumerate(batches(test_files, batch_size=config["micro_batch_size"], start_row=cursor, max_seq_len=config["max_seq_len"], limit=total_rows - cursor)):
        uid = raw["129_1"].numpy()
        label = raw["label"][:, 1].numpy().astype(np.uint8)
        loss, prop = forward(raw)
        if not torch.isfinite(loss).all() or not torch.isfinite(prop).all():
            raise FloatingPointError("Nonfinite evaluation output")
        score = prop[:, 1].cpu().numpy()
        predictions["uid"][cursor:end] = uid
        predictions["label"][cursor:end] = label
        predictions["score"][cursor:end] = score
        official.update(uid, label, score)
        cursor = end
        if (index + 1) % config["eval_progress_every_batches"] == 0 or STOP:
            memory_guard(config)
            flush_progress()
            event(directory, "evaluate", rows=cursor, total_rows=total_rows, samples_per_second=(cursor - offset) / (time.monotonic() - start))
        if STOP:
            return None
    if cursor != total_rows:
        raise RuntimeError("Evaluation is missing rows")
    flush_progress()
    inference_seconds = elapsed + time.monotonic() - start
    event(directory, "global_metrics_start", rows=total_rows)
    metrics_start = time.monotonic()
    result = evaluate_predictions(predictions["uid"], predictions["label"], predictions["score"])
    result.update({"official_behavior": official.result(), "evaluation_rows": cursor, "inference_seconds": inference_seconds,
                   "inference_samples_per_second": total_rows / inference_seconds, "global_metric_seconds": time.monotonic() - metrics_start,
                   "prediction_order": "dataset manifest lexicographic shard order, then parquet row order; no dropped rows"})
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=EXPERIMENTS["methods_in_priority_order"], required=True)
    parser.add_argument("--smoke", action="store_true", help="Short GPU run, still using full vocabulary")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=BASE["seed"])
    parser.add_argument("--esu-variant", choices=VARIANTS)
    args = parser.parse_args(argv)
    if args.method != "muse" and args.esu_variant:
        parser.error("--esu-variant requires --method muse")
    return args


def main():
    process_started = time.monotonic()
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Training requires CUDA. For CPU validation use python -m unittest discover -s tests")
    if INVENTORY["revision"] != REVISION:
        raise ValueError("Footer inventory revision mismatch")
    config = {**BASE, "seed": args.seed, "method": args.method, "smoke": args.smoke, "esu_variant": None}
    if args.method == "muse":
        job = Run(args.esu_variant or "sa_ta_simtier", args.seed, args.smoke)
        config["esu_variant"] = job.switch
        directory = job.directory
    else:
        directory = ROOT / "runs" / ("smoke" if args.smoke else "full") / f"{args.method}_seed{args.seed}"
    splits = verified_files(bootstrap=args.smoke and args.method != "dien")
    if not args.smoke:
        check_inventory(splits, INVENTORY)
    train_files, test_files = splits["train"], splits["test"]
    if args.smoke:
        train_files, test_files = train_files[:1], test_files[:1]
        total_train, total_test = config["smoke_train_rows"], config["smoke_test_rows"]
    else:
        total_train, total_test = (INVENTORY["splits"][name]["rows"] for name in ("train", "test"))
    if args.method == "dien":
        from .dien_data import ensure_catalog
        catalog = ensure_catalog()
        if sha256_file(catalog["path"]) != catalog["sha256"]:
            raise ValueError("DIEN negative population SHA256 mismatch")
        config.update(dien_auxiliary_weight=EXPERIMENTS["dien"]["auxiliary_weight"],
                      dien_negative_catalog_sha256=catalog["sha256"], dien_negative_catalog_pairs=catalog["pairs"])
    fingerprint = identity(config, REVISION)
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / ".run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (directory / "results.json").exists():
        result = json.loads((directory / "results.json").read_text())
        if result["identity"] != fingerprint:
            raise ValueError("Output directory already contains a different configuration")
        print("Experiment already complete", directory, flush=True)
        return
    previous_hook = sys.excepthook

    def record_failure(kind, error, tb):
        atomic_json(directory / "status.json", {"phase": "failed", "updated_at": now(), "pid": os.getpid(),
                                               "error": repr(error), "traceback": "".join(traceback.format_exception(kind, error, tb))})
        previous_hook(kind, error, tb)
    sys.excepthook = record_failure
    execution = {"started_at": now(), "resuming": (directory / "checkpoint.pt").exists()}
    atomic_json(directory / "status.json", {"phase": "initializing", "updated_at": now(), "execution": execution})
    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGINT, stop_requested)
    torch.set_num_threads(config["cpu_threads"])
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(config["arrow_threads"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    atomic_json(directory / "config.json", {**config, "dataset_revision": REVISION,
                                           "upstream_commit": UPSTREAM_COMMIT, "identity": fingerprint})
    event(directory, "initializing", planned_train_rows=total_train, planned_test_rows=total_test, **memory_snapshot())
    model_start = time.monotonic()
    embedding, dense, forward = create_models(config, prepare_only=True)
    if args.method == "muse":
        verify_initialization(directory, config["seed"], fingerprint, embedding, dense)
    activate_models(embedding, dense)
    dense_opt = torch.optim.AdamW(dense.parameters(), lr=config["dense_lr"], weight_decay=config["adamw_weight_decay"], betas=tuple(config["adam_betas"]), eps=config["adam_eps"], fused=True)
    sparse_opt = torch.optim.SparseAdam(embedding.get_sparse_parameters(), lr=config["sparse_lr"], betas=tuple(config["adam_betas"]), eps=config["adam_eps"])
    state = {"train_rows": 0, "optimizer_steps": 0, "training_seconds": 0.0, "loss_sum": 0.0, "train_complete": False}
    checkpoint_path = directory / "checkpoint.pt"
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
        if checkpoint["identity"] != fingerprint:
            raise ValueError("Checkpoint configuration, code or dataset revision mismatch")
        embedding.load_state_dict(checkpoint["embedding"])
        dense.load_state_dict(checkpoint["dense"])
        dense_opt.load_state_dict(checkpoint["dense_optimizer"])
        sparse_opt.load_state_dict(checkpoint["sparse_optimizer"])
        state = checkpoint["state"]
        restore_rng(checkpoint["rng"])
        del checkpoint
        gc.collect()
        event(directory, "resumed", **state)
    event(directory, "initialized", initialization_seconds=time.monotonic() - model_start, **memory_guard(config))
    atomic_json(directory / "status.json", {"phase": "evaluating" if state["train_complete"] else "training", "updated_at": now(), "pid": os.getpid(), **state})
    if not state["train_complete"]:
        if not train(directory, config, fingerprint, embedding, dense, forward, dense_opt, sparse_opt, state, train_files, total_train):
            return
    atomic_json(directory / "status.json", {"phase": "evaluating", "updated_at": now(), "pid": os.getpid(), **state})
    evaluation = evaluate(directory, config, fingerprint, embedding, dense, forward, test_files, total_test)
    if evaluation is None:
        atomic_json(directory / "status.json", {"phase": "paused", "reason": "signal; evaluation cursor saved", **state})
        return
    if not args.smoke:
        from .storage import tensor_bytes, write_budget
        exported = {"embedding":embedding.state_dict(),"dense":dense.state_dict(),"config":config,"identity":fingerprint}
        with write_budget(directory,tensor_bytes(exported),"final_model"):
            torch.save(exported,directory / "model.pt")
    result = {"identity": fingerprint, "method": args.method, "seed": config["seed"], "smoke": args.smoke, "completed_at": now(),
              "esu_variant": config["esu_variant"],
              "dataset_revision": REVISION, "upstream_commit": UPSTREAM_COMMIT,
              "execution": execution,
              "training": state, "evaluation": evaluation, "resources": memory_snapshot(),
              "wall_seconds_this_process": time.monotonic() - process_started,
              "paper_comparison_note": "Global ties-aware GAUC and full-row coverage differ from official batch metrics"}
    atomic_json(directory / "results.json", result)
    atomic_json(directory / "status.json", {"phase": "complete", "completed_at": now(), "train_rows": total_train, "test_rows": total_test})
    event(directory, "complete", results=str(directory / "results.json"), global_gauc=evaluation["gauc"], auc=evaluation["auc"], logloss=evaluation["logloss"])


if __name__ == "__main__":
    main()
