"""Fixed paired-seed design and validation of full-data results."""
import argparse
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
from statistics import mean, stdev

from .common import ROOT, UPSTREAM_COMMIT, atomic_json, identity, read


OUT = ROOT / "runs"
EXPERIMENTS = read(ROOT / "configs/experiments.json")
BASE = read(ROOT / "configs/base.json")
DATASET = read(ROOT / "configs/dataset.lock.json")
REVISION = DATASET["revision"]
INVENTORY = read(ROOT / "configs/data_inventory.remote.json")
SEEDS = tuple(EXPERIMENTS["ablations"]["seeds"])
VARIANTS = tuple(EXPERIMENTS["ablations"]["variants"])
METRICS = ("gauc", "auc", "logloss", "official_batch_gauc")
# A contrast is evaluated within each seed before taking its mean and sample SD.
CONTRASTS = {
    "MUSE - TA + SimTier": {"sa_ta_simtier": 1, "ta_simtier": -1},
    "MUSE - SimTier Only": {"sa_ta_simtier": 1, "simtier_only": -1},
    "TA + SimTier - SimTier Only": {"ta_simtier": 1, "simtier_only": -1},
    "SA-TA Only - TA Only": {"sa_ta_only": 1, "ta_only": -1},
    "SA-TA × SimTier interaction": {"sa_ta_simtier": 1, "ta_simtier": -1, "sa_ta_only": -1, "ta_only": 1},
}


@dataclass(frozen=True)
class Run:
    variant: str
    seed: int
    smoke: bool = False

    @property
    def switch(self):
        # The complete seed-42 model is the main MUSE run, not a second fit.
        return None if self.seed == 42 and self.variant == "sa_ta_simtier" else self.variant

    @property
    def directory(self):
        name = "muse" if self.switch is None else f"esu_{self.switch}"
        return OUT / ("smoke" if self.smoke else "full") / f"{name}_seed{self.seed}"


FULL_RUNS = tuple(Run(variant, seed) for seed in SEEDS for variant in VARIANTS)


def verify_initialization(directory, seed, fingerprint, embedding, dense):
    hashes = {}
    for prefix, module in (("embedding", embedding), ("dense", dense)):
        digest = hashlib.sha256()
        for name, tensor in module.state_dict().items():
            array = tensor.detach().contiguous().numpy()
            digest.update(json.dumps((name, array.shape, array.dtype.str)).encode() + b"\0")
            digest.update(memoryview(array).cast("B"))
        hashes[prefix] = digest.hexdigest()
    group = OUT / f"seed{seed}_initialization.json"
    with group.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        expected = read(group)
        if expected and expected != hashes:
            raise ValueError(f"Seed {seed} template initialization differs across ESU switches")
        if not expected:
            atomic_json(group, hashes)
    atomic_json(directory / "initialization.json", {"identity": fingerprint, "seed": seed, "template_sha256": hashes})


def validate_result(job):
    directory = job.directory
    result = read(directory / "results.json")
    if not result:
        return None
    config = read(directory / "config.json")
    if config.get("identity") != result["identity"]:
        raise ValueError(f"Result/config identity mismatch: {directory}")
    for key, value in BASE.items():
        if config.get(key) != (job.seed if key == "seed" else value):
            raise ValueError(f"Training protocol mismatch ({key}): {directory}")
    expected = {**BASE, "method": "muse", "seed": job.seed, "smoke": job.smoke, "esu_variant": job.switch}
    fields = {"dataset_revision": REVISION, "upstream_commit": UPSTREAM_COMMIT,
              "identity": identity(expected, REVISION), "method": "muse", "seed": job.seed,
              "smoke": job.smoke, "esu_variant": job.switch}
    if any(result.get(k) != value or config.get(k) != value for k, value in fields.items()):
        raise ValueError(f"Experiment identity fields differ: {directory}")
    init = read(directory / "initialization.json")
    if (init.get("identity") != fields["identity"] or init.get("seed") != job.seed
            or not init.get("template_sha256")
            or init["template_sha256"] != read(OUT / f"seed{job.seed}_initialization.json")):
        raise ValueError(f"Shared initialization changed: {directory}")
    train_rows, test_rows = ((BASE["smoke_train_rows"], BASE["smoke_test_rows"]) if job.smoke else
                            tuple(INVENTORY["splits"][split]["rows"] for split in ("train", "test")))
    steps = math.ceil(train_rows / BASE["effective_batch_size"])
    train, evaluation = result["training"], result["evaluation"]
    if (train["train_complete"], train["train_rows"], train["optimizer_steps"], evaluation["evaluation_rows"]) != (True, train_rows, steps, test_rows):
        raise ValueError(f"Train or evaluation coverage differs: {directory}")
    if not job.smoke:
        checkpoint = read(directory / "checkpoint.json")
        if (checkpoint.get("identity"), checkpoint.get("train_rows"), checkpoint.get("optimizer_steps"),
                checkpoint.get("train_complete")) != (result["identity"], train_rows, steps, True):
            raise ValueError(f"Final checkpoint coverage differs: {directory}")
        for name in ("checkpoint.pt", "model.pt"):
            if (directory / name).stat().st_size <= 0:
                raise ValueError(f"Empty model artifact: {directory / name}")
    metrics = {name: evaluation[name] for name in ("gauc", "auc", "logloss")}
    metrics["official_batch_gauc"] = evaluation["official_behavior"]["batch_gauc_strict_ties"]
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError(f"Nonfinite metric in {directory}")
    return {"metrics": metrics, "identity": result["identity"], "train_rows": train_rows, "test_rows": test_rows,
            "optimizer_steps": steps, "result": str(directory.relative_to(ROOT) / "results.json")}


def validate_predictions(job, result):
    """Reuse read-only full-test UID/label from the validated historical run."""
    import numpy as np

    reference = Run("sa_ta_simtier", 42).directory
    directory = job.directory
    paths = {key: directory / f"predictions_{key}.npy" for key in ("uid", "label", "score")}
    artifacts = {key: {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns} for key, path in paths.items()}
    record_path = directory / "prediction_validation.json"
    reference_artifacts = {key: (reference / f"predictions_{key}.npy").stat().st_mtime_ns for key in ("uid", "label")}
    previous = read(record_path)
    if (previous.get("identity") == result["identity"] and previous.get("artifacts") == artifacts
            and previous.get("reference_artifacts") == reference_artifacts and previous.get("passed")):
        return
    actual = {name: np.load(path, mmap_mode="r") for name, path in paths.items()}
    expected = {name: np.load(reference / f"predictions_{name}.npy", mmap_mode="r") for name in ("uid", "label")}
    rows = result["test_rows"]
    for name, dtype in (("uid", np.int64), ("label", np.uint8), ("score", np.float32)):
        if actual[name].shape != (rows,) or actual[name].dtype != dtype:
            raise ValueError(f"Invalid prediction array ({name}): {directory}")
    for start in range(0, rows, 1_000_000):
        block = slice(start, start + 1_000_000)
        if not all(np.array_equal(actual[name][block], expected[name][block]) for name in expected):
            raise ValueError(f"UID/label mismatch at rows starting from {start}: {directory}")
        scores = actual["score"][block]
        if not (np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all()):
            raise ValueError(f"Invalid scores at rows starting from {start}: {directory}")
    atomic_json(record_path, {"passed": True, "identity": result["identity"], "artifacts": artifacts,
                             "rows": rows, "reference": str(reference.relative_to(ROOT)), "reference_artifacts": reference_artifacts})


def seed_statistics(values):
    return None if set(values) != set(SEEDS) else {"mean": mean(values.values()), "sample_std": stdev(values.values())}


def summarize():
    results, variants, contrasts = {}, {}, {}
    for variant in VARIANTS:
        results[variant] = {}
        for seed in SEEDS:
            job = Run(variant, seed)
            row = validate_result(job)
            if row is not None:
                validate_predictions(job, row)
                results[variant][seed] = row
        variants[variant] = {metric: seed_statistics({seed: row["metrics"][metric] for seed, row in results[variant].items()})
                             for metric in METRICS}
    for name, factors in CONTRASTS.items():
        contrasts[name] = {}
        for metric in METRICS:
            paired = {seed: sum(weight * results[variant][seed]["metrics"][metric] for variant, weight in factors.items())
                      for seed in SEEDS if all(seed in results[variant] for variant in factors)}
            contrasts[name][metric] = {"per_seed": paired, "statistics": seed_statistics(paired)}
    complete = sum(len(rows) for rows in results.values())
    summary = {"runs_complete": complete, "runs_total": len(FULL_RUNS), "seeds": SEEDS,
               "individual_runs": results, "statistics": variants, "paired_contrasts": contrasts}
    atomic_json(OUT / "ablation_3seed.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print commands only; no data or GPU required")
    args = parser.parse_args()
    if args.plan:
        for job in FULL_RUNS:
            variant = f" --esu-variant {job.switch}" if job.switch else ""
            print(f"python -m muse_repro.run --method muse --seed {job.seed}{variant}")
        return
    if not (Run("sa_ta_simtier", 42).directory / "results.json").exists():
        parser.error("Run full seed-42 MUSE first. Use --plan for the complete command list.")
    summary = summarize()
    print(f"{summary['runs_complete']}/{len(FULL_RUNS)} complete: runs/ablation_3seed.json")


if __name__ == "__main__":
    main()
