"""Read-only main artifacts and independent rank-based GAUC statistics."""
import json

import numpy as np

from muse_repro.common import ROOT as PROJECT, atomic_json, now, read

OUT = PROJECT / "runs/analysis"
MAIN = PROJECT / "runs/full"
METHODS = ("din", "dien", "sim-hard", "sim-soft", "muse")


def log(phase, **kwargs):
    item = {"time": now(), "phase": phase, **kwargs}
    print(json.dumps(item, ensure_ascii=False, allow_nan=False), flush=True)
    atomic_json(OUT / "analysis_progress.json", item)


def predictions(method):
    directory = MAIN / f"{method}_seed42"
    return {name: np.load(directory / f"predictions_{name}.npy", mmap_mode="r") for name in ("uid", "label", "score")}


def shards(split):
    manifest = read(PROJECT / "configs/dataset.lock.json")
    return [PROJECT / "data/taobao-mm" / entry["path"] for entry in manifest["files"]
            if entry["path"].startswith(split + "/") and entry["path"].endswith(".parquet")]


def rank_users(uid, label, score):
    """Average ranks within ties; subtract each user's local rank origin."""
    uid, label, score = np.asarray(uid), np.asarray(label), np.asarray(score)
    if not len(uid):
        return {"uid": np.array([], dtype=np.int64), "count": np.array([], dtype=np.int64),
                "positive": np.array([], dtype=np.int64), "auc": np.array([]), "strict_auc": np.array([])}
    order = np.lexsort((score, uid))
    u, y, p = uid[order], label[order].astype(np.int64), score[order]
    user_start = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
    tie_start = np.flatnonzero(np.r_[True, (u[1:] != u[:-1]) | (p[1:] != p[:-1])])
    tie_end = np.r_[tie_start[1:], len(u)]
    tie_positive = np.add.reduceat(y, tie_start)
    tie_count = tie_end - tie_start
    tie_user_start = np.flatnonzero(np.r_[True, u[tie_start[1:]] != u[tie_start[:-1]]])
    count = np.diff(np.r_[user_start, len(u)])
    positive = np.add.reduceat(y, user_start)
    negative = count - positive
    rank_sum = np.add.reduceat(tie_positive * (tie_start + 1 + tie_end) / 2, tie_user_start) - positive * user_start
    wins = rank_sum - positive * (positive + 1) / 2
    tied_pairs = np.add.reduceat(tie_positive * (tie_count - tie_positive), tie_user_start)
    denominator = positive * negative
    auc = np.divide(wins, denominator, out=np.zeros(len(count), dtype=np.float64), where=denominator != 0)
    strict = np.divide(wins - tied_pairs / 2, denominator, out=np.zeros(len(count), dtype=np.float64), where=denominator != 0)
    return {"uid": u[user_start], "count": count, "positive": positive, "auc": auc, "strict_auc": strict}


def summarize_users(stat):
    valid = (stat["positive"] > 0) & (stat["positive"] < stat["count"])
    valid_n = int(stat["count"][valid].sum())
    total = int(stat["count"].sum())
    return {"gauc": float(np.sum(stat["auc"][valid] * stat["count"][valid]) / valid_n) if valid_n else None,
            "global_strict_ties_gauc": float(np.sum(stat["strict_auc"][valid] * stat["count"][valid]) / valid_n) if valid_n else None,
            "samples": total, "total_users": len(stat["count"]), "valid_users": int(valid.sum()), "valid_impressions": valid_n,
            "valid_user_fraction": float(valid.mean()) if len(valid) else None,
            "valid_impression_fraction": valid_n / total if total else None}


def all_metrics(uid, label, score):
    stat = rank_users(uid, label, score)
    result = summarize_users(stat)
    labels = np.asarray(label)
    probability = np.clip(np.asarray(score).astype(np.float64), 1e-15, 1 - 1e-15)
    if len(np.unique(labels)) == 2:
        population = rank_users(np.zeros(len(labels), dtype=np.int8), labels, score)
        result["auc"] = float(population["auc"][0])
    else:
        result["auc"] = None
    result["logloss"] = float(-np.mean(labels * np.log(probability) + (1 - labels) * np.log1p(-probability))) if len(labels) else None
    result["positives"] = int(labels.sum())
    return result, stat


def validate_rank_reference():
    rng = np.random.default_rng(12)
    for size in (1, 17, 200):
        uid = rng.integers(0, 10, size)
        y = rng.integers(0, 2, size)
        p = rng.integers(0, 4, size) / 4
        stat = rank_users(uid, y, p)
        for i, user in enumerate(stat["uid"]):
            keep = uid == user
            positive, negative = p[keep & (y == 1)], p[keep & (y == 0)]
            if len(positive) and len(negative):
                difference = positive[:, None] - negative
                assert abs(stat["auc"][i] - ((difference > 0) + .5 * (difference == 0)).mean()) < 1e-13
                assert abs(stat["strict_auc"][i] - (difference > 0).mean()) < 1e-13
