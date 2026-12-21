"""Exact ties-aware AUC/GAUC plus explicitly labelled official batch metrics."""
import numpy as np


def grouped_auc(uid, label, score, tie_weight=0.5):
    uid, label, score = np.asarray(uid), np.asarray(label), np.asarray(score)
    if len(uid) == 0:
        return {"gauc": None, "valid_users": 0, "total_users": 0, "valid_impressions": 0, "impressions": 0, "weighted_auc_sum": 0.0}
    if not (len(uid) == len(label) == len(score)) or not np.isfinite(score).all():
        raise ValueError("Invalid prediction arrays")
    order = np.lexsort((score, uid))
    users, labels, scores = uid[order], label[order].astype(np.int64), score[order]
    # Reduce ties first. Their average rank contributes half of the tied pairs.
    ties = np.flatnonzero(np.r_[True, (users[1:] != users[:-1]) | (scores[1:] != scores[:-1])])
    positives = np.add.reduceat(labels, ties)
    totals = np.diff(np.r_[ties, len(users)])
    negatives = totals - positives
    user_starts = np.flatnonzero(np.r_[True, users[ties[1:]] != users[ties[:-1]]])
    prior_negative = np.cumsum(negatives) - negatives
    baseline = np.repeat(prior_negative[user_starts], np.diff(np.r_[user_starts, len(ties)]))
    wins = positives * (prior_negative - baseline) + tie_weight * positives * negatives
    user_wins = np.add.reduceat(wins, user_starts)
    user_positive = np.add.reduceat(positives, user_starts)
    user_total = np.add.reduceat(totals, user_starts)
    user_negative = user_total - user_positive
    valid = (user_positive > 0) & (user_negative > 0)
    impressions = int(user_total[valid].sum())
    weighted = float(np.sum(user_wins[valid] / (user_positive[valid] * user_negative[valid]) * user_total[valid]))
    return {"gauc": weighted / impressions if impressions else None, "valid_users": int(valid.sum()), "total_users": len(user_starts),
            "valid_impressions": impressions, "impressions": len(uid), "weighted_auc_sum": weighted,
            "valid_impression_fraction": impressions / len(uid)}


def exact_auc(label, score):
    return grouped_auc(np.zeros(len(label), dtype=np.int8), label, score)["gauc"]


class OfficialMetrics:
    def __init__(self):
        self.thresholds = np.r_[-1e-7, np.arange(1, 199) / 199.0, 1 + 1e-7].astype(np.float32)
        self.tp = np.zeros(200, dtype=np.int64)
        self.fp = np.zeros(200, dtype=np.int64)
        self.positives = 0
        self.negatives = 0
        self.weighted = 0.0
        self.valid_impressions = 0

    def update(self, uid, label, score):
        local = grouped_auc(uid, label, score, tie_weight=0.0)
        self.weighted += local["weighted_auc_sum"]
        self.valid_impressions += local["valid_impressions"]
        self.positives += int(label.sum())
        self.negatives += int(len(label) - label.sum())
        decisions = score[:, None] > self.thresholds
        self.tp += (decisions & (label[:, None] == 1)).sum(0)
        self.fp += (decisions & (label[:, None] == 0)).sum(0)

    def result(self):
        recall = (self.tp + 1e-6) / (self.positives + 1e-6)
        false_positive_rate = self.fp / (self.negatives + 1e-6)
        return {"batch_gauc_strict_ties": self.weighted / self.valid_impressions if self.valid_impressions else None,
                "batch_gauc_valid_impressions": self.valid_impressions,
                "auc_200_thresholds": float(np.sum((false_positive_rate[:-1] - false_positive_rate[1:]) * (recall[:-1] + recall[1:]) / 2)),
                "note": "Upstream strict ties and per-batch UID grouping, same full test rows; single-card batches differ from original 8-rank batches"}


def evaluate_predictions(uid, label, score):
    if not np.all((label == 0) | (label == 1)):
        raise ValueError("Nonbinary labels")
    result = grouped_auc(uid, label, score)
    probability = np.clip(score.astype(np.float64), 1e-15, 1 - 1e-15)
    result.update({"auc": exact_auc(label, score), "logloss": float(-np.mean(label * np.log(probability) + (1 - label) * np.log1p(-probability))),
                   "positives": int(label.sum()), "negatives": int(len(label) - label.sum()), "tie_weight": 0.5})
    return result
