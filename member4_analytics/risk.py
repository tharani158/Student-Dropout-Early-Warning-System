"""Risk bands and validation-only cutoff selection."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve


def band(probability: float, policy: dict) -> str:
    if probability < policy["low_risk_max_exclusive"]:
        return "Low Risk"
    if probability < policy["medium_risk_max_exclusive"]:
        return "Medium Risk"
    return "High Risk"


def select_policy(target, probabilities) -> dict:
    precision, recall, thresholds = precision_recall_curve(target, probabilities)
    candidates = np.flatnonzero((thresholds > 0) & (thresholds < 1))
    if len(candidates) < 2:
        raise ValueError("Validation scores do not support two distinct risk boundaries.")
    precision, recall = precision[:-1], recall[:-1]
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    f_half = 1.25 * precision * recall / np.maximum(.25 * precision + recall, 1e-12)
    # For each upper cutoff, pair it with the best lower cutoff seen so far.
    best_lower = candidates[0]
    lower, upper = best_lower, candidates[1]
    best_score = -1
    for index in candidates[1:]:
        score = f2[best_lower] + f_half[index]
        if score > best_score:
            lower, upper, best_score = best_lower, index, score
        if f2[index] > f2[best_lower]:
            best_lower = index
    return {
        "low_risk_max_exclusive": float(thresholds[lower]),
        "medium_risk_max_exclusive": float(thresholds[upper]),
        "validation_records": int(len(target)),
        "method": "Maximize validation F2 at the lower cutoff plus F0.5 at the upper cutoff, with ordered cutoffs.",
        "lower_cutoff": {"precision": float(precision[lower]), "recall": float(recall[lower])},
        "upper_cutoff": {"precision": float(precision[upper]), "recall": float(recall[upper])},
    }
