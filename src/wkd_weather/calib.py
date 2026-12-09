"""Per-label probability calibration, thresholds and multi-label metrics (validation-only fitting)."""
from __future__ import annotations

import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_platt_logits(z: np.ndarray, y: np.ndarray, iters: int = 100, l2: float = 1e-3) -> dict:
    """p = sigmoid(a*z + b) on known labels (Newton, L2-regularised)."""
    if len(z) < 10 or y.min() == y.max():
        return {"a": 1.0, "b": 0.0, "n": int(len(z)), "fitted": False}
    X = np.stack([z, np.ones_like(z)], 1).astype(np.float64)
    w = np.array([1.0, 0.0])
    for _ in range(iters):
        p = _sigmoid(X @ w)
        g = X.T @ (p - y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(2)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return {"a": float(w[0]), "b": float(w[1]), "n": int(len(z)), "fitted": True}


def calibrate(logits: np.ndarray, targets: np.ndarray, mask: np.ndarray, labels: list[str]) -> dict:
    out = {}
    for k, name in enumerate(labels):
        m = mask[:, k] > 0
        out[name] = fit_platt_logits(logits[m, k], targets[m, k])
    return out


def apply_calibration(logits: np.ndarray, cal: dict, labels: list[str]) -> np.ndarray:
    p = np.zeros_like(logits, dtype=np.float64)
    for k, name in enumerate(labels):
        c = cal[name]
        p[:, k] = _sigmoid(c["a"] * logits[:, k] + c["b"])
    return p.astype(np.float32)


def choose_thresholds(probs: np.ndarray, targets: np.ndarray, mask: np.ndarray, labels: list[str]) -> dict:
    """Per-label threshold maximising F1 on (validation) known labels."""
    out = {}
    grid = np.linspace(0.05, 0.95, 91)
    for k, name in enumerate(labels):
        m = mask[:, k] > 0
        y, p = targets[m, k] > 0.5, probs[m, k]
        best_t, best_f1 = 0.5, -1.0
        for t in grid:
            pred = p >= t
            tp = (pred & y).sum()
            f1 = 2 * tp / max(1, pred.sum() + y.sum())
            if f1 > best_f1 + 1e-12:
                best_t, best_f1 = float(t), float(f1)
        out[name] = round(best_t, 3)
    return out


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def multilabel_metrics(probs: np.ndarray, targets: np.ndarray, mask: np.ndarray, labels: list[str],
                       thresholds: dict) -> dict:
    per = {}
    for k, name in enumerate(labels):
        m = mask[:, k] > 0
        y, p = targets[m, k] > 0.5, probs[m, k]
        pred = p >= thresholds[name]
        tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) and not np.isnan(rec) else (0.0 if tp + fn else float("nan"))
        per[name] = {"n_known": int(m.sum()), "n_pos": int(y.sum()), "precision": prec, "recall": rec, "f1": f1,
                     "ap": average_precision(y.astype(float), p), "threshold": thresholds[name]}
    full = mask.min(1) > 0
    pred_all = np.stack([probs[:, k] >= thresholds[n] for k, n in enumerate(labels)], 1)
    exact = float((pred_all[full] == (targets[full] > 0.5)).all(1).mean()) if full.any() else float("nan")
    f1s = [v["f1"] for v in per.values() if not np.isnan(v["f1"])]
    aps = [v["ap"] for v in per.values() if not np.isnan(v["ap"])]
    return {"per_label": per, "macro_f1": float(np.mean(f1s)) if f1s else float("nan"),
            "mAP": float(np.mean(aps)) if aps else float("nan"), "exact_match": exact,
            "n_fully_known": int(full.sum()), "n_images": int(len(probs))}


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank-based AUROC (ties averaged); NaN when only one class is present."""
    y = np.asarray(y) > 0.5
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), np.float64)
    sorted_s = np.asarray(s)[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def calibration_metrics(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    """Expected calibration error (equal-width bins) and Brier score of one label."""
    p, y = np.asarray(p, np.float64), (np.asarray(y) > 0.5).astype(np.float64)
    if len(p) == 0:
        return {"ece": float("nan"), "brier": float("nan")}
    idx = np.minimum((p * bins).astype(int), bins - 1)
    ece = sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())
    return {"ece": float(ece), "brier": float(((p - y) ** 2).mean())}


def weather_validation_report(probs: np.ndarray, targets: np.ndarray, mask: np.ndarray, labels: list[str],
                              thresholds: dict, conditions: list[str]) -> dict:
    """Plan 5.2: per-label precision / recall / F1 / AUROC / AP, calibration, single-condition confusion and
    multi-label exact-match / subset accuracy on rain+fog and snow+fog."""
    met = multilabel_metrics(probs, targets, mask, labels, thresholds)
    for k, name in enumerate(labels):
        m = mask[:, k] > 0
        met["per_label"][name]["auroc"] = auroc(targets[m, k], probs[m, k])
        met["per_label"][name].update(calibration_metrics(probs[m, k], targets[m, k]))
    pred = np.stack([probs[:, k] >= thresholds[n] for k, n in enumerate(labels)], 1)
    truth = targets > 0.5
    conds = np.asarray(conditions)
    single = [c for c in labels if c in set(conditions)]
    confusion = {}
    for c in single:
        rows = conds == c
        if rows.any():
            arg = probs[rows].argmax(1)
            confusion[c] = {labels[j]: int((arg == j).sum()) for j in range(len(labels))}
    mixed = {}
    for c in sorted({c for c in conditions if "+" in c}):
        rows = conds == c
        parts = [lab for lab in c.split("+") if lab in labels]
        mixed[c] = {"n": int(rows.sum()),
                    "exact_match": float((pred[rows] == truth[rows]).all(1).mean()),
                    "subset_accuracy": float((pred[rows] >= truth[rows]).all(1).mean()),
                    # both true labels predicted (e.g. rain AND fog), and the recall of each of them
                    "both_label_recall": float(pred[rows][:, [labels.index(x) for x in parts]].all(1).mean()),
                    "label_recall": {x: float(pred[rows][:, labels.index(x)].mean()) for x in parts}}
    met["single_condition_confusion_argmax"] = confusion
    met["mixed_weather"] = mixed
    full = mask.min(1) > 0
    met["subset_accuracy"] = float((pred[full] >= truth[full]).all(1).mean()) if full.any() else float("nan")
    eces = [v["ece"] for v in met["per_label"].values() if not np.isnan(v["ece"])]
    briers = [v["brier"] for v in met["per_label"].values() if not np.isnan(v["brier"])]
    met["ece_mean"] = float(np.mean(eces)) if eces else float("nan")
    met["brier_mean"] = float(np.mean(briers)) if briers else float("nan")
    return met


MONITOR_THRESHOLD = 0.5


def epoch_monitor(logits: np.ndarray, targets: np.ndarray, mask: np.ndarray, labels: list[str],
                  conditions: list[str]) -> dict:
    """Validation metrics of one epoch, for monitoring only: raw sigmoid probabilities and a FIXED 0.5 threshold.
    No Platt calibration and no threshold search happen here (those run once, on best.pt, after training)."""
    probs = 1.0 / (1.0 + np.exp(-np.asarray(logits, np.float64)))
    met = weather_validation_report(probs, targets, mask, labels, {n: MONITOR_THRESHOLD for n in labels}, conditions)
    met.pop("single_condition_confusion_argmax", None)
    met["monitor_threshold"] = MONITOR_THRESHOLD
    return met
