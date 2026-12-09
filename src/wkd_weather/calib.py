"""Per-label probability calibration, thresholds and multi-label metrics (validation-only fitting)."""
from __future__ import annotations

import logging
import math

import numpy as np

LOG = logging.getLogger("wkd.weather.calib")


def _sigmoid(z):
    z = np.asarray(z, np.float64)
    return np.exp(-np.logaddexp(0.0, -z))          # stable for large |z| (no overflow warning)


# ------------------------------------------------------------------ calibration (Method Correction #1, calibration-v1)
CALIBRATION_METHOD = "platt_per_label_normalized_v2"
CALIBRATION_KEYS = ("l2", "max_iter", "tolerance", "logit_std_epsilon", "probability_epsilon",
                    "max_abs_coefficient", "min_known_rows")
# Same values as configs/weather-v4.yaml `calibration:`; used only when the functions are called directly (unit tests).
# The pipeline reads them from the config (calibration_params), so they are part of the config fingerprint.
DEFAULT_CALIBRATION = {"method": CALIBRATION_METHOD, "l2": 0.01, "max_iter": 100, "tolerance": 1.0e-8,
                       "logit_std_epsilon": 1.0e-6, "probability_epsilon": 1.0e-6, "max_abs_coefficient": 50.0,
                       "min_known_rows": 10}
FITTED = "fitted"
NOT_FITTED = "not_fitted"      # degenerate label (no positive / no negative / too few rows / ~zero variance)
FAILED = "failed"              # the optimiser or a safeguard refused the fit


class CalibrationError(RuntimeError):
    """A label could not be calibrated validly: the pipeline stops before writing a usable artifact."""


def calibration_params(cfg: dict) -> dict:
    """The `calibration:` block of a config, complete and of the supported method (no silent default)."""
    c = dict(cfg.get("calibration") or {})
    if c.get("method") != CALIBRATION_METHOD:
        raise CalibrationError(f"config calibration.method must be {CALIBRATION_METHOD!r} (got {c.get('method')!r})")
    missing = [k for k in CALIBRATION_KEYS if k not in c]
    if missing:
        raise CalibrationError(f"config calibration is missing {missing} (see configs/weather-v4.yaml)")
    out = {"method": CALIBRATION_METHOD, **{k: float(c[k]) for k in CALIBRATION_KEYS}}
    out["max_iter"], out["min_known_rows"] = int(c["max_iter"]), int(c["min_known_rows"])
    if out["l2"] <= 0:
        raise CalibrationError("calibration.l2 must be > 0 (it keeps a separable validation set finite)")
    return out


def _objective(w, X, y, l2):
    """mean BCEWithLogits(X @ w, y) + l2/2 * |w|^2 (a and b both penalised), float64, overflow-free."""
    s = X @ w
    return float(np.mean(np.logaddexp(0.0, s) - y * s) + 0.5 * l2 * (w @ w))


def _newton(X, y, l2, max_iter, tol):
    """Damped Newton (backtracking line search) on the strictly convex penalised mean log-loss."""
    w = np.array([1.0, 0.0])
    f0 = f = _objective(w, X, y, l2)
    n = len(y)
    for it in range(1, max_iter + 1):
        p = _sigmoid(X @ w)
        g = X.T @ (p - y) / n + l2 * w
        H = (X * (p * (1.0 - p))[:, None]).T @ X / n + l2 * np.eye(2)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return w, f0, f, it, "singular Newton system"
        if not np.all(np.isfinite(step)):
            return w, f0, f, it, "non-finite Newton step"
        if np.abs(step).max() < tol or float(g @ step) < tol * tol:
            return w, f0, f, it, None
        t = 1.0
        while True:
            w_new = w - t * step
            f_new = _objective(w_new, X, y, l2)
            if math.isfinite(f_new) and f_new <= f - 1e-4 * t * float(g @ step):
                break
            t *= 0.5
            if t < 1e-10:
                return w, f0, f, it, "objective did not decrease (line search failed)"
        converged = f - f_new < tol and np.abs(t * step).max() < math.sqrt(tol)
        w, f = w_new, f_new
        if converged:
            return w, f0, f, it, None
    return w, f0, f, max_iter, f"did not converge in max_iter={max_iter} iterations"


def _degenerate(n, n_pos, n_neg, std, params):
    if n_pos == 0:
        return "no known positive validation example"
    if n_neg == 0:
        return "no known negative validation example"
    if n < params["min_known_rows"]:
        return f"only {n} known validation rows (< min_known_rows={params['min_known_rows']})"
    if not math.isfinite(std) or std < params["logit_std_epsilon"]:
        return f"validation logits have ~zero variance (std={std:.3g} < logit_std_epsilon)"
    return None


def fit_platt_logits(z: np.ndarray, y: np.ndarray, params: dict | None = None) -> dict:
    """One label: p = clip(sigmoid(a * (z - mean) / max(std, eps) + b), eps_p, 1 - eps_p), fitted on the known
    validation rows only.  Returns the mapping AND its diagnostics; ``status`` is ``fitted`` only when every
    safeguard passed (finite, |a|,|b| <= max_abs_coefficient, not all clipped to one endpoint)."""
    params = {**DEFAULT_CALIBRATION, **(params or {})}
    z = np.asarray(z, np.float64)
    y = (np.asarray(y, np.float64) > 0.5).astype(np.float64)
    n, n_pos = int(len(z)), int(y.sum())
    finite_in = bool(np.all(np.isfinite(z)))
    mean = float(z.mean()) if n and finite_in else float("nan")
    std = float(z.std()) if n and finite_in else float("nan")
    out = {"status": NOT_FITTED, "reason": None, "a": None, "b": None, "mean": mean, "std": std, "n": n,
           "n_pos": n_pos, "n_neg": n - n_pos, "iterations": 0, "objective_init": None, "objective_final": None,
           "nll_raw": None, "nll_calibrated": None, "n_finite": 0, "clipped_low": 0, "clipped_high": 0}
    if not finite_in:
        out.update(status=FAILED, reason="non-finite validation logits")
        return out
    reason = _degenerate(n, n_pos, n - n_pos, std, params)
    if reason:
        out["reason"] = reason
        return out
    zn = (z - mean) / max(std, params["logit_std_epsilon"])
    X = np.stack([zn, np.ones_like(zn)], 1)
    w, f0, f1, iters, err = _newton(X, y, params["l2"], params["max_iter"], params["tolerance"])
    a, b = float(w[0]), float(w[1])
    out.update(a=a, b=b, iterations=int(iters), objective_init=f0, objective_final=f1,
               nll_raw=float(np.mean(np.logaddexp(0.0, z) - y * z)))
    if err is None and not (math.isfinite(a) and math.isfinite(b)):
        err = "non-finite coefficient"
    if err is None and max(abs(a), abs(b)) > params["max_abs_coefficient"]:
        err = (f"|a|={abs(a):.4g} or |b|={abs(b):.4g} above max_abs_coefficient={params['max_abs_coefficient']} "
               "after normalised fitting")
    if err is None:
        p = _platt(z, out, params["probability_epsilon"])
        eps = params["probability_epsilon"]
        out.update(n_finite=int(np.isfinite(p).sum()), clipped_low=int((p <= eps).sum()),
                   clipped_high=int((p >= 1.0 - eps).sum()),
                   nll_calibrated=float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))))
        if out["n_finite"] != n:
            err = "non-finite calibrated probability"
        elif out["clipped_low"] == n or out["clipped_high"] == n:
            err = "every known validation probability is clipped to one endpoint"
    out.update(status=FAILED if err else FITTED, reason=err)
    return out


def apply_platt(z: np.ndarray, c: dict, probability_epsilon: float) -> np.ndarray:
    """The stored mapping of one label (float64); refuses a label that is not ``fitted``."""
    if c.get("status") != FITTED:
        raise CalibrationError(f"label calibration is {c.get('status')!r} ({c.get('reason')}), not fitted")
    return _platt(z, c, probability_epsilon)


def _platt(z, c, probability_epsilon):
    zn = (np.asarray(z, np.float64) - c["mean"]) / c["std"]          # std >= logit_std_epsilon once past _degenerate
    return np.clip(_sigmoid(c["a"] * zn + c["b"]), probability_epsilon, 1.0 - probability_epsilon)


def calibrate(logits: np.ndarray, targets: np.ndarray, mask: np.ndarray, labels: list[str],
              params: dict | None = None) -> dict:
    """Independent binary Platt mapping per label, fitted only on the given (validation) known labels."""
    params = {**DEFAULT_CALIBRATION, **(params or {})}
    out = {}
    for k, name in enumerate(labels):
        m = mask[:, k] > 0
        out[name] = fit_platt_logits(logits[m, k], targets[m, k], params)
        c = out[name]
        if c["status"] != FITTED:
            LOG.warning("calibration %s: %s (%s)", name, c["status"], c["reason"])
    return out


def invalid_labels(cal: dict) -> dict:
    """{label: reason} of every label whose calibration is not a valid fit (empty = calibration usable)."""
    return {name: f"{c['status']}: {c['reason']}" for name, c in cal.items() if c.get("status") != FITTED}


def apply_calibration(logits: np.ndarray, cal: dict, labels: list[str], probability_epsilon: float | None = None,
                      allow_unfitted: bool = False, dtype=np.float32) -> np.ndarray:
    """Calibrated probabilities from stored mappings (the same function for validation, caches and inference).
    A label that is not ``fitted`` raises, unless ``allow_unfitted`` (smoke fixtures only): then it gets the raw
    sigmoid, explicitly recorded as ``applied: raw_sigmoid`` in weather_calibration.json."""
    eps = DEFAULT_CALIBRATION["probability_epsilon"] if probability_epsilon is None else probability_epsilon
    p = np.zeros(np.shape(logits), dtype=np.float64)
    for k, name in enumerate(labels):
        c = cal[name]
        if c.get("status") == FITTED:
            p[:, k] = apply_platt(logits[:, k], c, eps)
        elif allow_unfitted:
            p[:, k] = np.clip(_sigmoid(logits[:, k]), eps, 1.0 - eps)
        else:
            raise CalibrationError(f"calibration of {name!r} is {c.get('status')!r} ({c.get('reason')})")
    return p.astype(dtype)


def choose_thresholds(probs: np.ndarray, targets: np.ndarray, mask: np.ndarray, labels: list[str],
                      details: dict | None = None) -> dict:
    """Per-label threshold maximising F1 on (validation) known labels.  Candidates come from the calibrated
    validation scores themselves (midpoints between consecutive distinct scores, plus the lowest score =
    "everything positive"), not from a fixed grid.  Ties -> the lowest threshold (higher recall).  A threshold at an
    extreme candidate is kept with a warning (``details[label]['extreme']``)."""
    out = {}
    for k, name in enumerate(labels):
        m = mask[:, k] > 0
        y, p = targets[m, k] > 0.5, np.asarray(probs[m, k], np.float64)
        u = np.unique(p)
        if len(u) == 0:
            out[name] = 0.5
            if details is not None:
                details[name] = {"n_candidates": 0, "f1": None, "extreme": False, "note": "no known rows"}
            continue
        cands = np.concatenate([u[:1], (u[:-1] + u[1:]) / 2.0])
        # F1 of pred = p >= t for every candidate, vectorised
        ps = np.sort(p)
        n_pred = len(p) - np.searchsorted(ps, cands, side="left")
        pos = np.sort(p[y])
        tp = len(pos) - np.searchsorted(pos, cands, side="left")
        f1 = 2.0 * tp / np.maximum(1, n_pred + int(y.sum()))
        i = int(np.argmax(f1 > f1.max() - 1e-12))
        out[name] = float(cands[i])
        extreme = len(cands) > 1 and i in (0, len(cands) - 1)
        if extreme:
            LOG.warning("threshold %s = %.6g is at an extreme validation candidate (kept)", name, cands[i])
        if details is not None:
            details[name] = {"n_candidates": int(len(cands)), "f1": float(f1[i]), "extreme": bool(extreme)}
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
