"""Method Correction #1 / calibration-v1 (plan WEATHER_KD_MODULE3_CALIBRATION_CORRECTION_V1 section 5):
normalised, regularised per-label Platt scaling, its refusal policy and validation-derived thresholds."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from wkd_data.config import load_yaml
from wkd_weather.calib import (CALIBRATION_METHOD, DEFAULT_CALIBRATION, FITTED, CalibrationError, apply_calibration,
                               calibrate, calibration_params, choose_thresholds, fit_platt_logits, invalid_labels)

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["benign", "rain", "fog", "snow"]
EPS = DEFAULT_CALIBRATION["probability_epsilon"]


def _old_fit(z, y, iters=100, l2=1e-3):
    """The pre-correction fitter (summed loss, raw logits, fixed tiny penalty), kept to reproduce the failure."""
    X = np.stack([z, np.ones_like(z)], 1).astype(np.float64)
    w = np.array([1.0, 0.0])
    with np.errstate(over="ignore"):
        for _ in range(iters):
            p = 1.0 / (1.0 + np.exp(-(X @ w)))
            g = X.T @ (p - y) + l2 * w
            H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(2)
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
    return w


def _near_separable(n=512, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(np.float64)
    # separable classes in a narrow, offset logit band (as the pilot's benign/rain/snow heads produced)
    return np.where(y > 0, 1.0, -1.0) + rng.normal(0, 0.3, n) + 4.0, y


# ------------------------------------------------------------------ 1. near-separable (the pilot-512-e10 failure)
def test_near_separable_validation_stays_finite_and_soft():
    z, y = _near_separable()
    assert np.abs(_old_fit(z, y)).max() > 1e5                  # the old fitter explodes on these logits

    c = fit_platt_logits(z, y)
    assert c["status"] == FITTED, c["reason"]
    assert np.isfinite([c["a"], c["b"]]).all()
    assert max(abs(c["a"]), abs(c["b"])) <= DEFAULT_CALIBRATION["max_abs_coefficient"]
    assert c["objective_final"] < c["objective_init"] and c["iterations"] <= DEFAULT_CALIBRATION["max_iter"]
    p = apply_calibration(z[:, None], {"x": c}, ["x"], EPS, dtype=np.float64)[:, 0]
    assert np.isfinite(p).all() and p.min() >= EPS and p.max() <= 1 - EPS
    assert ((p > 0.01) & (p < 0.99)).any() or (p.max() < 1 - EPS and p.min() > EPS)   # not hard 0/1 output
    assert c["clipped_low"] < len(z) and c["clipped_high"] < len(z)


# ------------------------------------------------------------------ 2. ordinary miscalibrated logits
def test_ordinary_fit_keeps_ranking_and_improves_log_loss():
    rng = np.random.default_rng(1)
    true = rng.normal(0, 1.5, 2000)
    y = (rng.random(2000) < 1 / (1 + np.exp(-true))).astype(np.float64)
    raw = 3.0 * true + 1.0                                     # over-confident and biased
    c = fit_platt_logits(raw, y)
    assert c["status"] == FITTED and c["a"] > 0                # positive slope -> ranking preserved
    p = apply_calibration(raw[:, None], {"x": c}, ["x"], EPS, dtype=np.float64)[:, 0]
    assert (np.argsort(p, kind="stable") == np.argsort(raw, kind="stable")).all()
    assert c["nll_calibrated"] < c["nll_raw"]
    # already calibrated logits are not made materially worse
    c2 = fit_platt_logits(true, y)
    assert c2["nll_calibrated"] <= c2["nll_raw"] + 0.01


# ------------------------------------------------------------------ 3. degenerate labels: visible, refused
@pytest.mark.parametrize("z,y,reason", [
    (np.linspace(-1, 1, 50), np.ones(50), "no known negative"),
    (np.linspace(-1, 1, 50), np.zeros(50), "no known positive"),
    (np.linspace(-1, 1, 6), np.array([0, 1, 0, 1, 0, 1.0]), "min_known_rows"),
    (np.full(50, 0.3), np.arange(50) % 2, "zero variance"),
    (np.array([np.nan] + [0.0] * 49), np.arange(50) % 2, "non-finite"),
])
def test_degenerate_labels_are_not_fitted_and_cannot_be_applied(z, y, reason):
    c = fit_platt_logits(z, y.astype(np.float64))
    assert c["status"] != FITTED and reason in c["reason"]
    with pytest.raises(CalibrationError, match="x"):
        apply_calibration(z[:, None], {"x": c}, ["x"])
    assert "x" in invalid_labels({"x": c})


def test_coefficient_safeguard_and_config_are_explicit():
    z, y = _near_separable()
    c = fit_platt_logits(z, y, {"max_abs_coefficient": 0.5})
    assert c["status"] == "failed" and "max_abs_coefficient" in c["reason"]
    cfg = load_yaml(ROOT / "configs" / "weather-v4.yaml")
    assert calibration_params(cfg) == {**DEFAULT_CALIBRATION, "method": CALIBRATION_METHOD}
    pilot = load_yaml(ROOT / "configs" / "weather-pilot.yaml")
    assert pilot["calibration"] == cfg["calibration"]           # the pilot exercises the final method
    with pytest.raises(CalibrationError, match="method"):
        calibration_params({"calibration": {**cfg["calibration"], "method": "per_label_platt_on_logits"}})
    with pytest.raises(CalibrationError, match="missing"):
        calibration_params({"calibration": {"method": CALIBRATION_METHOD}})


# ------------------------------------------------------------------ 4. JSON round trip
def test_calibration_json_round_trip_is_exact():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, (300, 4)).astype(np.float32)
    z = ((y * 4 - 2) * rng.uniform(0.5, 3, 4) + rng.normal(0, 1, y.shape)).astype(np.float32)
    m = np.ones_like(y)
    cal = calibrate(z, y, m, LABELS)
    assert not invalid_labels(cal)
    back = json.loads(json.dumps(cal))
    np.testing.assert_array_equal(apply_calibration(z, cal, LABELS, EPS), apply_calibration(z, back, LABELS, EPS))
    for k, name in enumerate(LABELS):
        assert {"a", "b", "mean", "std", "n", "status", "iterations", "objective_init", "objective_final",
                "n_finite", "clipped_low", "clipped_high"} <= set(back[name])
        assert back[name]["mean"] == pytest.approx(float(np.float64(z[:, k]).mean()))


# ------------------------------------------------------------------ 5. thresholds from validation scores
def test_thresholds_come_from_validation_scores_not_a_grid():
    p = np.array([[0.11], [0.231], [0.377], [0.81], [0.93]])
    y = np.array([[0], [0], [1], [1], [1.0]])
    details = {}
    thr = choose_thresholds(p, y, np.ones_like(y), ["x"], details)
    assert thr["x"] == pytest.approx((0.231 + 0.377) / 2)
    assert round(thr["x"], 2) != thr["x"]                       # not on the old 0.05..0.95 grid
    assert details["x"]["f1"] == 1.0 and details["x"]["extreme"] is False
    # an extreme threshold is kept, with a warning, not a failure
    thr = choose_thresholds(p, np.ones_like(y), np.ones_like(y), ["x"], details)
    assert thr["x"] == pytest.approx(0.11) and details["x"]["extreme"] is True


# ------------------------------------------------------------------ pipeline: refusal + cache round trip
@pytest.fixture(scope="module")
def mirror(tmp_path_factory):
    from wkd_data.fixtures import build_fixture_release

    d = tmp_path_factory.mktemp("fixture") / "processed_mirror"
    build_fixture_release(d)
    return d


def _cfg(mirror, out):
    from wkd_data.config import deep_merge

    cfg = load_yaml(ROOT / "configs" / "weather-smoke.yaml")
    return deep_merge(cfg, {
        "dry_run": False, "data": {"local_dir": str(mirror)}, "output": {"path": str(out)},
        "model": {"image_hw": [64, 96]}, "train": {"epochs": 1, "batch_size": 8}})


def test_invalid_calibration_stops_before_any_artifact(mirror, tmp_path):
    """The fixture's validation split has no snow: a real (non-smoke) run must stop, writing only diagnostics."""
    from wkd_weather.pipeline import WeatherContext, calibrate_and_evaluate, train_encoder

    ctx = WeatherContext(_cfg(mirror, tmp_path / "run"))
    best = train_encoder(ctx)
    ctx.smoke = False                                          # behave as a real run
    with pytest.raises(CalibrationError, match="snow"):
        calibrate_and_evaluate(ctx, best)
    rejected = json.loads((ctx.out / "weather_calibration.rejected.json").read_text())
    assert rejected["valid"] is False and "snow" in rejected["invalid_labels"]
    assert rejected["platt"]["snow"]["status"] == "not_fitted"
    assert not (ctx.artifact / "weather_encoder.pt").exists()
    assert not (ctx.artifact / "weather_calibration.json").exists()


def test_cached_probabilities_match_the_stored_calibration(mirror, tmp_path):
    from wkd_data.caches import load_weather_cache
    from wkd_weather.pipeline import (WeatherContext, cache_probabilities, calibrate_and_evaluate,
                                      require_valid_calibration, train_encoder)

    ctx = WeatherContext(_cfg(mirror, tmp_path / "smoke"))
    calibrate_and_evaluate(ctx, train_encoder(ctx))
    cal = json.loads((ctx.artifact / "weather_calibration.json").read_text())
    assert cal["method"] == CALIBRATION_METHOD and cal["params"]["l2"] == 0.01
    assert cal["valid"] is False and cal["smoke"] is True       # smoke fixture lacks snow: allowed, recorded
    assert "raw_sigmoid" in cal["platt"]["snow"]["applied"]
    root = cache_probabilities(ctx)
    for name in ctx.cfg["cache"]["manifests"]:
        c = load_weather_cache(root / f"{name}.npz")
        direct = apply_calibration(c["logits"], cal["platt"], LABELS, cal["params"]["probability_epsilon"],
                                   allow_unfitted=True)
        np.testing.assert_allclose(c["probs"], direct, rtol=0, atol=1e-7)
    real = copy.copy(ctx)
    real.smoke = False
    with pytest.raises(CalibrationError, match="not valid"):
        require_valid_calibration(real, cal)                    # never cached / released outside smoke
    with pytest.raises(CalibrationError, match="re-run"):
        require_valid_calibration(ctx, {**cal, "method": "per_label_platt_on_logits"})


def _informative_logits(ctx):
    """Replace the fixture encoder's (near-constant) logits by logits that follow the labels, so the real
    calibration code fits every label (the tiny untrained fixture model cannot)."""
    from wkd_weather.data import targets_and_mask

    def logits(model, rows):
        t, _ = targets_and_mask(rows)
        rng = np.random.default_rng(len(rows))
        return (3.0 * (2 * t - 1) + rng.normal(0, 1.5, t.shape)).astype(np.float32)

    ctx.logits = logits
    return ctx


def test_rejected_calibration_blocks_the_stale_artifact_of_an_earlier_run(mirror, tmp_path):
    """Regression: a rejected calibration in an output folder that already holds a VALID artifact must not let
    that older artifact be cached / released (it is not deleted either)."""
    from wkd_data.config import deep_merge
    from wkd_weather.pipeline import (REJECTED_CALIBRATION, WeatherContext, cache_probabilities,
                                      calibrate_and_evaluate, train_encoder, write_weather_release)

    out = tmp_path / "run"
    # 1. a valid artifact + calibration (every label fitted; the fixture's train split has all four labels)
    good_cfg = deep_merge(_cfg(mirror, out), {"manifests": {"val": "weather_multilabel_train"}})
    good = _informative_logits(WeatherContext(good_cfg))
    best = train_encoder(good)
    cal = calibrate_and_evaluate(good, best)
    assert cal["valid"] is True and not cal["invalid_labels"]
    cache_probabilities(good)
    write_weather_release(good)
    old = {f: (good.artifact / f).read_bytes() for f in ("weather_encoder.pt", "weather_calibration.json",
                                                           "release.json")}

    # 2. a later, invalid calibration in the SAME output folder (fixture validation split has no snow)
    bad = WeatherContext(_cfg(mirror, out))
    bad.smoke = False
    with pytest.raises(CalibrationError, match="rejected"):
        calibrate_and_evaluate(bad, best)
    rejected = out / REJECTED_CALIBRATION
    assert rejected.exists() and not (good.artifact / REJECTED_CALIBRATION).exists()   # next to, not in, artifact/

    # 3. + 4. the older (valid) artifact is refused for caching and release, naming the diagnostics file
    for step in (cache_probabilities, write_weather_release):
        with pytest.raises(CalibrationError, match="REJECTED") as e:
            step(good)
        assert str(rejected) in str(e.value) and "new, clean output folder" in str(e.value)

    # 5. nothing of the earlier artifact was deleted or changed
    assert {f: (good.artifact / f).read_bytes() for f in old} == old

    # only a calibration that succeeds clears the rejection
    calibrate_and_evaluate(good, best)
    assert not rejected.exists()
    cache_probabilities(good)
    assert write_weather_release(good)["is_pilot"] is False
