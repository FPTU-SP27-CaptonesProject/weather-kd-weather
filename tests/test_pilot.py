"""Module 3 pilot (plan WEATHER_KD_MODULE3_PILOT_METRICS_PLAN section 9): config, deterministic subset, per-epoch
metric files (resume-safe), and the local-only guarantees of upload_artifacts.py / publish_handoff.py."""
import copy
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from wkd_data.config import deep_merge, load_yaml

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["benign", "rain", "fog", "snow"]


# ------------------------------------------------------------------ config
def test_pilot_config_is_local_and_train_val_only():
    cfg = load_yaml(ROOT / "configs" / "weather-pilot.yaml")
    full = load_yaml(ROOT / "configs" / "weather-v4.yaml")
    assert cfg["pilot"] is True and cfg["max_samples_per_manifest"] == 64
    assert cfg["pilot_selection"] == "stratified"
    assert cfg["evaluate"] == {"test": [], "optional_test": []} and cfg["cache"]["manifests"] == []
    assert cfg["output"] == {**full["output"], "path": "work/weather-pilot", "repo_id": None}
    assert cfg["train"]["epochs"] == 3 and cfg["train"]["batch_size"] == 16 and cfg["train"]["workers"] == 2
    # nothing of the final protocol changes: manifests, model (MobileNetV3-Small), labels come from data-v4
    assert cfg["manifests"] == full["manifests"] and cfg["model"] == full["model"]
    assert "pilot" not in full and "max_samples_per_manifest" not in full


def test_pilot_train_values_survive_the_gpu_profile_but_not_an_explicit_set():
    from wkd_weather.cli import apply_pilot_train

    cfg = load_yaml(ROOT / "configs" / "weather-pilot.yaml")
    profile = yaml.safe_load((ROOT / "configs" / "gpu-profiles" / "rtx-4090.yaml").read_text())
    merged = deep_merge(cfg, {k: v for k, v in profile.items() if k not in ("profile", "notes")})
    assert merged["train"]["batch_size"] == 64                         # the profile overrode the pilot ...
    apply_pilot_train(merged, ["train.lr=0.003"])
    assert merged["train"]["batch_size"] == 16 and merged["train"]["workers"] == 2   # ... the pilot wins it back
    merged["train"]["batch_size"] = 32                                  # what resolve_config did for --set
    apply_pilot_train(merged, ["train.batch_size=32"])
    assert merged["train"]["batch_size"] == 32                          # an explicit --set is never undone
    full = load_yaml(ROOT / "configs" / "weather-v4.yaml")
    assert apply_pilot_train(copy.deepcopy(full), []) == full           # no effect outside pilots


# ------------------------------------------------------------------ deterministic subset
def _rows():
    conds = ["benign"] * 30 + ["rain"] * 10 + ["fog"] * 5 + ["snow"] * 5 + ["rain+fog"] * 5 + ["snow+fog"] * 5
    return [{"sample_id": f"s{i}", "weather_protocol": c} for i, c in enumerate(conds)]


def test_limit_rows_is_deterministic_and_stratified_covers_every_group():
    from wkd_weather.pipeline import limit_rows

    rows = _rows()
    assert {r["weather_protocol"] for r in limit_rows(rows, 12, "first")} == {"benign"}   # why stratified
    a, b = limit_rows(rows, 12, "stratified"), limit_rows(copy.deepcopy(rows), 12, "stratified")
    assert [r["sample_id"] for r in a] == [r["sample_id"] for r in b]   # same ids on every run
    assert {r["weather_protocol"] for r in a} == {"benign", "rain", "fog", "snow", "rain+fog", "snow+fog"}
    ids = [int(r["sample_id"][1:]) for r in a]
    assert ids == sorted(ids) and len(a) == 12                          # manifest order kept
    assert limit_rows(rows, None, "stratified") == rows and limit_rows(rows, 999, "stratified") == rows
    with pytest.raises(ValueError):
        limit_rows(rows, 5, "random")


# ------------------------------------------------------------------ training on the data-v4 fixture
@pytest.fixture(scope="session")
def mirror(tmp_path_factory):
    from wkd_data.fixtures import build_fixture_release

    d = tmp_path_factory.mktemp("fixture") / "processed_mirror"
    build_fixture_release(d)
    return d


def _pilot_cfg(mirror, out, **train):
    cfg = load_yaml(ROOT / "configs" / "weather-pilot.yaml")
    return deep_merge(cfg, {
        "smoke": True, "seed": 2027, "dry_run": False, "max_samples_per_manifest": 24,
        "data": {"repo_id": None, "revision": "local", "local_dir": str(mirror)},
        "output": {"path": str(out)}, "model": {"pretrained": False, "image_hw": [64, 96]},
        "train": {"device": "cpu", "epochs": 2, "batch_size": 8, "workers": 0, "amp": False, "warmup_iters": 2,
                  **train}})


def _epochs(out):
    return [json.loads(x)["epoch"] for x in (out / "epoch_metrics.jsonl").read_text().splitlines() if x]


def test_pilot_reads_the_same_rows_on_every_run(mirror, tmp_path):
    from wkd_weather.pipeline import WeatherContext

    c1, c2 = WeatherContext(_pilot_cfg(mirror, tmp_path / "a")), WeatherContext(_pilot_cfg(mirror, tmp_path / "b"))
    for name in ("weather_multilabel_train", "weather_multilabel_val"):
        ids = [r["sample_id"] for r in c1.rows(name)]
        assert ids == [r["sample_id"] for r in c2.rows(name)] and len(ids) <= 24


def test_epoch_metrics_complete_and_not_duplicated_on_resume(mirror, tmp_path, monkeypatch):
    from wkd_data.resume import ResumeMismatchError
    from wkd_weather import pipeline
    from wkd_weather.pipeline import WeatherContext, train_encoder

    out = tmp_path / "pilot"
    real_save = pipeline.save_atomic
    calls = {"n": 0}

    def crash_after_first_epoch(obj, path):
        real_save(obj, path)
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyboardInterrupt("instance stopped")

    monkeypatch.setattr(pipeline, "save_atomic", crash_after_first_epoch)
    with pytest.raises(KeyboardInterrupt):
        train_encoder(WeatherContext(_pilot_cfg(mirror, out)))
    assert _epochs(out) == [0]
    monkeypatch.setattr(pipeline, "save_atomic", real_save)
    train_encoder(WeatherContext(_pilot_cfg(mirror, out, resume=True)))
    assert _epochs(out) == [0, 1]                                        # epoch 0 is not written twice

    rec = json.loads((out / "epoch_metrics.jsonl").read_text().splitlines()[-1])
    assert set(rec["train"]) >= {"loss", "learning_rate", "time_s"}
    assert set(rec["val"]) >= {"mAP", "macro_f1", "exact_match", "subset_accuracy", "ece_mean", "brier_mean",
                               "per_label", "mixed_weather"}
    assert rec["val"]["monitor_threshold"] == 0.5
    assert list(rec["val"]["per_label"]) == LABELS                       # the four labels, in protocol order
    for lab in LABELS:
        assert set(rec["val"]["per_label"][lab]) >= {"ap", "precision", "recall", "f1", "auroc", "ece", "brier"}
    for mixed in rec["val"]["mixed_weather"].values():
        assert {"exact_match", "both_label_recall"} <= set(mixed)
    with open(out / "epoch_metrics.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["epoch", "split", "label", "metric", "value"]
    keys = [(r["epoch"], r["split"], r["label"], r["metric"]) for r in rows]
    assert len(keys) == len(set(keys))                                   # tidy, no duplicated cell
    assert {r["label"] for r in rows if r["split"] == "val"} >= set(LABELS) | {"_all"}
    assert {r["epoch"] for r in rows} == {"0", "1"}
    hist = json.loads((out / "train_history.json").read_text())
    assert hist["pilot"] is True and hist["epoch_metrics"] == ["epoch_metrics.jsonl", "epoch_metrics.csv"]
    assert [h["epoch"] for h in hist["history"]] == [0, 1]
    # a changed hyper-parameter cannot resume this pilot (run_pilot.sh --new-run starts a new folder)
    with pytest.raises(ResumeMismatchError):
        train_encoder(WeatherContext(_pilot_cfg(mirror, out, resume=True, lr=0.123)))


def test_epoch_line_format():
    from wkd_weather.pipeline import epoch_line

    rec = {"epoch": 2, "epochs": 20, "is_best": True, "time_s": 12.34,
           "train": {"loss": 0.5, "learning_rate": 1e-3, "nonfinite_batches": 0},
           "val": {"mAP": 0.7, "macro_f1": 0.6, "ece_mean": 0.05,
                   "per_label": {"fog": {"ap": 0.4, "recall": float("nan")}}}}
    line = epoch_line(rec)
    assert line.startswith("epoch=03/20 loss=0.5000 val_mAP=0.7000 macro_F1=0.6000 fog_AP=0.4000 fog_R=nan ECE=0.0500")
    assert "time=12.3s" in line and line.endswith("*best")


def _script(name, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / name), *args], capture_output=True, text=True,
                          cwd=ROOT)


def test_pilot_artifact_is_marked_and_refused_for_upload_and_handoff(mirror, tmp_path):
    from wkd_weather.pipeline import (PilotArtifactError, WeatherContext, calibrate_and_evaluate, pilot_report,
                                      refuse_pilot, train_encoder, write_pilot_release, write_weather_release)

    out = tmp_path / "pilot"
    cfg = _pilot_cfg(mirror, out)
    ctx = WeatherContext(cfg)
    assert calibrate_and_evaluate(ctx, train_encoder(ctx))["pilot"] is True
    assert write_pilot_release(ctx)["is_pilot"] is True
    rep = json.loads((ctx.artifact / "weather_validation_report.json").read_text())
    assert list(rep["manifests"]) == [cfg["manifests"]["val"]]          # no test manifest evaluated
    assert not (ctx.artifact / "weather_probabilities").exists()         # no caches
    report = pilot_report(ctx)
    assert report["checks"]["epoch_metrics_every_epoch"] and report["checks"]["loss_finite"]
    assert report["checks"]["marked_local_only"]
    assert report["checks"]["calibration_valid"] is False                # fixture validation has no snow
    assert "snow" in report["calibration_invalid_labels"]
    with pytest.raises(PilotArtifactError, match="pilot artifacts must not be uploaded"):
        write_weather_release(ctx)
    with pytest.raises(PilotArtifactError, match="pilot artifacts must not produce a handoff"):
        refuse_pilot(ctx, "produce a handoff")
    no_flag = copy.deepcopy(cfg)
    no_flag.pop("pilot")                                                  # the artifact's own marks still refuse
    with pytest.raises(PilotArtifactError, match="is marked pilot"):
        write_weather_release(WeatherContext(no_flag))

    # the scripts, as a user would call them
    args = ["--config", str(ROOT / "configs" / "weather-pilot.yaml"), "--data-local-dir", str(mirror),
            "--output-path", str(out), "--set", "smoke=true", "--set", "data.repo_id=null",
            "--set", "data.revision=local"]
    for script, msg in (("upload_artifacts.py", "pilot artifacts must not be uploaded"),
                        ("publish_handoff.py", "pilot artifacts must not produce a handoff")):
        r = _script(script, *args)
        assert r.returncode == 2 and msg in r.stdout, (script, r.stdout, r.stderr)
    r = _script("pilot_report.py", *args)
    assert "PILOT" in r.stdout and (out / "pilot_report.json").exists()


def test_full_config_is_not_a_pilot_and_smoke_is_not_uploaded(mirror, tmp_path):
    from wkd_weather.pipeline import (WeatherContext, cache_probabilities, calibrate_and_evaluate, train_encoder,
                                      write_weather_release)

    cfg = _pilot_cfg(mirror, tmp_path / "full")
    for k in ("pilot", "max_samples_per_manifest", "pilot_selection", "pilot_train"):
        cfg.pop(k)
    full = load_yaml(ROOT / "configs" / "weather-v4.yaml")
    cfg["evaluate"], cfg["cache"] = full["evaluate"], full["cache"]
    ctx = WeatherContext(cfg)
    assert not ctx.pilot and ctx.limit is None
    calibrate_and_evaluate(ctx, train_encoder(ctx))
    cache_probabilities(ctx)
    rel = write_weather_release(ctx)                                      # full path: caches + release as before
    assert rel["is_pilot"] is False and rel["is_smoke"] is True
    assert (ctx.out / "epoch_metrics.csv").exists()                       # per-epoch metrics in the full run too
    r = _script("upload_artifacts.py", "--config", str(ROOT / "configs" / "weather-smoke.yaml"),
                "--data-local-dir", str(mirror), "--output-path", str(ctx.out))
    assert r.returncode == 0 and "smoke artifacts are not uploaded" in r.stdout, r.stdout + r.stderr


# ------------------------------------------------------------------ entry points
def _steps(name):
    return "\n".join(ln for ln in (ROOT / "scripts" / name).read_text().splitlines() if ln.startswith("step "))


def test_run_pilot_never_caches_uploads_or_hands_off():
    script = (ROOT / "scripts" / "run_pilot.sh").read_text()
    steps = _steps("run_pilot.sh")
    assert "train_weather.py" in steps and "pilot_report.py" in steps and "weather-pilot.yaml" in script
    for forbidden in ("cache_weather_probabilities.py", "upload_artifacts.py", "publish_handoff.py", "copy_handoff"):
        assert forbidden not in script, forbidden
    assert "WKD_MODULE=weather-kd-weather-pilot" in script               # own transaction namespace


def test_run_real_still_caches_uploads_and_hands_off():
    steps = _steps("run_real.sh")
    for needed in ("train_weather.py", "cache_weather_probabilities.py", "upload_artifacts.py", "publish_handoff.py"):
        assert needed in steps, needed
    assert "weather-pilot" not in (ROOT / "scripts" / "run_real.sh").read_text()


# ------------------------------------------------------------------ data-v6: pilot config + profile-named handoff
def test_v6_pilot_config_is_the_v6_run_with_pilot_rules():
    cfg = load_yaml(ROOT / "configs" / "weather-pilot-v6.yaml")
    full = load_yaml(ROOT / "configs" / "weather-v6.yaml")
    v4_pilot = load_yaml(ROOT / "configs" / "weather-pilot.yaml")
    assert cfg["data"] == full["data"] and cfg["data"]["profile"] == "v6"
    assert cfg["data"]["release_path"] == "releases/data-v6"
    for k in ("manifests", "model", "calibration", "policy", "artifact"):
        assert cfg[k] == full[k], k                                     # nothing of the v6 protocol changes
    for k in ("pilot", "max_samples_per_manifest", "pilot_selection", "train", "pilot_train", "evaluate", "cache"):
        assert cfg[k] == v4_pilot[k], k                                 # same pilot rules as the v4 pilot
    assert cfg["output"] == {**full["output"], "path": "work/weather-pilot-v6", "repo_id": None}


def _profile_of(script, config):
    """Run the exact data-profile one-liner of a script on a config (after `extends:`)."""
    import re

    text = (ROOT / "scripts" / script).read_text()
    code = re.search(r"PY -c '([^']+)' \"\$CONFIG\"", text).group(1)
    r = subprocess.run([sys.executable, "-c", code, config], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_run_real_names_the_handoff_after_the_data_profile():
    text = (ROOT / "scripts" / "run_real.sh").read_text()
    code = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    assert not any("handoff-weather-v4" in ln for ln in code)            # no fixed v4 name outside comments
    assert 'HANDOFF_OUT="handoff-weather-$DATA_PROFILE.yaml"' in text
    assert 'copy_handoff "$OUT/$HANDOFF_OUT"' in text and '--out "$OUT/$HANDOFF_OUT"' in text
    assert 'txn_start "WKD_CONFIG=$CONFIG ./scripts/run_real.sh' in text   # resume keeps the v6 config
    assert _profile_of("run_real.sh", "configs/weather-v4.yaml") == "v4"
    assert _profile_of("run_real.sh", "configs/weather-v6.yaml") == "v6"


def test_run_pilot_v6_uses_its_own_folder_and_keeps_the_config_on_resume():
    text = (ROOT / "scripts" / "run_pilot.sh").read_text()
    assert _profile_of("run_pilot.sh", "configs/weather-pilot.yaml") == "v4"
    assert _profile_of("run_pilot.sh", "configs/weather-pilot-v6.yaml") == "v6"   # through extends: weather-v6.yaml
    assert 'PREFIX="weather-pilot-$DATA_PROFILE"' in text and 'OUT="$REPO_DIR/work/$PREFIX' in text
    assert 'txn_start "WKD_PILOT_CONFIG=$CONFIG ./scripts/run_pilot.sh' in text
