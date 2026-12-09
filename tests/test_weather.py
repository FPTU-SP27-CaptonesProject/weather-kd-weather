import numpy as np
import pytest
import torch

from wkd_weather.calib import (apply_calibration, auroc, average_precision, calibrate, choose_thresholds,
                               multilabel_metrics, weather_validation_report)
from wkd_weather.data import targets_and_mask
from wkd_weather.model import build_encoder, masked_bce

LABELS = ["benign", "rain", "fog", "snow"]


def test_hard_multihot_targets_and_unknown_mask():
    t, m = targets_and_mask([{"weather_multihot": [0, 1, 1, 0]}, {"weather_multihot": [1, 0, 0, 0]},
                             {"weather_multihot": [-1, -1, -1, -1]}])
    assert t.tolist() == [[0, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0]]
    assert m.tolist() == [[1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0]]
    # with a full mask the loss is plain BCEWithLogits
    logits = torch.tensor([[2.0, -1.0, 0.5, 3.0]])
    y = torch.tensor(t[:1])
    ref = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    assert float(masked_bce(logits, y, torch.tensor(m[:1]))) == pytest.approx(float(ref))


def test_calibration_and_thresholds_on_separable_data():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (400, 4)).astype(np.float32)
    z = (y * 4 - 2) + rng.normal(0, 1, y.shape)
    m = np.ones_like(y)
    cal = calibrate(z, y, m, LABELS)
    p = apply_calibration(z, cal, LABELS)
    thr = choose_thresholds(p, y, m, LABELS)
    met = multilabel_metrics(p, y, m, LABELS, thr)
    assert met["macro_f1"] > 0.9 and met["mAP"] > 0.9 and met["n_fully_known"] == 400


def test_average_precision_and_auroc():
    assert average_precision(np.array([1, 0, 1.0]), np.array([0.9, 0.8, 0.7])) == pytest.approx((1 + 2 / 3) / 2)
    assert auroc(np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.2, 0.1])) == 1.0
    assert auroc(np.array([1, 0]), np.array([0.5, 0.5])) == 0.5
    assert np.isnan(auroc(np.array([1, 1]), np.array([0.2, 0.3])))


def test_validation_report_has_plan_sections():
    conds = ["benign", "rain", "fog", "snow", "rain+fog", "snow+fog"] * 20
    mh = {"benign": [1, 0, 0, 0], "rain": [0, 1, 0, 0], "fog": [0, 0, 1, 0], "snow": [0, 0, 0, 1],
          "rain+fog": [0, 1, 1, 0], "snow+fog": [0, 0, 1, 1]}
    y = np.asarray([mh[c] for c in conds], np.float32)
    p = np.clip(y * 0.8 + 0.1, 0, 1)
    rep = weather_validation_report(p, y, np.ones_like(y), LABELS, {n: 0.5 for n in LABELS}, conds)
    assert set(rep["per_label"]["fog"]) >= {"precision", "recall", "f1", "ap", "auroc", "ece", "brier"}
    assert rep["single_condition_confusion_argmax"]["rain"] == {"benign": 0, "rain": 20, "fog": 0, "snow": 0}
    assert rep["mixed_weather"]["rain+fog"] == {"n": 20, "exact_match": 1.0, "subset_accuracy": 1.0,
                                                "both_label_recall": 1.0, "label_recall": {"rain": 1.0, "fog": 1.0}}
    assert rep["mixed_weather"]["snow+fog"]["exact_match"] == 1.0


def test_weathernet_outputs_four_logits():
    m = build_encoder("mobilenet_v3_small", 4, pretrained=False).eval()
    assert m(torch.zeros(2, 3, 96, 160)).shape == (2, 4)


# ------------------------------------------------------------------ protocol v4 policy
def test_teacher_branch_sources_rejected_under_strict_isolation():
    from wkd_weather.pipeline import PolicyError, check_no_undefined, check_source_isolation

    ok = {"weather_multilabel_train": [
        {"sample_id": "bdd_b1", "source_image_id": "bdd_b1", "role_branch": "student", "weather": "clear",
         "weather_protocol": "benign"},
        {"sample_id": "bdd_r1_rain_fog_light_v300", "source_image_id": "bdd_r1", "role_branch": "student",
         "weather": "rain+fog_synthetic", "weather_protocol": "rain+fog"}]}
    check_source_isolation({"bdd_t1"}, ok)
    check_no_undefined(ok)
    leaked = {"weather_multilabel_train": ok["weather_multilabel_train"] + [
        {"sample_id": "bdd_t1_fog_dense_v80", "source_image_id": "bdd_t1", "role_branch": "teacher",
         "weather": "fog_synthetic", "weather_protocol": "fog"}]}
    with pytest.raises(PolicyError, match="teacher"):
        check_source_isolation({"bdd_t1"}, leaked)
    with pytest.raises(PolicyError, match="undefined"):
        check_no_undefined({"weather_multilabel_val": [{"sample_id": "u", "weather": "undefined",
                                                        "weather_protocol": "undefined"}]})


def test_ood_manifest_refused_by_config():
    import copy
    from pathlib import Path

    from wkd_data.config import load_yaml
    from wkd_weather.pipeline import PolicyError, validate_weather_config

    cfg = load_yaml(Path(__file__).resolve().parents[1] / "configs" / "weather-v4.yaml")
    validate_weather_config(cfg)
    assert cfg["data"]["repo_id"].endswith("-processed") and cfg["data"]["release_path"] == "releases/data-v4"
    assert cfg["manifests"] == {"train": "weather_multilabel_train", "val": "weather_multilabel_val"}
    for key, val in (("evaluate.test", ["bdd_test", "undefined_weather_ood_test"]),
                     ("manifests.val", "undefined_weather_ood_test"), ("manifests.train", "bdd_test")):
        bad = copy.deepcopy(cfg)
        a, b = key.split(".")
        bad[a][b] = val
        with pytest.raises(PolicyError):
            validate_weather_config(bad)
