"""Offline smoke test: train 2 epochs on the fixture, calibrate, evaluate, cache, write release.

    python scripts/smoke_test.py --config configs/weather-smoke.yaml
"""
import sys
from pathlib import Path

from wkd_data.caches import load_weather_cache
from wkd_data.fixtures import build_fixture_release
from wkd_weather.cli import parse
from wkd_weather.pipeline import (WeatherContext, cache_probabilities, calibrate_and_evaluate, train_encoder,
                                  write_weather_release)


def main() -> int:
    cfg = parse(__doc__)
    build_fixture_release(Path(cfg["data"]["local_dir"]))
    ctx = WeatherContext(cfg)
    calibrate_and_evaluate(ctx, train_encoder(ctx))
    root = cache_probabilities(ctx)
    write_weather_release(ctx)
    for name in cfg["cache"]["manifests"]:
        c = load_weather_cache(root / f"{name}.npz")
        assert [str(s) for s in c["sample_ids"]] == [r["sample_id"] for r in ctx.rows(name)]
        assert c["probs"].shape[1] == 4 and ((c["probs"] >= 0) & (c["probs"] <= 1)).all()
    import json

    rep = json.loads((ctx.artifact / "weather_validation_report.json").read_text(encoding="utf-8"))
    assert rep["labels"] == ["benign", "rain", "fog", "snow"]
    for k in ("per_label", "single_condition_confusion_argmax", "mixed_weather"):
        assert k in rep["manifests"][cfg["manifests"]["val"]], k
    assert "auroc" in rep["manifests"][cfg["manifests"]["val"]]["per_label"]["fog"]
    print(f"SMOKE OK: {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
