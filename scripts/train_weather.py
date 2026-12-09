"""Train the weather encoder, calibrate on validation, choose thresholds, evaluate and freeze it.

    python scripts/train_weather.py --config configs/weather-v4.yaml
    python scripts/train_weather.py --config configs/weather-pilot.yaml   # pilot: local only, release.json is_pilot

Every epoch appends validation metrics (fixed 0.5 monitor threshold, raw sigmoid) to <output.path>/epoch_metrics.jsonl
and epoch_metrics.csv and prints one line: epoch=03/20 loss=... val_mAP=... macro_F1=... fog_AP=... fog_R=... ECE=...
"""
import json
import sys

from wkd_weather.cli import parse
from wkd_weather.pipeline import WeatherContext, calibrate_and_evaluate, train_encoder, write_pilot_release


def main() -> int:
    cfg = parse(__doc__)
    ctx = WeatherContext(cfg)
    if cfg["dry_run"]:
        print(json.dumps({k: len(ctx.rows(v)) for k, v in cfg["manifests"].items()} | {"pilot": ctx.pilot}))
        return 0
    best = train_encoder(ctx)
    calib = calibrate_and_evaluate(ctx, best)
    if ctx.pilot:
        write_pilot_release(ctx)        # marks the local artifact is_pilot: true before anything else can touch it
        print(f"PILOT (local only): {ctx.out}/epoch_metrics.csv, {ctx.artifact}/weather_validation_report.json")
    print(json.dumps({"thresholds": calib["thresholds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
