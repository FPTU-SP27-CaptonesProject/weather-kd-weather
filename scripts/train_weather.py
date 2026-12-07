"""Train the weather encoder, calibrate on validation, choose thresholds, evaluate and freeze it.

    python scripts/train_weather.py --config configs/weather-v4.yaml
"""
import json
import sys

from wkd_weather.cli import parse
from wkd_weather.pipeline import WeatherContext, calibrate_and_evaluate, train_encoder


def main() -> int:
    cfg = parse(__doc__)
    ctx = WeatherContext(cfg)
    if cfg["dry_run"]:
        print(json.dumps({k: len(ctx.rows(v)) for k, v in cfg["manifests"].items()}))
        return 0
    best = train_encoder(ctx)
    calib = calibrate_and_evaluate(ctx, best)
    print(json.dumps({"thresholds": calib["thresholds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
