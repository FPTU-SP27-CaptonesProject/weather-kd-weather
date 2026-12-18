"""Publish handoff-weather-v4.yaml for the UPLOADED WeatherNet artifact (Member 3 -> Member 4).

    python scripts/publish_handoff.py --config configs/weather-v4.yaml --input-lock /workspace/handoffs/handoff-data-v4.yaml

Re-checks before publishing: the frozen encoder sha256, the validation report, and probability-cache coverage
of every cached manifest (exact image ids, 4 labels [benign, rain, fog, snow]).  Needs the upload receipt of
upload_artifacts.py and a clean git checkout.
"""
import sys
from pathlib import Path

from wkd_data.handoff import handoff_name, HandoffError, publish_handoff
from wkd_data.utils import read_json, sha256_file
from wkd_weather.cli import parse
from wkd_weather.pipeline import PilotArtifactError, WeatherContext, check_probability_coverage, refuse_pilot


def _extra(ap):
    ap.add_argument("--out", help="local path of the handoff (default <output.path>/handoff-weather-v4.yaml)")
    ap.add_argument("--no-upload", action="store_true")


def main() -> int:
    cfg = parse(__doc__, _extra)
    ctx = WeatherContext(cfg)
    try:
        refuse_pilot(ctx, "produce a handoff")
    except PilotArtifactError as e:
        print(f"REFUSED: {e}")             # "pilot artifacts must not produce a handoff (...)"
        return 2
    calib = read_json(ctx.artifact / "weather_calibration.json")
    if sha256_file(ctx.artifact / "weather_encoder.pt") != calib["encoder_sha256"]:
        print("weather_encoder.pt changed after calibration: re-run train_weather.py")
        return 2
    if not (ctx.artifact / "weather_validation_report.json").exists():
        print("weather_validation_report.json missing: re-run train_weather.py")
        return 2
    coverage = check_probability_coverage(ctx)
    receipt = ctx.out / "upload_receipt.json"
    if not receipt.exists():
        print(f"no upload receipt at {receipt}: run upload_artifacts.py first")
        return 2
    mv = ctx.release.manifest_version
    out = Path(cfg["_args"].get("out") or ctx.out / handoff_name("weather", cfg["data"].get("profile", "v4")))
    try:
        h = publish_handoff(
            "weather", ctx.artifact, read_json(receipt), cfg,
            ["release.json", "weather_encoder.pt", "weather_calibration.json", "weather_metrics.csv",
             "weather_validation_report.json", f"weather_probabilities/{mv}/*"],
            out, extra={"weather_labels": ctx.labels, "encoder_sha256": calib["encoder_sha256"],
                        "cache_coverage": coverage, "manifest_version": mv, "smoke": bool(cfg.get("smoke")),
                        "pilot": False},
            upload=not cfg["_args"].get("no_upload"), repo_dir=Path(__file__).resolve().parents[1])
    except HandoffError as e:
        print(f"handoff NOT published: {e}")
        return 2
    print(f"handoff written: {out}  ({h.get('_published_as', 'local only')})")
    print("give this file to the owner of weather-kd-distill (and weather-kd-experiments)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
