"""Write the weather release.json and upload encoder, calibration, metrics and probability caches.

    python scripts/upload_artifacts.py --config configs/weather-v4.yaml
"""
import sys

from wkd_data.hub import upload_folder
from wkd_data.utils import write_json
from wkd_weather.cli import parse
from wkd_weather.pipeline import PilotArtifactError, WeatherContext, write_weather_release


def main() -> int:
    cfg = parse(__doc__)
    ctx = WeatherContext(cfg)
    try:
        rel = write_weather_release(ctx)
    except PilotArtifactError as e:
        print(f"REFUSED: {e}")             # "pilot artifacts must not be uploaded (...)"
        return 2
    if rel.get("is_smoke"):
        print("smoke artifacts are not uploaded")
        return 0
    res = upload_folder(ctx.artifact, cfg["output"]["repo_id"], cfg["artifact"]["path_in_repo"], repo_type="model",
                        commit_message=f"weather encoder {cfg['artifact']['version']} (data {ctx.release.manifest_version})",
                        tag=cfg["artifact"].get("tag"), dry_run=cfg["dry_run"])
    write_json(ctx.out / "upload_receipt.json", res)
    print(f"weather encoder uploaded: {res['repo_id']}@{res['revision']} path={res['path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
