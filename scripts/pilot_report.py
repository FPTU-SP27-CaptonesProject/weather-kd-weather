"""Local report of a WeatherNet pilot: technical pass/fail from train/validation only (no test manifest is read).

    python scripts/pilot_report.py --config configs/weather-pilot.yaml --input-lock /workspace/handoffs/handoff-data-v4.yaml

Writes <output.path>/pilot_report.json and prints the checks.  Exit 0 = technical pass, 1 = a check failed (fix it, then
start a new pilot with run_pilot.sh --new-run (or --name ...)).  A pilot is never a research result and never a handoff.
"""
import json
import sys

from wkd_weather.cli import parse
from wkd_weather.pipeline import WeatherContext, pilot_report


def main() -> int:
    cfg = parse(__doc__)
    ctx = WeatherContext(cfg)
    if not ctx.pilot:
        print("pilot_report.py is for pilot configs (pilot: true) only")
        return 2
    rep = pilot_report(ctx)
    for name, ok in rep["checks"].items():
        print(f"  [{'OK' if ok else 'FAIL'}] {name}")
    if rep["val_labels_without_positives"]:
        print(f"  labels without validation positives: {rep['val_labels_without_positives']} "
              "-> raise max_samples_per_manifest, then a new pilot (run_pilot.sh --new-run or --name <new>)")
    print(json.dumps({k: rep[k] for k in ("passed", "best_epoch", "n_train", "n_val")}))
    print(f"PILOT {'PASSED' if rep['passed'] else 'FAILED'} (local only, not a handoff): {ctx.out}/pilot_report.json")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
