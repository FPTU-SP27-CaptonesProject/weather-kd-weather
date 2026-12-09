#!/usr/bin/env bash
# Status of weather-kd-weather on this volume: every run (input-lock hashes, last step, git commit), the exact resume
# command of unfinished runs, published handoffs and output directories.
#
#   ./scripts/status.sh
WKD_MODULE=weather-kd-weather
source "$(dirname "$0")/vast_common.sh"
echo "== runs ($WKD_RUNS_DIR)"
PY -m wkd_data.runlog status --runs-dir "$WKD_RUNS_DIR" --module "$WKD_MODULE"
echo "== handoffs ($WKD_HANDOFF_DIR)"
if compgen -G "$WKD_HANDOFF_DIR/*.yaml" >/dev/null; then
  for f in "$WKD_HANDOFF_DIR"/*.yaml; do PY -m wkd_data.handoff show --input "$f" | tr -d '\n' | cut -c1-220; echo; done
else
  echo "  none"
fi
echo "== outputs ($WKD_ROOT/out, one directory per input-lock set)"
if compgen -G "$WKD_ROOT/out/*" >/dev/null; then du -sh "$WKD_ROOT"/out/* 2>/dev/null | sed 's/^/  /'; else echo "  none"; fi
echo "== WeatherNet checkpoints (resume.pt = last completed epoch)"
ls -l "$WKD_ROOT"/out/*/checkpoints/ 2>/dev/null | sed 's/^/  /' || echo "  none"
echo "== pilots (local only, never handed off): runs + work/weather-pilot*/"
PY -m wkd_data.runlog status --runs-dir "$WKD_RUNS_DIR" --module weather-kd-weather-pilot | sed 's/^/  /'
for d in "$REPO_DIR"/work/weather-pilot*/; do
  [[ -d "$d" ]] || continue
  n=$( [[ -f "$d/epoch_metrics.jsonl" ]] && wc -l < "$d/epoch_metrics.jsonl" || echo 0 )
  r=$( [[ -f "$d/pilot_report.json" ]] && PY -c 'import json,sys; print("PASSED" if json.load(open(sys.argv[1]))["passed"] else "FAILED")' "$d/pilot_report.json" || echo "no report" )
  echo "  $d  epochs_logged=$n  $r"
done
