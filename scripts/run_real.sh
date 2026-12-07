#!/usr/bin/env bash
# Real run of Module 3 (Member 3): handoff-data-v4.yaml -> WeatherNet + probability caches -> handoff-weather-v4.yaml.
# Independent of the teachers: start as soon as the data handoff exists.
#
#   ./scripts/run_real.sh --input-lock /workspace/handoffs/handoff-data-v4.yaml [--profile rtx-4090] [--resume | --new-run] [--dry-run]
#
# Transaction: preflight -> train (+ calibration, thresholds, validation report; resumable per epoch) -> cache
# probabilities -> upload -> publish handoff.
WKD_MODULE=weather-kd-weather
source "$(dirname "$0")/vast_common.sh"
parse_common "$@"
[[ ${#INPUT_LOCKS[@]} -ge 1 ]] || die "--input-lock handoff-data-v4.yaml is required"
CONFIG="${WKD_CONFIG:-configs/weather-v4.yaml}"
OUT="$WKD_ROOT/out/$(lock_id)"
mapfile -t A < <(common_py_args)
A+=(--output-path "$OUT")
RES=(); [[ $RESUME -eq 1 ]] && RES=(--set train.resume=true)

if [[ $DRY_RUN -eq 1 ]]; then
  (cd "$REPO_DIR" && PY -m wkd_data.preflight --module weather --config "$CONFIG" "${A[@]}") || true
  (cd "$REPO_DIR" && PY scripts/train_weather.py --config "$CONFIG" "${A[@]}" --dry-run)
  exit 0
fi

txn_start "./scripts/run_real.sh $*"
step preflight PY -m wkd_data.preflight --module weather --config "$CONFIG" "${A[@]}"
step train     PY scripts/train_weather.py               --config "$CONFIG" "${A[@]}" ${RES[@]+"${RES[@]}"}
step cache     PY scripts/cache_weather_probabilities.py --config "$CONFIG" "${A[@]}"
step upload    PY scripts/upload_artifacts.py            --config "$CONFIG" "${A[@]}"
step handoff   PY scripts/publish_handoff.py             --config "$CONFIG" "${A[@]}" --out "$OUT/handoff-weather-v4.yaml"
copy_handoff "$OUT/handoff-weather-v4.yaml"
txn_success
