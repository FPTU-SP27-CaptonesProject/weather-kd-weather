#!/usr/bin/env bash
# Real run of Module 3 (Member 3): handoff-data-<p>.yaml -> WeatherNet + probability caches -> handoff-weather-<p>.yaml,
# <p> = data.profile of the config (v4 by default; WKD_CONFIG=configs/weather-v6.yaml for protocol v6).
# Independent of the teachers: start as soon as the data handoff exists.
#
#   ./scripts/run_real.sh --input-lock /workspace/handoffs/handoff-data-v4.yaml [--profile rtx-4090] [--resume | --new-run] [--dry-run]
#   WKD_CONFIG=configs/weather-v6.yaml ./scripts/run_real.sh --input-lock configs/input.local.yaml ...
#
# Transaction: preflight -> train (+ calibration, thresholds, validation report; resumable per epoch) -> cache
# probabilities -> upload -> publish handoff.
WKD_MODULE=weather-kd-weather
source "$(dirname "$0")/vast_common.sh"
parse_common "$@"
CONFIG="${WKD_CONFIG:-configs/weather-v4.yaml}"
[[ -f "$REPO_DIR/$CONFIG" ]] || die "config not found: $CONFIG"
# the data profile of the config (after `extends:`) names the handoff: handoff-weather-v4.yaml / handoff-weather-v6.yaml
DATA_PROFILE="$(cd "$REPO_DIR" && PY -c 'import sys; from wkd_data.config import load_yaml; print((load_yaml(sys.argv[1]).get("data") or {}).get("profile") or "v4")' "$CONFIG")" || die "cannot read data.profile of $CONFIG"
[[ ${#INPUT_LOCKS[@]} -ge 1 ]] || die "--input-lock handoff-data-$DATA_PROFILE.yaml is required"
HANDOFF_OUT="handoff-weather-$DATA_PROFILE.yaml"
log "config $CONFIG (data profile $DATA_PROFILE) -> $HANDOFF_OUT"
OUT="$WKD_ROOT/out/$(lock_id)"
mapfile -t A < <(common_py_args)
A+=(--output-path "$OUT")
RES=(); [[ $RESUME -eq 1 ]] && RES=(--set train.resume=true)

if [[ $DRY_RUN -eq 1 ]]; then
  (cd "$REPO_DIR" && PY -m wkd_data.preflight --module weather --config "$CONFIG" "${A[@]}") || true
  (cd "$REPO_DIR" && PY scripts/train_weather.py --config "$CONFIG" "${A[@]}" --dry-run)
  exit 0
fi

# the config is part of the recorded command, so the resume command of status.sh keeps it (v6 stays v6)
txn_start "WKD_CONFIG=$CONFIG ./scripts/run_real.sh $*"
step preflight PY -m wkd_data.preflight --module weather --config "$CONFIG" "${A[@]}"
step train     PY scripts/train_weather.py               --config "$CONFIG" "${A[@]}" ${RES[@]+"${RES[@]}"}
step cache     PY scripts/cache_weather_probabilities.py --config "$CONFIG" "${A[@]}"
step upload    PY scripts/upload_artifacts.py            --config "$CONFIG" "${A[@]}"
step handoff   PY scripts/publish_handoff.py             --config "$CONFIG" "${A[@]}" --out "$OUT/$HANDOFF_OUT"
copy_handoff "$OUT/$HANDOFF_OUT"
txn_success
