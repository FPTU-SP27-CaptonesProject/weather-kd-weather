#!/usr/bin/env bash
# PILOT of Module 3 on the REAL data-v4 release: small, local only.  preflight -> pilot train (per-epoch validation
# metrics) -> local pilot report -> SUCCESS (local only).  It never caches probabilities, never uploads and never
# writes a handoff: those scripts are not called here, and they refuse pilot artifacts anyway.
#
#   ./scripts/run_pilot.sh --input-lock /workspace/handoffs/handoff-data-v4.yaml [--profile rtx-4090]
#                          [--name lr1e-3] [--set train.lr=0.001 ...] [--resume | --new-run] [--dry-run]
#
# Output: <repo>/work/weather-pilot[-<name>]/  (epoch_metrics.jsonl, epoch_metrics.csv, train_history.json,
#         pilot_report.json, artifact/weather_validation_report.json, artifact/release.json with is_pilot: true).
# An existing pilot folder is NEVER overwritten:
#   --resume   continues the interrupted pilot in its folder (refused if the config, e.g. a --set value, or the data
#              handoff changed: changed hyper-parameters need --new-run);
#   --new-run  starts a new pilot; if the folder already holds results, a new folder <folder>-<UTC timestamp> is used
#              and the run records that exact --name, so ./scripts/status.sh prints a resume command for it;
#   --name X   chooses the folder work/weather-pilot-X yourself (recommended for sweeps, e.g. --name lr3e-4).
# Pilot transactions are recorded as module "weather-kd-weather-pilot", apart from run_real.sh.
WKD_MODULE=weather-kd-weather
source "$(dirname "$0")/vast_common.sh"
NAME=""
ARGS=()
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--name" ]]; then NAME="$2"; shift 2; else ARGS+=("$1"); shift; fi
done
parse_common ${ARGS[@]+"${ARGS[@]}"}
[[ ${#INPUT_LOCKS[@]} -ge 1 ]] || die "--input-lock handoff-data-v4.yaml is required (the real data-v4 release)"
[[ -z "$NAME" || "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || die "--name may only contain letters, digits, . _ -"
CONFIG="${WKD_PILOT_CONFIG:-configs/weather-pilot.yaml}"
OUT="$REPO_DIR/work/weather-pilot${NAME:+-$NAME}"
if [[ $DRY_RUN -eq 0 && $RESUME -eq 0 && -e "$OUT/epoch_metrics.jsonl" ]]; then
  [[ $NEW_RUN -eq 1 ]] || die "$OUT already holds a pilot: --resume to continue it, --new-run for a new folder, or --name <new>"
  NAME="${NAME:+$NAME-}$(date -u +%Y%m%d-%H%M%S)"
  OUT="$REPO_DIR/work/weather-pilot-$NAME"
  log "--new-run: $OUT (the previous pilot folder is kept unchanged)"
fi
# command recorded in run.json: --new-run is replaced by the resolved --name, so the resume command of status.sh
# continues exactly this folder
RECORD=()
for a in ${ARGS[@]+"${ARGS[@]}"}; do [[ "$a" == "--new-run" ]] || RECORD+=("$a"); done
[[ -n "$NAME" ]] && RECORD+=(--name "$NAME")
mapfile -t A < <(common_py_args)
A+=(--output-path "$OUT")
# only --set overrides are forwarded (hyper-parameter sweeps); anything else is a typo
SETS=(); i=0
while [[ $i -lt ${#EXTRA[@]} ]]; do
  [[ "${EXTRA[$i]}" == "--set" && $((i + 1)) -lt ${#EXTRA[@]} ]] || die "unknown option ${EXTRA[$i]}"
  SETS+=(--set "${EXTRA[$((i + 1))]}"); i=$((i + 2))
done
RES=(); [[ $RESUME -eq 1 ]] && RES=(--set train.resume=true)

if [[ $DRY_RUN -eq 1 ]]; then
  (cd "$REPO_DIR" && PY -m wkd_data.preflight --module weather --config "$CONFIG" "${A[@]}" ${SETS[@]+"${SETS[@]}"}) || true
  (cd "$REPO_DIR" && PY scripts/train_weather.py --config "$CONFIG" "${A[@]}" ${SETS[@]+"${SETS[@]}"} --dry-run)
  exit 0
fi
WKD_MODULE=weather-kd-weather-pilot      # transaction namespace only (paths above stay those of weather-kd-weather)
txn_start "./scripts/run_pilot.sh ${RECORD[*]}"
step preflight PY -m wkd_data.preflight --module weather --config "$CONFIG" "${A[@]}" ${SETS[@]+"${SETS[@]}"}
step train     PY scripts/train_weather.py --config "$CONFIG" "${A[@]}" ${SETS[@]+"${SETS[@]}"} ${RES[@]+"${RES[@]}"}
step report    PY scripts/pilot_report.py  --config "$CONFIG" "${A[@]}" ${SETS[@]+"${SETS[@]}"}
txn_success
log "PILOT done (local only; nothing uploaded, no handoff). Metrics: $OUT/epoch_metrics.csv"
log "full run, after committing the chosen hyper-parameters to configs/weather-v4.yaml: ./scripts/run_real.sh --input-lock ..."
