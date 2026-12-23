# Running weather-kd-weather on Vast.ai (Module 3 — WeatherNet)

You (Member 3) run **only this repository** on **your own** instance and volume. Inputs arrive as handoff
files; outputs leave as a handoff file. No folder is shared with another member.

## 1. Choose an instance

* A Linux instance from the Vast.ai **PyTorch (CUDA)** template, reachable over **SSH** (Jupyter also works
  for a terminal). MobileNetV3-Small at 224x384: a small GPU job. It does not wait for the teachers.
* The scripts are tuned through `configs/gpu-profiles/<name>.yaml` (`--profile`, default `rtx-4090`). Its values
  are starting values, **not benchmarks**: training time, cost, maximum batch and minimum disk are not stated
  anywhere until they have been measured on a real run.
* Disk: Images are streamed from the pinned data release through the Hub cache; outputs are small (encoder + probability caches).
* Docker-in-Docker is not available on Vast.ai: never `docker build` inside the instance. A custom template
  must be built beforehand and its image digest pinned in the root README.

## 2. Persistent volume

Attach a volume of your own and keep everything on it:

```text
/workspace/weather-kd-weather/
├── weather-kd-weather/        # git clone of this repository
├── .venv/           # created by bootstrap_vast.sh
├── hf-cache/        # HF_HOME (re-creatable)
├── torch-cache/     # TORCH_HOME (re-creatable)
├── runs/            # one folder per transaction, real run or pilot (run.json, <step>.log e.g. train.log, SUCCESS)
├── out/<lock-id>/   # full-run outputs, one folder per set of input locks
└── weather-kd-weather/work/weather-pilot[-<name>]/   # pilots: local only, never uploaded or handed off
/workspace/handoffs/ # handoff files you received and published
```

A **stopped** instance keeps its data and **is still billed for storage**; destroy it (after the handoff) to stop
the storage charge. Never hard-code the instance IP/port; take them from the Vast.ai console each time.

## 3. SSH and secrets

1. Add your SSH public key in the Vast.ai account, then connect with the command shown on the instance card.
2. In the shell (never in a file that is committed, never in an on-start script):
   `export HF_TOKEN=...` (READ on the inputs, WRITE only on this module's output repo); `export GITHUB_TOKEN=...`
   only if the code repositories are private and cloned over HTTPS.
3. `cp .env.example .env` and adjust the **paths** only.

## 4. Environment

| Component | Version used by the code | Where it is pinned |
|---|---|---|
| OS / image | Linux Vast.ai **PyTorch (CUDA)** template; record the image digest you used in the root README | root README |
| Python | 3.10 – 3.12 | `bootstrap_vast.sh` refuses others |
| PyTorch / torchvision | ≥ 2.2, < 3 / ≥ 0.17, CUDA build from the template (`--system-site-packages`) | `pyproject.toml` |
| Ultralytics | **8.4.228** exactly (Modules 2, 4, 5) | `pyproject.toml`, checked at run time |
| huggingface_hub | ≥ 0.24, < 2 | `weather-kd-data/pyproject.toml` |
| transformers (Module 1 depth only) | ≥ 4.45, < 5 | `weather-kd-data[depth]` |
| `wkd_data` toolkit | `weather-kd-data` tag **v4.0.0** | `requirements-org.txt` |

`./scripts/bootstrap_vast.sh` creates `.venv` with `--system-site-packages` (re-using the template's CUDA
PyTorch), installs this repository and runs an import test. It never overwrites `.venv`, `runs/` or `out/`;
`--recreate-env` rebuilds `.venv` only.

## 5. Stop / resume

Training writes `out/<lock-id>/checkpoints/resume.pt` after every epoch (model, optimizer, scheduler, scaler, history, RNG and a fingerprint of the config + data handoff). `./scripts/run_real.sh --input-lock ... --resume` continues from it; a resume file of another config or data revision is refused.

`./scripts/status.sh` prints every run, its input-lock hashes, its last step and the exact resume command, then
the pilot runs and pilot folders (epochs logged, PASSED / FAILED).

### Pilot first, then the full run

After `run_smoke.sh`, run a pilot on the real data-v4 (README section 6.2–6.3):

```bash
./scripts/run_pilot.sh --input-lock /workspace/handoffs/handoff-data-v4.yaml --profile rtx-4090
# data-v6 (README section 0): pilot -> work/weather-pilot-v6[-<name>]/, full run -> handoff-weather-v6.yaml
WKD_PILOT_CONFIG=configs/weather-pilot-v6.yaml ./scripts/run_pilot.sh --input-lock configs/input.local.yaml --profile rtx-4090 --name <name>
WKD_CONFIG=configs/weather-v6.yaml ./scripts/run_real.sh --input-lock configs/input.local.yaml --profile rtx-4090
```

It checks that:

* real images decode;
* the GPU does not run out of memory;
* the loss is finite and falls;
* all four labels appear in validation.

The pilot is a transaction of its own (`weather-kd-weather-pilot`): a stopped pilot continues with `--resume` and
never blocks `run_real.sh`. A changed hyper-parameter needs `--new-run`, which uses a new folder and never
overwrites the old one. Pilot output is local only (`is_pilot: true`): `upload_artifacts.py` and
`publish_handoff.py` refuse it, and no pilot handoff ever exists for Module 4.

### Watching the metrics

Every epoch prints one line (`epoch=03/20 loss=... val_mAP=... macro_F1=... fog_AP=... fog_R=... ECE=... time=...`)
and rewrites `epoch_metrics.csv` / `epoch_metrics.jsonl` in the output folder. From a second SSH session:

```bash
ls -t /workspace/weather-kd-weather/runs/ | head -3                       # newest run id first
tail -n 100 -f /workspace/weather-kd-weather/runs/<run-id>/train.log
```

These validation numbers use a fixed 0.5 threshold and uncalibrated probabilities, for monitoring only; the
calibrated report is written once, after training.

### Calibration check (calibration-v1)

After the train step, check the calibration diagnostics of the pilot (README section 6.4):

```bash
python -c "import json,sys; c=json.load(open(sys.argv[1])); print(c['method'], 'valid=', c['valid'], c['invalid_labels']); \
[print(k, v['status'], v['a'], v['b'], v['clipped_low'], v['clipped_high']) for k, v in c['platt'].items()]" \
  work/weather-pilot-<name>/artifact/weather_calibration.json
```

Every label must be `fitted`, and `|a|` and `|b|` must stay within `max_abs_coefficient`.

If the train step stops with `weather calibration rejected`, no new artifact was frozen. The diagnostics are
written next to the run's output, outside `artifact/`:

* pilot: `work/weather-pilot-<name>/weather_calibration.rejected.json`;
* full run: `out/<lock-id>/weather_calibration.rejected.json`.

While that file exists, cache, release, upload and handoff refuse the folder. This includes an older
`artifact/` left there by an earlier run; it is kept, not deleted, and never reused. Fix the cause, then
calibrate successfully in a new, clean output folder (`--name <new>` for a pilot, `--new-run` for the full
run). Only a successful calibration removes the file.

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `PREFLIGHT FAILED` | fix every `[FAIL]` line; nothing was started |
| `unfinished run ... exists` | add `--resume` (same inputs) or `--new-run` (start over) |
| `started with different input locks` | the handoff changed: `--new-run`, never mix artifacts |
| `input lock rejected` | the handoff is mutable, of another protocol, not validated or inconsistent: ask its producer |
| `PolicyError: ... non-student (teacher-branch) samples` | the data release is not a valid data-v4; ask Member 1, never relax the policy. |
| `ResumeMismatchError` | the config or data handoff changed since the interruption: start a new run (`--new-run`). |
| `encoder changed after calibration/freezing` | re-run the train step; never edit the artifact by hand. |
| out of memory in the pilot | lower the batch: `--new-run --set train.batch_size=8`; record the working value in `configs/gpu-profiles/rtx-4090.yaml` |
| `PILOT FAILED` (report step) | read the `[FAIL]` lines of `pilot_report.json`; fix, then `--new-run` |
| `weather calibration rejected for [...]` | read `work/weather-pilot-<name>/weather_calibration.rejected.json` (pilot) or `out/<lock-id>/weather_calibration.rejected.json` (full run), outside `artifact/`; nothing new was frozen; fix, then a new `--name` pilot / `--new-run` |
| `the latest weather calibration in ... was REJECTED` | expected: the `artifact/` in that folder predates the rejected calibration; never cache / upload / hand it off. Calibrate successfully in a new, clean output folder |
| `pilot artifacts must not ...` | expected: pilots are local only; train the final config with `run_real.sh` |

## 7. Cleanup (safe order)

After `SUCCESS` and a remote validation of `handoff-weather-v4.yaml`, `checkpoints/resume.pt` and `hf-cache/` may be deleted.
