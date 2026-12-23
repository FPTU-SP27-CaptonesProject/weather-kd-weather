# weather-kd-weather — Module 3: WeatherNet, multi-label weather encoder (protocol v4)

**Owner:** Member 3. Clone **only this repository**. You need one file from upstream: the **same**
`handoff-data-v4.yaml` that Member 2 receives. You do not wait for the teachers.
Vast.ai details: [docs/VASTAI.md](docs/VASTAI.md). Handoff contract: [docs/HANDOFF.md](docs/HANDOFF.md).

```text
Module 1 data-v4 ──handoff-data-v4.yaml──> [Module 3 WeatherNet] ──handoff-weather-v4.yaml──> Module 4 distill
                 └────────────────────────> Module 2 teachers (runs in parallel, independent of you)
```

## 0. data-v6 (protocol v6)

`configs/weather-v6.yaml` trains the same WeatherNet (same model, training and calibration as v4) on
`releases/data-v6` (`data.profile: v6`). The release is checked with `DataRelease.check_profile`, strict source
isolation reads the teacher partitions from the release (`DataRelease.teacher_partitions`), and
`test_bdd_undefined` is refused like `undefined_weather_ood_test`. data-v6 has no synthetic mixed weather; the only
two-condition rows are the 90 real images of `test_compound_weather_real` (rain+fog / rain+snow, reference only).
Smoke tests still run on the v4 fixture.

```bash
# the data handoff: take releases/data-v6/handoff-data-v6.yaml from the LATEST commit of the processed repo (main);
# it must say `revision: bc455ef5...` (tag data-v6.1). The copy inside commit bc455ef5 itself is the older handoff
# of the superseded data-v6 (a10941cf): a file cannot name the commit that contains it.
# configs/input.local.yaml: handoffs.data -> that file, output.repo_id -> the weather-encoder model repo

# pilot on data-v6 (local only) -> work/weather-pilot-v6[-<name>]/
WKD_PILOT_CONFIG=configs/weather-pilot-v6.yaml ./scripts/run_pilot.sh --input-lock configs/input.local.yaml \
  --profile rtx-4090 --name calibration-v1-512-e10 --set max_samples_per_manifest=512 --set train.epochs=10

# full run on data-v6 -> handoff-weather-v6.yaml (the handoff is named after data.profile of the config)
WKD_CONFIG=configs/weather-v6.yaml ./scripts/run_real.sh --input-lock configs/input.local.yaml --profile rtx-4090
```

The config is part of the recorded command, so the resume command printed by `./scripts/status.sh` keeps
`WKD_CONFIG` / `WKD_PILOT_CONFIG`. Pilots of data-v4 (`work/weather-pilot*`) and data-v6
(`work/weather-pilot-v6*`) never share a folder. On Vast.ai keep at least 40 GB free for data-v6:
`images.zip` is 15 GB and its extraction is about the same size.

## 1. Purpose and scope

Trains the frozen WeatherNet that feeds the adaptive gate of Module 4. It outputs four independent sigmoid
probabilities `p_weather = [p_benign, p_rain, p_fog, p_snow]` (fixed order), so a rainy *and* foggy image
activates both rain and fog. The probabilities are cached and enter the gate as stop-gradient inputs;
WeatherNet never selects a teacher.

1. **Model.** MobileNetV3-Small (torchvision ImageNet weights), 4-logit head, **BCEWithLogits** with per-label
   `pos_weight`, input 224×384 (keeps the 16:9 layout). No `undefined` class: undefined weather is OOD-test only.
2. **Data.** `weather_multilabel_{train,val}` = the student distribution: benign / rain / real fog / snow student
   pools, depth fog of `clear_fog_student_source`, rain+fog `[0,1,1,0]`, snow+fog `[0,0,1,1]`.
3. **Selection + calibration.** Checkpoint by validation mAP; per-label Platt calibration and max-F1
   thresholds **on `weather_multilabel_val` only**. Test manifests are rejected for training and calibration.
   Calibration method `platt_per_label_normalized_v2` (Method Correction #1, section 6.4).
4. **Report.** `weather_validation_report.json`: per-label precision / recall / F1 / AUROC / AP, ECE and Brier,
   single-condition confusion matrix, exact-match and subset accuracy on mixed rain+fog / snow+fog rows;
   `weather_metrics.csv` per evaluation manifest.
5. **Source isolation** (`policy.strict_source_isolation: true`): every training and cached student row must
   come from the student branch; teacher-branch or undefined rows abort the run.
6. **Freeze + cache.** Encoder sha256 in `weather_calibration.json`; calibrated probabilities for every fixed
   student manifest and every evaluation manifest.

**Out of scope:** students, teachers, any change to the Module 1 manifests.

## 2. Inputs and permissions

| Input | Exact value | Permission |
|---|---|---|
| Data handoff | `handoff-data-v4.yaml` from Member 1 | file |
| data-v4 release | `doancuavahk/weather-kd-bdd100k-acdc-processed` @ the revision in the handoff: `weather_multilabel_{train,val}`, student and evaluation manifests | HF READ |
| ImageNet weights | torchvision MobileNetV3-Small (downloaded to `TORCH_HOME`) | public |

`configs/input.local.yaml` (copy of [configs/input.example.yaml](configs/input.example.yaml), git-ignored)
holds the handoff path and your output repo. No teacher input exists for this module.

## 3. Outputs and receivers

| Output | Where | Receiver |
|---|---|---|
| `weather_encoder.pt`, `weather_calibration.json`, `weather_metrics.csv`, `weather_validation_report.json`, `weather_probabilities/<data-v4@sha12>/{<manifest>.npz, index.json}`, `release.json` | `output.repo_id` (model repo, WRITE) : `weather-v4/` @ upload commit | — |
| `handoff-weather-v4.yaml` (encoder sha256, cache files sha256, data revision) | `/workspace/handoffs/`, run folder, next to the artifact on the Hub | **Member 4** (distill), later Member 5 |

## 4. Vast.ai prerequisites

* Your own Linux GPU instance (PyTorch CUDA template), SSH, persistent volume at `/workspace` —
  see [docs/VASTAI.md](docs/VASTAI.md). A small GPU is enough; CPU works but is slow.
* `HF_TOKEN` in the shell: READ on the processed data repo, WRITE on your output model repo.
* `WKD_GITHUB_ORG` exported: the bootstrap installs `weather-kd-data@v4.0.0` from it.

Environment (same matrix in every module README):

| Component | Version | Pinned in |
|---|---|---|
| Image | Vast.ai PyTorch (CUDA) template; record its digest in the root README | root README |
| Python | 3.10 – 3.12 | `bootstrap_vast.sh` |
| PyTorch / torchvision | ≥ 2.2, < 3 / ≥ 0.17 (template CUDA build) | `pyproject.toml` |
| Ultralytics | 8.4.228 (Modules 2, 4, 5; not used here) | `pyproject.toml` |
| huggingface_hub | ≥ 0.24, < 2 | `pyproject.toml` |
| transformers (depth) | ≥ 4.45, < 5 (Module 1 only) | `[depth]` extra |
| `wkd_data` | `weather-kd-data` tag `v4.0.0` | `requirements-org.txt` |

## 5. Quick start (empty instance)

```bash
export WKD_GITHUB_ORG=...                 # GitHub org of the team
export HF_TOKEN=...                       # this shell only, never in a file
mkdir -p /workspace/weather-kd-weather && cd /workspace/weather-kd-weather
git clone https://github.com/$WKD_GITHUB_ORG/weather-kd-weather.git && cd weather-kd-weather
git checkout v4.0.0                       # or the commit your team pinned
cp .env.example .env
./scripts/bootstrap_vast.sh               # venv, weather-kd-data@v4.0.0, import test
mkdir -p /workspace/handoffs && cp <received>/handoff-data-v4.yaml /workspace/handoffs/
cp configs/input.example.yaml configs/input.local.yaml && nano configs/input.local.yaml
```

## 6. Smoke test and pilot (before the real run)

### 6.1 Smoke test: does the code work?

```bash
./scripts/run_smoke.sh      # pytest + scripts/smoke_test.py on the data-v4 toy fixture (CPU, no token)
```

The smoke output is flagged `is_smoke` and can never be uploaded or handed off.

### 6.2 Pilot on the real data-v4: does training behave?

A pilot is a **small, local-only** training run on the real processed release, done before the full run. It is
for finding data, label, imbalance or out-of-memory problems and for choosing a reasonable range of
hyper-parameters. **A pilot is not a result and is never handed off to Module 4.**

```bash
./scripts/run_pilot.sh --input-lock /workspace/handoffs/handoff-data-v4.yaml --profile rtx-4090
# another configuration: --new-run (new folder) or --name; --set changes one value
./scripts/run_pilot.sh --input-lock /workspace/handoffs/handoff-data-v4.yaml --name lr3e-4 --set train.lr=0.0003
```

* **Config.** [configs/weather-pilot.yaml](configs/weather-pilot.yaml) extends `weather-v4.yaml` with:
  * `pilot: true`;
  * `max_samples_per_manifest: 64`, applied to train **and** validation;
  * `pilot_selection: stratified`: a deterministic round-robin over benign / rain / fog / snow / rain+fog /
    snow+fog in manifest order, so every run reads the same sample ids;
  * 3 epochs, batch 16, 2 workers. These are kept even with `--profile`; an explicit `--set` wins.

  These are technical starting values, not final hyper-parameters. Test, OOD and ACDC manifests are **not
  read**, and no probability cache is written.
* **Steps.** `preflight` → `train` → `report` → `SUCCESS (local only)`. `run_pilot.sh` never calls
  `cache_weather_probabilities.py`, `upload_artifacts.py` or `publish_handoff.py`. Its transactions are recorded as
  `weather-kd-weather-pilot`, so they never block or mix with `run_real.sh`.
* **Old results are never overwritten.**
  * `--resume` continues an interrupted pilot in its own folder. It is refused if a hyper-parameter or the data
    handoff changed.
  * A changed hyper-parameter needs `--new-run`. If the folder already holds results, the pilot goes to a new
    `work/weather-pilot-<UTC timestamp>/` folder, and `status.sh` prints the resume command for exactly that
    folder.
  * `--name X` picks `work/weather-pilot-X/` yourself, which is handy for sweeps.
* **Output.** In `work/weather-pilot[-<name>]/` of the clone:

  | File | Content |
  |---|---|
  | `epoch_metrics.csv` | long/tidy `epoch, split, label, metric, value`, ready for pandas/Excel |
  | `epoch_metrics.jsonl` | one nested record per epoch |
  | `pilot_report.json` | technical pass / fail (6.3) |
  | `artifact/weather_validation_report.json` | calibrated report on `weather_multilabel_val` only |
  | `artifact/weather_calibration.json` | per-label Platt mapping + diagnostics (6.4) |
  | `artifact/release.json` | `is_pilot: true` |

* **Local only.** `upload_artifacts.py` stops with `pilot artifacts must not be uploaded`, and
  `publish_handoff.py` stops with `pilot artifacts must not produce a handoff`. Both check the config **and** the
  marks the pilot leaves in its artifact (`release.json` `is_pilot: true`, `weather_calibration.json`
  `pilot: true`), so removing `pilot: true` from a config does not get a pilot through. Because Module 3 never
  produces a handoff for a pilot, Module 4 has no pilot artifact to receive. Never upload a pilot folder by hand.

Tune **only** on train / validation numbers: learning rate, epochs, batch size, augmentation, weight decay or
architecture. Never look at `bdd_test`, ACDC, OOD or the synthetic mixed-weather tests to choose anything.

### 6.3 From pilot to full run

The pilot passes technically (`pilot_report.json` `passed: true`, report step exit 0) when:

* real images load and decode;
* the GPU forward/backward runs with no error and no OOM;
* the train loss is finite and does not increase;
* every epoch has its metric record;
* the pilot is marked local only;
* the calibration is valid (`calibration_valid`, section 6.4);
* each of the four labels has validation positives. If one has none, raise `max_samples_per_manifest` and start
  a new pilot (`--new-run`).

A pilot supports no research conclusion; final results come only from the full run and the fixed evaluation
protocol. Then:

1. Write the chosen values into `configs/weather-v4.yaml` (or a new versioned final config). Do not copy
   `pilot: true` or `max_samples_per_manifest` into it.
2. Commit and push that config **before** the full training; the handoff records the commit.
3. Run section 7, then check output, cache coverage and the remote handoff (section 8) before sending it to
   Module 4.

### 6.4 Calibration diagnostics (calibration-v1)

After training, each label gets its own Platt mapping, fitted on `weather_multilabel_val` only:

```text
p = clip(sigmoid(a * (logit - mean) / std + b), probability_epsilon, 1 - probability_epsilon)
```

* `a` and `b` minimise the **mean** BCE-with-logits plus `l2/2 * (a² + b²)`, with a damped Newton optimiser in
  float64. The parameters are in `calibration:` of `configs/weather-v4.yaml`; the pilot inherits them.
* `weather_calibration.json` records, per label, `a`, `b`, `mean`, `std`, `n` / `n_pos` / `n_neg`, `status`,
  `iterations`, `objective_init` / `objective_final`, `nll_raw` / `nll_calibrated`, `n_finite` and
  `clipped_low` / `clipped_high`. It also records the parameters, `valid`, `invalid_labels`, the thresholds and
  `threshold_diagnostics`.
* The run **stops before freezing anything** if a label has no known positive or negative, fewer than
  `min_known_rows` rows, near-zero logit variance, a non-finite fit, `|a|` or `|b|` above `max_abs_coefficient`,
  or every probability clipped to one endpoint. The diagnostics are then written next to the run's output,
  outside `artifact/`: `work/weather-pilot-<name>/weather_calibration.rejected.json` for a pilot and
  `out/<lock-id>/weather_calibration.rejected.json` for the full run. There is no silent fallback.
* While that file exists, cache, release, upload and handoff refuse the folder, including an older `artifact/`
  left there by an earlier run. That artifact is not deleted, only refused. Only a calibration that succeeds
  removes the file, so re-run in a new, clean output folder.
  Only the offline smoke fixture may keep an unfitted label; it is recorded as `applied: raw_sigmoid`, and smoke
  artifacts are never uploaded.
* Thresholds are still max-F1 on validation. The candidates are the midpoints between distinct calibrated
  validation scores plus the lowest score, not a fixed grid. A threshold at an extreme candidate is kept and
  flagged with `extreme: true`.
* Caches, `release.json` and the handoff refuse a calibration that is invalid or of an older method.

Verify a new calibration with a new named pilot. Never resume or overwrite an older pilot:

```bash
./scripts/run_pilot.sh --input-lock configs/input.local.yaml --profile rtx-4090 \
  --name calibration-v1-512-e10 --set max_samples_per_manifest=512 --set train.epochs=10
cat work/weather-pilot-calibration-v1-512-e10/pilot_report.json
cat work/weather-pilot-calibration-v1-512-e10/artifact/weather_calibration.json
```

Calibration validity is the main acceptance criterion; a small mAP / macro-F1 change against the previous pilot
is not by itself a reason to reject it. To try other calibration values, use
`--set calibration.l2=...` in another named pilot, then commit the chosen values to `weather-v4.yaml` before
the full run.

## 7. Real run, checkpoint / resume, upload

```bash
./scripts/preflight.sh --input-lock configs/input.local.yaml          # handoff, read access, CUDA, disk estimate
./scripts/run_real.sh  --input-lock configs/input.local.yaml --dry-run
./scripts/run_real.sh  --input-lock configs/input.local.yaml [--profile rtx-4090]
```

Transaction (`/workspace/weather-kd-weather/runs/<run-id>/run.json`, output in `out/<lock-id>/`):
`preflight` → `train` (+ calibration, thresholds, validation report) → `cache` (probabilities) → `upload` →
`handoff` → `SUCCESS`.

* **Resume:** run the same command with `--resume`. Training writes `out/<lock-id>/checkpoints/resume.pt`
  after every epoch (model, optimizer, scheduler, AMP scaler, best score, history, loader and RNG state) and
  continues from the last completed epoch. The resume file carries a fingerprint of the config and of the data
  handoff: a different input is refused (use `--new-run`). Finished steps are skipped.
* **Per-epoch metrics** (full run and pilot alike). After every epoch the run evaluates `weather_multilabel_val`
  using raw sigmoid probabilities and a **fixed 0.5 threshold**, for monitoring only. Platt calibration and
  max-F1 thresholds still run once, on `best.pt`, after training. Recorded each epoch:
  * train: loss, learning rate, time;
  * validation aggregate: mAP, macro-F1, exact match, subset accuracy;
  * each label: AP / precision / recall / F1 / AUROC / ECE / Brier;
  * rain+fog and snow+fog: exact match and both-label recall.

  Both files `<output>/epoch_metrics.jsonl` and `<output>/epoch_metrics.csv` are rewritten atomically after every
  epoch, so a resumed run never duplicates an epoch. `train_history.json` keeps the summary and points to these
  files. One line is printed per epoch:

  ```text
  epoch=03/20 loss=0.4120 val_mAP=0.8123 macro_F1=0.7012 fog_AP=0.6543 fog_R=0.7100 ECE=0.0450 lr=8.12e-04 time=95.2s *best
  ```

  The full log is `/workspace/weather-kd-weather/runs/<run-id>/train.log`. Follow it from a second SSH session:

  ```bash
  tail -n 100 -f /workspace/weather-kd-weather/runs/<run-id>/train.log
  ```
* `./scripts/status.sh` prints the open run, the last step, the checkpoints, the pilots and the resume command.
* `--profile rtx-4090` applies [configs/gpu-profiles/rtx-4090.yaml](configs/gpu-profiles/rtx-4090.yaml);
  its values are **not benchmarked**.

## 8. Verify and hand off

Before `handoff` is written, `publish_handoff.py` checks: encoder sha256 = the one recorded at calibration,
`weather_validation_report.json` present, and probability cache coverage: every manifest of `cache.manifests`
(student + evaluation) holds exactly its image ids in manifest order, four probabilities each, written by the
frozen encoder from the same manifest sha256 as the data handoff. Then:

```bash
python -m wkd_data.handoff validate --input /workspace/handoffs/handoff-weather-v4.yaml --kind weather --remote
```

Send `handoff-weather-v4.yaml` to Member 4. Report, before any student result: per-label AP / F1, calibration
(ECE, Brier) and, most important for the gate, **both-label recall** and exact-match accuracy on the mixed
rain+fog / snow+fog rows. Real BDD fog is rare, so fog AP on `bdd_real_fog_test` is noisy; ACDC fog recall (if
built) is the realistic check.

## 9. Troubleshooting and safe cleanup

| Symptom | Fix |
|---|---|
| `input lock rejected: ...` | the data handoff is not validated / not v4 / mutable revision: ask Member 1 for the published file |
| `PolicyError: ... is not a student-branch source` | the release is not a valid data-v4 release: report to Member 1; never relax the policy |
| `ResumeMismatchError` | config or handoff changed since the interrupted run: `--new-run` |
| `encoder changed after calibration/freezing` | re-run (`--new-run`); never edit the artifact by hand |
| probability coverage failure | the cache step was interrupted: `--resume` re-runs `cache` |
| `pilot artifacts must not be uploaded` / `... produce a handoff` | expected for a pilot: train the final config with `run_real.sh` |
| `... already holds a pilot` | `--resume` to continue that pilot, `--new-run` (new folder) or `--name <new>` |
| `ResumeMismatchError` in a pilot | a hyper-parameter changed: `--new-run` |
| `validation has NO positive sample for [...]` | pilot too small for that label: raise `max_samples_per_manifest`, `--new-run`; in a full run report it to Member 1 |
| `PILOT FAILED` (report step) | read the `[FAIL]` lines / `pilot_report.json`, fix, then `--new-run` |
| `weather calibration rejected for [...]` | read `<output>/weather_calibration.rejected.json` (section 6.4; outside `artifact/`): a label lacks validation positives/negatives, or the fit hit a safeguard; fix and start a new named run |
| `the latest weather calibration in ... was REJECTED` | the `artifact/` there predates the rejected calibration: never use it; calibrate successfully in a new, clean output folder |
| `weather_calibration.json uses 'per_label_platt_on_logits'` | an artifact from before calibration-v1: re-run training, never reuse it |

Cleanup: only after `SUCCESS` and the remote validation above, delete `out/<lock-id>/checkpoints/resume.pt`.
Keep `artifact/` until Member 4 confirms the handoff. Never delete anything on the Hub. Pilot folders
(`work/weather-pilot*/`) are local only: keep `epoch_metrics.csv` and `pilot_report.json` as the record of how the
hyper-parameters were chosen; their `checkpoints/` can be deleted at any time.
