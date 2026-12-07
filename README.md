# weather-kd-weather — Module 3: WeatherNet, multi-label weather encoder (protocol v4)

**Owner:** Member 3. Clone **only this repository**. You need one file from upstream: the **same**
`handoff-data-v4.yaml` that Member 2 receives. You do not wait for the teachers.
Vast.ai details: [docs/VASTAI.md](docs/VASTAI.md). Handoff contract: [docs/HANDOFF.md](docs/HANDOFF.md).

```text
Module 1 data-v4 ──handoff-data-v4.yaml──> [Module 3 WeatherNet] ──handoff-weather-v4.yaml──> Module 4 distill
                 └────────────────────────> Module 2 teachers (runs in parallel, independent of you)
```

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

## 6. Smoke test (before any real run)

```bash
./scripts/run_smoke.sh      # pytest + scripts/smoke_test.py on the data-v4 toy fixture (CPU, no token)
```

The smoke output is flagged `is_smoke` and can never be uploaded or handed off.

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
* `./scripts/status.sh` prints the open run, the last step, the checkpoints and the resume command.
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

Cleanup: only after `SUCCESS` and the remote validation above, delete `out/<lock-id>/checkpoints/resume.pt`.
Keep `artifact/` until Member 4 confirms the handoff. Never delete anything on the Hub.
