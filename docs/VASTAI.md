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
├── runs/            # one folder per real-run transaction (run.json, logs, SUCCESS)
└── out/<lock-id>/   # outputs, one folder per set of input locks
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

`./scripts/status.sh` prints every run, its input-lock hashes, its last step and the exact resume command.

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

## 7. Cleanup (safe order)

After `SUCCESS` and a remote validation of `handoff-weather-v4.yaml`, `checkpoints/resume.pt` and `hf-cache/` may be deleted.
