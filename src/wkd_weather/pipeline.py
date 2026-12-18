"""WeatherNet stages (protocol v4): train → calibrate (val) → validation report → freeze → cache probabilities → release.

Trained on ``weather_multilabel_{train,val}`` (= the student distribution of data-v4), 4 independent logits
[benign, rain, fog, snow].  Only student-branch sources are accepted; ``undefined`` never enters train/val.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from wkd_data.caches import save_weather_cache
from wkd_data.config import config_sha256
from wkd_data.constants import profile as data_profile
from wkd_data.reader import DataRelease
from wkd_data.release import build_release, write_release
from wkd_data.resume import fingerprint, load_resume, rng_state, save_atomic, set_rng_state
from wkd_data.utils import read_json, sha256_file, write_json

from .calib import (CALIBRATION_METHOD, CalibrationError, apply_calibration, calibrate, calibration_params,
                    choose_thresholds, epoch_monitor, invalid_labels, weather_validation_report)
from .data import WeatherDataset, targets_and_mask
from .model import build_encoder, load_encoder, masked_bce, save_encoder

LOG = logging.getLogger("wkd.weather")
TEST_PREFIXES = ("bdd_test", "bdd_real_fog_test", "acdc", "synthetic_", "undefined_weather", "test_")  # v4 + v6
OOD_MANIFESTS = ("undefined_weather_ood_test", "test_bdd_undefined")   # v4, v6: no trusted weather label
REJECTED_CALIBRATION = "weather_calibration.rejected.json"     # in ctx.out, next to artifact/ (never inside it)


class PolicyError(RuntimeError):
    pass


class PilotArtifactError(RuntimeError):
    """A pilot run (``pilot: true``) produced this artifact: it is local only, never uploaded or handed off."""


def is_pilot(cfg: dict) -> bool:
    return bool(cfg.get("pilot", False))


def limit_rows(rows: list[dict], limit: int | None, selection: str = "first") -> list[dict]:
    """Deterministic subset of a manifest (no randomness: the same rows on every run and every machine).

    ``first``: the first ``limit`` rows in manifest order.  ``stratified``: round-robin over the ``weather_protocol``
    groups (in order of first appearance), each group walked in manifest order; the result is returned in manifest
    order.  A small pilot thus still sees benign / rain / fog / snow / rain+fog / snow+fog."""
    if not limit or limit >= len(rows):
        return list(rows)
    if selection == "first":
        return rows[:limit]
    if selection != "stratified":
        raise ValueError(f"pilot_selection must be 'first' or 'stratified', not {selection!r}")
    groups: OrderedDict[str, list[int]] = OrderedDict()
    for i, r in enumerate(rows):
        groups.setdefault(r.get("weather_protocol", r.get("weather", "?")), []).append(i)
    picked: list[int] = []
    depth = 0
    while len(picked) < limit:
        for idx in groups.values():
            if depth < len(idx) and len(picked) < limit:
                picked.append(idx[depth])
        depth += 1
    return [rows[i] for i in sorted(picked)]


def check_source_isolation(teacher_source_ids: set[str], manifests: dict[str, list[dict]]) -> None:
    """Strict source isolation: WeatherNet / student manifests hold only student-branch sources (no teacher
    source or teacher descendant)."""
    for name, rows in manifests.items():
        bad = [r["sample_id"] for r in rows
               if r["source_image_id"] in teacher_source_ids or r.get("role_branch") != "student"]
        if bad:
            raise PolicyError(f"{name} contains {len(bad)} non-student (teacher-branch) samples, e.g. {bad[:3]}")


def check_no_undefined(manifests: dict[str, list[dict]]) -> None:
    for name, rows in manifests.items():
        bad = [r["sample_id"] for r in rows if r.get("weather_protocol", r["weather"]) == "undefined"
               or r["weather"] == "undefined"]
        if bad:
            raise PolicyError(f"{name} contains {len(bad)} undefined-weather rows (OOD test only), e.g. {bad[:3]}")


def validate_weather_config(cfg: dict) -> None:
    names = [cfg["manifests"]["train"], cfg["manifests"]["val"], *cfg["evaluate"]["test"]]
    if any(o in n for o in OOD_MANIFESTS for n in names):
        raise PolicyError(f"{OOD_MANIFESTS} must not be used for training, calibration or normal weather metrics")
    for name in (cfg["manifests"]["train"], cfg["manifests"]["val"]):
        if name.startswith(TEST_PREFIXES):
            raise PolicyError(f"{name} is a test protocol; it cannot be used for training or calibration")


def device_of(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class WeatherContext:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.smoke = bool(cfg.get("smoke", False))
        validate_weather_config(cfg)
        self.release = DataRelease.from_config(cfg)
        self.profile = cfg["data"].get("profile", "v4")          # v4 (data-v4) or v6 (data-v6)
        self.protocol = data_profile(self.profile)["protocol"]
        self.release.check_profile(self.profile, allow_fixture=self.smoke)
        self.strict = bool(cfg.get("policy", {}).get("strict_source_isolation", True))
        self.labels = self.release.weather_labels
        self.out = Path(cfg["output"]["path"])
        self.artifact = self.out / "artifact"
        self.limit = cfg.get("max_samples_per_manifest")
        self.selection = cfg.get("pilot_selection", "first")
        self.pilot = is_pilot(cfg)
        self.device = device_of(cfg["train"].get("device", "auto"))
        self.mcfg = cfg["model"]

    def rows(self, name: str) -> list[dict]:
        return limit_rows(self.release.manifest(name), self.limit, self.selection)

    def check_policy(self, names: list[str]) -> None:
        """Only student-branch sources (strict isolation) and no undefined in training / calibration manifests."""
        manifests = {n: self.rows(n) for n in names}
        check_no_undefined(manifests)
        if self.strict:
            teacher_ids = set().union(*[self.release.partition_source_ids(p) for p in self.release.teacher_partitions])
            check_source_isolation(teacher_ids, manifests)

    def loader(self, rows: list[dict], train: bool) -> DataLoader:
        tc = self.cfg["train"]
        ds = WeatherDataset(self.release, rows, self.mcfg["image_hw"], train=train, seed=int(self.cfg["seed"]))
        g = torch.Generator().manual_seed(int(self.cfg["seed"]))
        return DataLoader(ds, batch_size=tc["batch_size"], shuffle=train, num_workers=tc.get("workers", 0),
                          pin_memory=self.device.type == "cuda", drop_last=False, generator=g,
                          persistent_workers=bool(tc.get("workers", 0)))

    @torch.inference_mode()
    def logits(self, model: torch.nn.Module, rows: list[dict]) -> np.ndarray:
        model.eval()
        out = np.zeros((len(rows), len(self.labels)), np.float32)
        for x, _, _, idx in self.loader(rows, train=False):
            out[idx.numpy()] = model(x.to(self.device)).float().cpu().numpy()
        return out


def train_encoder(ctx: WeatherContext) -> Path:
    cfg, tc = ctx.cfg, ctx.cfg["train"]
    train_rows, val_rows = ctx.rows(cfg["manifests"]["train"]), ctx.rows(cfg["manifests"]["val"])
    ctx.check_policy([cfg["manifests"]["train"], cfg["manifests"]["val"]])
    tgt, mask = targets_and_mask(train_rows)
    pos = (tgt * mask).sum(0)
    neg = ((1 - tgt) * mask).sum(0)
    pos_weight = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1.0, tc.get("max_pos_weight", 20.0)), dtype=torch.float32)
    LOG.info("train=%d val=%d known-positives=%s pos_weight=%s", len(train_rows), len(val_rows), pos.tolist(),
             pos_weight.tolist())
    model = build_encoder(ctx.mcfg["backbone"], len(ctx.labels), pretrained=ctx.mcfg.get("pretrained", True),
                          dropout=ctx.mcfg.get("dropout", 0.2)).to(ctx.device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 1e-4))
    epochs = int(tc["epochs"])
    loader = ctx.loader(train_rows, train=True)
    total = max(1, epochs * len(loader))
    warm = min(int(tc.get("warmup_iters", 200)), total // 5)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: (it + 1) / max(1, warm) if it < warm else 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=ctx.device.type == "cuda" and tc.get("amp", True))
    pw = pos_weight.to(ctx.device)
    best, best_epoch = -1.0, -1
    ckpt_dir = ctx.out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history, records = [], []
    vt, vm = targets_and_mask(val_rows)
    val_conditions = [r.get("weather_protocol", r["weather"]) for r in val_rows]
    missing = [lab for k, lab in enumerate(ctx.labels) if not ((vt[:, k] > 0.5) & (vm[:, k] > 0)).any()]
    if missing:
        hint = (("increase max_samples_per_manifest" if ctx.selection == "stratified"
                 else "increase max_samples_per_manifest or use pilot_selection: stratified") if ctx.limit
                else "the validation manifest itself has none: report it to the data owner")
        LOG.warning("validation has NO positive sample for %s: AP/recall of these labels cannot be monitored (%s)",
                    missing, hint)
    # ---- resume: full state + fingerprint of config and the data handoff (refused if they differ)
    resume_path, fp, start_epoch = ckpt_dir / "resume.pt", fingerprint(cfg), 0
    st = load_resume(resume_path, fp) if tc.get("resume") else None
    if st is not None:
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        best, best_epoch, history = st["best"], st["best_epoch"], st["history"]
        records = list(st.get("epoch_metrics", []))
        loader.generator.set_state(st["loader_rng"])
        set_rng_state(st["rng"])
        start_epoch = int(st["epoch"]) + 1
        LOG.info("resumed WeatherNet at epoch %d/%d (fingerprint %s)", start_epoch, epochs, fp[:12])
    for epoch in range(start_epoch, epochs):
        model.train()
        t0, run, nonfinite = time.time(), 0.0, 0
        for x, y, m, _ in loader:
            x, y, m = x.to(ctx.device), y.to(ctx.device), m.to(ctx.device)
            with torch.autocast(ctx.device.type, enabled=scaler.is_enabled()):
                loss = masked_bce(model(x).float(), y, m, pw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            li = loss.item()
            if math.isfinite(li):
                run += li
            else:
                nonfinite += 1
        train_s = time.time() - t0
        # monitoring only: raw sigmoid + fixed 0.5 threshold (calibration / thresholds run once, after training)
        met = epoch_monitor(ctx.logits(model, val_rows), vt, vm, ctx.labels, val_conditions)
        train_loss = run / max(1, len(loader) - nonfinite) if len(loader) > nonfinite else float("nan")
        sel = met["mAP"] if not np.isnan(met["mAP"]) else -train_loss
        improved = bool(sel > best)
        if improved:
            best, best_epoch = sel, epoch
            save_encoder(ckpt_dir / "best.pt", model, _meta(ctx, epoch))
        rec = {"epoch": epoch, "epochs": epochs,
               "train": {"loss": train_loss, "learning_rate": float(opt.param_groups[0]["lr"]), "time_s": train_s,
                         "nonfinite_batches": nonfinite, "n_images": len(train_rows)},
               "val": {"manifest": cfg["manifests"]["val"], **met},
               "time_s": time.time() - t0, "best_epoch": best_epoch, "is_best": improved}
        records = [r for r in records if r["epoch"] < epoch] + [rec]      # a re-run epoch replaces its old record
        history.append({"epoch": epoch, "train_loss": train_loss, "val_mAP": met["mAP"],
                        "val_macro_f1": met["macro_f1"], "time_s": rec["time_s"]})
        LOG.info(epoch_line(rec))
        # metric files first, then the resume state: a crash in between only repeats (and rewrites) this epoch
        write_epoch_metrics(ctx.out, records)
        save_atomic({"fingerprint": fp, "epoch": epoch, "model": model.state_dict(), "optimizer": opt.state_dict(),
                     "scheduler": sched.state_dict(), "scaler": scaler.state_dict(), "best": best,
                     "best_epoch": best_epoch, "history": history, "epoch_metrics": records,
                     "loader_rng": loader.generator.get_state(), "rng": rng_state()}, resume_path)
    write_epoch_metrics(ctx.out, records)
    write_json(ctx.out / "train_history.json", {
        "history": history, "best_epoch": best_epoch, "selected_by": "val mAP", "pilot": ctx.pilot,
        "epoch_metrics": [EPOCH_JSONL, EPOCH_CSV], "monitor_threshold": 0.5,
        "val_labels_without_positives": missing})
    return ckpt_dir / "best.pt"


# ------------------------------------------------------------------ per-epoch metric files
EPOCH_JSONL, EPOCH_CSV = "epoch_metrics.jsonl", "epoch_metrics.csv"
CSV_FIELDS = ["epoch", "split", "label", "metric", "value"]
_PER_LABEL = ("ap", "precision", "recall", "f1", "auroc", "ece", "brier", "n_pos", "n_known")
_AGGREGATE = ("mAP", "macro_f1", "exact_match", "subset_accuracy", "ece_mean", "brier_mean", "n_images")


def _num(v):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else v


def tidy_rows(rec: dict) -> list[dict]:
    """One epoch record -> long/tidy rows (epoch, split, label, metric, value); label '_all' = aggregate,
    label 'rain+fog' / 'snow+fog' = mixed-weather rows."""
    e, out = rec["epoch"], []
    for k in ("loss", "learning_rate", "time_s", "nonfinite_batches"):
        out.append({"epoch": e, "split": "train", "label": "_all", "metric": k, "value": rec["train"][k]})
    v = rec["val"]
    for k in _AGGREGATE:
        out.append({"epoch": e, "split": "val", "label": "_all", "metric": k, "value": v.get(k)})
    for lab, m in v["per_label"].items():
        for k in _PER_LABEL:
            out.append({"epoch": e, "split": "val", "label": lab, "metric": k, "value": m.get(k)})
    for cond, m in v.get("mixed_weather", {}).items():
        for k in ("n", "exact_match", "subset_accuracy", "both_label_recall"):
            out.append({"epoch": e, "split": "val", "label": cond, "metric": k, "value": m.get(k)})
        for lab, r in m.get("label_recall", {}).items():
            out.append({"epoch": e, "split": "val", "label": cond, "metric": f"recall_{lab}", "value": r})
    for r in out:
        r["value"] = _num(r["value"])
    return out


def _atomic_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _json_clean(obj):
    """NaN / Inf -> null, so the JSONL stays strict JSON."""
    return json.loads(json.dumps(obj, default=float), parse_constant=lambda _c: None)


def write_epoch_metrics(out: Path, records: list[dict]) -> None:
    """Rewrite both files from the full list of epoch records (atomic replace): a resumed run never duplicates an
    epoch, and an interrupted write never leaves half a file."""
    out.mkdir(parents=True, exist_ok=True)
    _atomic_text(out / EPOCH_JSONL, "".join(json.dumps(_json_clean(r)) + "\n" for r in records))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    w.writeheader()
    for r in records:
        w.writerows(tidy_rows(r))
    _atomic_text(out / EPOCH_CSV, buf.getvalue())


def epoch_line(rec: dict) -> str:
    """epoch=03/20 loss=... val_mAP=... macro_F1=... fog_AP=... fog_R=... ECE=... time=..."""
    def f(x):
        return "nan" if x is None or not math.isfinite(x) else f"{x:.4f}"

    v, fog = rec["val"], rec["val"]["per_label"].get("fog", {})
    w = max(2, len(str(rec["epochs"])))
    line = (f"epoch={rec['epoch'] + 1:0{w}d}/{rec['epochs']:0{w}d} loss={f(rec['train']['loss'])} "
            f"val_mAP={f(v['mAP'])} macro_F1={f(v['macro_f1'])} fog_AP={f(fog.get('ap'))} "
            f"fog_R={f(fog.get('recall'))} ECE={f(v['ece_mean'])} lr={rec['train']['learning_rate']:.2e} "
            f"time={rec['time_s']:.1f}s")
    if rec["train"]["nonfinite_batches"]:
        line += f" NONFINITE_BATCHES={rec['train']['nonfinite_batches']}"
    return line + (" *best" if rec["is_best"] else "")


def _meta(ctx: WeatherContext, epoch: int) -> dict:
    return {"backbone": ctx.mcfg["backbone"], "weather_labels": ctx.labels, "image_hw": list(ctx.mcfg["image_hw"]),
            "normalize": "imagenet", "resize": "bilinear_squash", "epoch": epoch, "pilot": ctx.pilot,
            "data": ctx.release.as_input_artifact()}


def calibrate_and_evaluate(ctx: WeatherContext, ckpt: Path) -> dict:
    model, meta = load_encoder(ckpt)
    model.to(ctx.device)
    val_name = ctx.cfg["manifests"]["val"]
    val_rows = ctx.rows(val_name)
    z = ctx.logits(model, val_rows)
    t, m = targets_and_mask(val_rows)
    params = calibration_params(ctx.cfg)
    cal = calibrate(z, t, m, ctx.labels, params)
    bad = invalid_labels(cal)
    base = {"method": CALIBRATION_METHOD, "schema_version": 2, "fitted_on": val_name, "labels": ctx.labels,
            "mapping": "p = clip(sigmoid(a * (logit - mean) / std + b), probability_epsilon, 1 - probability_epsilon)",
            "params": params, "platt": cal, "valid": not bad, "invalid_labels": bad, "pilot": ctx.pilot,
            "smoke": ctx.smoke}
    if bad and not ctx.smoke:
        # stop BEFORE any usable artifact exists; the diagnostics stay next to the run (never in artifact/)
        # an older artifact/ in this folder is NOT deleted: require_valid_calibration refuses it while this file exists
        ctx.out.mkdir(parents=True, exist_ok=True)
        write_json(ctx.out / REJECTED_CALIBRATION, base)
        raise CalibrationError(
            f"weather calibration rejected for {sorted(bad)}: {bad}. Diagnostics: "
            f"{ctx.out / REJECTED_CALIBRATION}. Nothing was frozen or released. Fix the validation "
            "data (every label needs known positives and negatives) or the calibration parameters, then start a "
            "NEW run (pilot: run_pilot.sh --name <new>).")
    if bad:      # smoke fixture only (never uploaded): unfitted labels get the raw sigmoid, recorded explicitly
        for name in bad:
            cal[name]["applied"] = "raw_sigmoid (smoke only; refused for any other artifact)"
    eps = params["probability_epsilon"]
    probs = apply_calibration(z, cal, ctx.labels, eps, allow_unfitted=ctx.smoke)
    thr_details: dict = {}
    thr = choose_thresholds(probs, t, m, ctx.labels, thr_details)
    calib = {**base, "thresholds": thr, "threshold_diagnostics": thr_details,
             "threshold_rule": "max F1 on validation known labels; candidates = midpoints of the distinct calibrated "
                               "validation scores + the lowest score (ties -> lowest threshold)"}
    ctx.artifact.mkdir(parents=True, exist_ok=True)
    # freeze: the artifact checkpoint is written once and its hash recorded
    enc_path = ctx.artifact / "weather_encoder.pt"
    save_encoder(enc_path, model.cpu(), {**meta, "calibration": calib})
    model.to(ctx.device)
    write_json(ctx.artifact / "weather_calibration.json", {**calib, "encoder_sha256": sha256_file(enc_path)})
    if not bad:
        # only a calibration that succeeded (every label fitted) clears the rejection of an earlier attempt
        (ctx.out / REJECTED_CALIBRATION).unlink(missing_ok=True)
    rows_out, report = [], {}
    optional = [m for m in ctx.cfg["evaluate"].get("optional_test", []) if ctx.release.has_manifest(m)]
    for role, names in (("val", [val_name]), ("test", list(ctx.cfg["evaluate"]["test"]) + optional)):
        for name in names:
            rows = ctx.rows(name)
            if not rows:
                continue
            zz = z if name == val_name else ctx.logits(model, rows)
            p = apply_calibration(zz, cal, ctx.labels, eps, allow_unfitted=ctx.smoke)
            tt, mm = targets_and_mask(rows)
            met = weather_validation_report(p, tt, mm, ctx.labels, thr, [r["weather_protocol"] for r in rows])
            report[name] = {"role": role, **met}
            for lab, v in met["per_label"].items():
                rows_out.append({"role": role, "manifest": name, "label": lab, **v})
            rows_out.append({"role": role, "manifest": name, "label": "_summary", "n_known": met["n_images"],
                             "n_pos": met["n_fully_known"], "precision": None, "recall": None,
                             "f1": met["macro_f1"], "ap": met["mAP"], "threshold": None,
                             "exact_match": met["exact_match"]})
    path = ctx.artifact / "weather_metrics.csv"
    fields = ["role", "manifest", "label", "n_known", "n_pos", "precision", "recall", "f1", "ap", "threshold",
              "exact_match"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows_out:
            w.writerow({k: r.get(k) for k in fields})
    write_json(ctx.artifact / "weather_validation_report.json",
               {"labels": ctx.labels, "selected_on": val_name, "thresholds": thr, "manifests": report})
    LOG.info("weather metrics -> %s", path)
    return calib


def cache_probabilities(ctx: WeatherContext) -> Path:
    enc_path = ctx.artifact / "weather_encoder.pt"
    calib = read_json(ctx.artifact / "weather_calibration.json")
    require_valid_calibration(ctx, calib)
    if sha256_file(enc_path) != calib["encoder_sha256"]:
        raise RuntimeError("weather encoder changed after calibration/freezing")
    model, _ = load_encoder(enc_path)
    model.to(ctx.device)
    ctx.check_policy([n for n in ctx.cfg["cache"]["manifests"] if n.startswith(("student_", "weather_multilabel_"))])
    root = ctx.artifact / "weather_probabilities" / ctx.release.manifest_version
    index = {}
    for name in ctx.cfg["cache"]["manifests"]:
        rows = ctx.rows(name)
        z = ctx.logits(model, rows)
        p = apply_calibration(z, calib["platt"], ctx.labels, calib["params"]["probability_epsilon"],
                              allow_unfitted=ctx.smoke)
        save_weather_cache(root / f"{name}.npz", [r["sample_id"] for r in rows], p, z, ctx.labels)
        index[name] = {"n_images": len(rows), "manifest_sha256": ctx.release.manifest_sha256(name),
                       "limited_to": ctx.limit}
        LOG.info("cached weather probabilities for %s (%d)", name, len(rows))
    write_json(root / "index.json", {"manifests": index, "encoder_sha256": calib["encoder_sha256"],
                                     "labels": ctx.labels, "data": ctx.release.as_input_artifact(),
                                     "probabilities": "calibrated (weather_calibration.json)"})
    return root


def require_valid_calibration(ctx: WeatherContext, calib: dict) -> None:
    """Caches, releases and handoffs only from a calibration of the current method with every label fitted
    (a smoke fixture may lack a label; smoke artifacts are never uploaded).  The LATEST calibration of this output
    folder must not have been rejected: an older artifact/ left in the folder is refused, never reused."""
    rejected = ctx.out / REJECTED_CALIBRATION
    if rejected.exists():
        raise CalibrationError(
            f"the latest weather calibration in {ctx.out} was REJECTED (diagnostics: {rejected}); the artifact/ in "
            "this folder is from an earlier run and must not be cached, released, uploaded or handed off. Re-run "
            "training + calibration successfully in a new, clean output folder (pilot: run_pilot.sh --name <new>; "
            "full run: run_real.sh --new-run).")
    if calib.get("method") != CALIBRATION_METHOD:
        raise CalibrationError(f"weather_calibration.json uses {calib.get('method')!r}, not {CALIBRATION_METHOD!r}: "
                               "re-run train_weather.py with the current code (old artifacts are not reused)")
    if not calib.get("valid") and not ctx.smoke:
        raise CalibrationError(f"weather_calibration.json is not valid: {calib.get('invalid_labels')}")


def check_probability_coverage(ctx: WeatherContext) -> dict:
    """Every cached manifest holds exactly its rows (same order), 4 probabilities each, from the frozen encoder."""
    from wkd_data.caches import load_weather_cache

    root = ctx.artifact / "weather_probabilities" / ctx.release.manifest_version
    index = read_json(root / "index.json")
    calib = read_json(ctx.artifact / "weather_calibration.json")
    require_valid_calibration(ctx, calib)
    if index.get("encoder_sha256") != calib["encoder_sha256"]:
        raise RuntimeError("probability caches were written by another encoder")
    out = {}
    for name in ctx.cfg["cache"]["manifests"]:
        c = load_weather_cache(root / f"{name}.npz")
        ids = [r["sample_id"] for r in ctx.rows(name)]
        if [str(x) for x in c["sample_ids"]] != ids:
            raise RuntimeError(f"weather cache {name} does not cover exactly the manifest rows")
        if c["probs"].shape != (len(ids), len(ctx.labels)) or list(c["labels"]) != ctx.labels:
            raise RuntimeError(f"weather cache {name}: shape {c['probs'].shape} / labels {c['labels']} != {ctx.labels}")
        if index["manifests"][name]["manifest_sha256"] != ctx.release.manifest_sha256(name):
            raise RuntimeError(f"weather cache {name} was built from a different manifest")
        out[name] = len(ids)
    return out


def refuse_pilot(ctx: WeatherContext, what: str) -> None:
    """Pilot output is local only.  Refused by the config flag AND by the marks the pilot left in its artifact
    (``weather_calibration.json`` ``pilot: true``, ``release.json`` ``is_pilot: true``), so dropping ``pilot: true``
    from a config does not get a pilot artifact through."""
    marks = []
    if ctx.pilot:
        marks.append("config pilot: true")
    for f in ("weather_calibration.json", "release.json"):
        p = ctx.artifact / f
        if p.exists():
            d = read_json(p)
            if d.get("pilot") or d.get("is_pilot"):
                marks.append(f"{f} is marked pilot")
    if marks:
        raise PilotArtifactError(f"pilot artifacts must not {what} ({'; '.join(marks)})")


def write_weather_release(ctx: WeatherContext) -> dict:
    refuse_pilot(ctx, "be uploaded")
    for f in ("weather_encoder.pt", "weather_calibration.json", "weather_metrics.csv", "weather_validation_report.json"):
        if not (ctx.artifact / f).exists():
            raise RuntimeError(f"{f} missing")
    check_probability_coverage(ctx)
    calib = read_json(ctx.artifact / "weather_calibration.json")
    rel = build_release(
        "weather_encoder", ctx.cfg["artifact"]["version"], [ctx.release.as_input_artifact()],
        config_sha256(ctx.cfg), int(ctx.cfg["seed"]), source_dir=Path(__file__).parent,
        class_map_version=ctx.release.class_map["version"],
        extra={"protocol": ctx.protocol, "strict_source_isolation": ctx.strict, "model_name": "WeatherNet",
               "loss": "BCEWithLogits", "frozen": True,
               "artifact_path": ctx.cfg["artifact"]["path_in_repo"], "encoder_sha256": calib["encoder_sha256"],
               "backbone": ctx.mcfg["backbone"], "weather_labels": ctx.labels,
               "weather_probabilities_manifest_version": ctx.release.manifest_version,
               "weather_probabilities_manifests": ctx.cfg["cache"]["manifests"], "is_smoke": ctx.smoke,
               "is_pilot": False},
    )
    write_release(ctx.artifact / "release.json", rel)
    return rel


# ------------------------------------------------------------------ pilot (local only)
def write_pilot_release(ctx: WeatherContext) -> dict:
    """Local release.json of a pilot, marked ``is_pilot: true`` (upload_artifacts.py / publish_handoff.py refuse it)."""
    if not ctx.pilot:
        raise RuntimeError("write_pilot_release is only for pilot: true configs")
    calib = read_json(ctx.artifact / "weather_calibration.json")
    rel = build_release(
        "weather_encoder", f"{ctx.cfg['artifact']['version']}-pilot", [ctx.release.as_input_artifact()],
        config_sha256(ctx.cfg), int(ctx.cfg["seed"]), source_dir=Path(__file__).parent,
        class_map_version=ctx.release.class_map["version"],
        extra={"protocol": ctx.protocol, "model_name": "WeatherNet", "loss": "BCEWithLogits", "frozen": False,
               "encoder_sha256": calib["encoder_sha256"], "backbone": ctx.mcfg["backbone"],
               "weather_labels": ctx.labels, "is_smoke": ctx.smoke, "is_pilot": True,
               "max_samples_per_manifest": ctx.limit, "pilot_selection": ctx.selection,
               "note": "PILOT: local only, never uploaded, never handed off, not a research result"},
    )
    write_release(ctx.artifact / "release.json", rel)
    return rel


def pilot_report(ctx: WeatherContext) -> dict:
    """Technical pass / fail of a pilot (plan section 8), from train/validation only (no test manifest is read)."""
    path = ctx.out / EPOCH_JSONL
    records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x] if path.exists() else []
    epochs = int(ctx.cfg["train"]["epochs"])
    losses = [r["train"]["loss"] for r in records]
    finite = bool(records) and all(x is not None and math.isfinite(x) for x in losses) and not any(
        r["train"]["nonfinite_batches"] for r in records)
    val = records[-1]["val"]["per_label"] if records else {}
    no_pos = [lab for lab in ctx.labels if not (val.get(lab) or {}).get("n_pos")]
    rel = ctx.artifact / "release.json"
    cal_path = ctx.artifact / "weather_calibration.json"
    cal = read_json(cal_path) if cal_path.exists() else {}
    checks = {
        "images_decoded_and_trained": bool(records),
        "epoch_metrics_every_epoch": [r["epoch"] for r in records] == list(range(epochs)),
        "loss_finite": finite,
        "loss_not_increasing": finite and losses[-1] <= losses[0],
        "every_label_has_val_positives": bool(records) and not no_pos,
        "marked_local_only": rel.exists() and bool(read_json(rel).get("is_pilot")),
        "calibration_valid": cal.get("method") == CALIBRATION_METHOD and cal.get("valid") is True,
    }
    rep = {"pilot": True, "passed": all(checks.values()), "checks": checks, "val_labels_without_positives": no_pos,
           "calibration_invalid_labels": cal.get("invalid_labels") if cal else "weather_calibration.json missing",
           "epochs": epochs, "best_epoch": records[-1]["best_epoch"] if records else None,
           "n_train": records[-1]["train"]["n_images"] if records else 0,
           "n_val": records[-1]["val"]["n_images"] if records else 0,
           "max_samples_per_manifest": ctx.limit, "pilot_selection": ctx.selection,
           "files": [EPOCH_JSONL, EPOCH_CSV, "train_history.json", "artifact/weather_validation_report.json",
                     "artifact/release.json", "artifact/weather_calibration.json"],
           "rule": "tune only on train/validation; final results come from the full run + fixed evaluation protocol"}
    write_json(ctx.out / "pilot_report.json", rep)
    return rep
