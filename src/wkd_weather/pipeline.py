"""WeatherNet stages (protocol v4): train → calibrate (val) → validation report → freeze → cache probabilities → release.

Trained on ``weather_multilabel_{train,val}`` (= the student distribution of data-v4), 4 independent logits
[benign, rain, fog, snow].  Only student-branch sources are accepted; ``undefined`` never enters train/val.
"""
from __future__ import annotations

import csv
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from wkd_data.caches import save_weather_cache
from wkd_data.config import config_sha256
from wkd_data.constants import CLASS_MAP_VERSION, POOL_BRANCH, PROTOCOL_VERSION

TEACHER_POOLS = [p for p, b in POOL_BRANCH.items() if b == "teacher"]
from wkd_data.reader import DataRelease
from wkd_data.release import build_release, write_release
from wkd_data.resume import fingerprint, load_resume, rng_state, save_atomic, set_rng_state
from wkd_data.utils import read_json, sha256_file, write_json

from .calib import apply_calibration, calibrate, choose_thresholds, multilabel_metrics, weather_validation_report
from .data import WeatherDataset, targets_and_mask
from .model import build_encoder, load_encoder, masked_bce, save_encoder

LOG = logging.getLogger("wkd.weather")
TEST_PREFIXES = ("bdd_test", "bdd_real_fog_test", "acdc", "synthetic_", "undefined_weather")
OOD_MANIFEST = "undefined_weather_ood_test"


class PolicyError(RuntimeError):
    pass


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
    if any(OOD_MANIFEST in n for n in names):
        raise PolicyError(f"{OOD_MANIFEST} must not be used for training, calibration or normal weather metrics")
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
        self.release.check_compat(CLASS_MAP_VERSION, allow_fixture=self.smoke)
        self.strict = bool(cfg.get("policy", {}).get("strict_source_isolation", True))
        self.labels = self.release.weather_labels
        self.out = Path(cfg["output"]["path"])
        self.artifact = self.out / "artifact"
        self.limit = cfg.get("max_samples_per_manifest")
        self.device = device_of(cfg["train"].get("device", "auto"))
        self.mcfg = cfg["model"]

    def rows(self, name: str) -> list[dict]:
        return self.release.manifest(name, limit=self.limit)

    def check_policy(self, names: list[str]) -> None:
        """Only student-branch sources (strict isolation) and no undefined in training / calibration manifests."""
        manifests = {n: self.rows(n) for n in names}
        check_no_undefined(manifests)
        if self.strict:
            teacher_ids = set().union(*[self.release.partition_source_ids(p) for p in TEACHER_POOLS])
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
    history = []
    vt, vm = targets_and_mask(val_rows)
    # ---- resume: full state + fingerprint of config and the data handoff (refused if they differ)
    resume_path, fp, start_epoch = ckpt_dir / "resume.pt", fingerprint(cfg), 0
    st = load_resume(resume_path, fp) if tc.get("resume") else None
    if st is not None:
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        best, best_epoch, history = st["best"], st["best_epoch"], st["history"]
        loader.generator.set_state(st["loader_rng"])
        set_rng_state(st["rng"])
        start_epoch = int(st["epoch"]) + 1
        LOG.info("resumed WeatherNet at epoch %d/%d (fingerprint %s)", start_epoch, epochs, fp[:12])
    for epoch in range(start_epoch, epochs):
        model.train()
        t0, run = time.time(), 0.0
        for x, y, m, _ in loader:
            x, y, m = x.to(ctx.device), y.to(ctx.device), m.to(ctx.device)
            with torch.autocast(ctx.device.type, enabled=scaler.is_enabled()):
                loss = masked_bce(model(x).float(), y, m, pw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
        z = ctx.logits(model, val_rows)
        probs = 1 / (1 + np.exp(-z))
        met = multilabel_metrics(probs, vt, vm, ctx.labels, {n: 0.5 for n in ctx.labels})
        sel = met["mAP"] if not np.isnan(met["mAP"]) else -run
        history.append({"epoch": epoch, "train_loss": run / max(1, len(loader)), "val_mAP": met["mAP"],
                        "val_macro_f1": met["macro_f1"], "time_s": time.time() - t0})
        LOG.info("epoch %d %s", epoch, history[-1])
        if sel > best:
            best, best_epoch = sel, epoch
            save_encoder(ckpt_dir / "best.pt", model, _meta(ctx, epoch))
        save_atomic({"fingerprint": fp, "epoch": epoch, "model": model.state_dict(), "optimizer": opt.state_dict(),
                     "scheduler": sched.state_dict(), "scaler": scaler.state_dict(), "best": best,
                     "best_epoch": best_epoch, "history": history, "loader_rng": loader.generator.get_state(),
                     "rng": rng_state()}, resume_path)
    write_json(ctx.out / "train_history.json", {"history": history, "best_epoch": best_epoch, "selected_by": "val mAP"})
    return ckpt_dir / "best.pt"


def _meta(ctx: WeatherContext, epoch: int) -> dict:
    return {"backbone": ctx.mcfg["backbone"], "weather_labels": ctx.labels, "image_hw": list(ctx.mcfg["image_hw"]),
            "normalize": "imagenet", "resize": "bilinear_squash", "epoch": epoch,
            "data": ctx.release.as_input_artifact()}


def calibrate_and_evaluate(ctx: WeatherContext, ckpt: Path) -> dict:
    model, meta = load_encoder(ckpt)
    model.to(ctx.device)
    val_name = ctx.cfg["manifests"]["val"]
    val_rows = ctx.rows(val_name)
    z = ctx.logits(model, val_rows)
    t, m = targets_and_mask(val_rows)
    cal = calibrate(z, t, m, ctx.labels)
    probs = apply_calibration(z, cal, ctx.labels)
    thr = choose_thresholds(probs, t, m, ctx.labels)
    calib = {"method": "per_label_platt_on_logits", "fitted_on": val_name, "labels": ctx.labels,
             "platt": cal, "thresholds": thr, "threshold_rule": "max F1 on validation known labels"}
    ctx.artifact.mkdir(parents=True, exist_ok=True)
    # freeze: the artifact checkpoint is written once and its hash recorded
    enc_path = ctx.artifact / "weather_encoder.pt"
    save_encoder(enc_path, model.cpu(), {**meta, "calibration": calib})
    model.to(ctx.device)
    write_json(ctx.artifact / "weather_calibration.json", {**calib, "encoder_sha256": sha256_file(enc_path)})
    rows_out, report = [], {}
    optional = [m for m in ctx.cfg["evaluate"].get("optional_test", []) if ctx.release.has_manifest(m)]
    for role, names in (("val", [val_name]), ("test", list(ctx.cfg["evaluate"]["test"]) + optional)):
        for name in names:
            rows = ctx.rows(name)
            if not rows:
                continue
            zz = z if name == val_name else ctx.logits(model, rows)
            p = apply_calibration(zz, cal, ctx.labels)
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
        p = apply_calibration(z, calib["platt"], ctx.labels)
        save_weather_cache(root / f"{name}.npz", [r["sample_id"] for r in rows], p, z, ctx.labels)
        index[name] = {"n_images": len(rows), "manifest_sha256": ctx.release.manifest_sha256(name),
                       "limited_to": ctx.limit}
        LOG.info("cached weather probabilities for %s (%d)", name, len(rows))
    write_json(root / "index.json", {"manifests": index, "encoder_sha256": calib["encoder_sha256"],
                                     "labels": ctx.labels, "data": ctx.release.as_input_artifact(),
                                     "probabilities": "calibrated (weather_calibration.json)"})
    return root


def check_probability_coverage(ctx: WeatherContext) -> dict:
    """Every cached manifest holds exactly its rows (same order), 4 probabilities each, from the frozen encoder."""
    from wkd_data.caches import load_weather_cache

    root = ctx.artifact / "weather_probabilities" / ctx.release.manifest_version
    index = read_json(root / "index.json")
    calib = read_json(ctx.artifact / "weather_calibration.json")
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


def write_weather_release(ctx: WeatherContext) -> dict:
    for f in ("weather_encoder.pt", "weather_calibration.json", "weather_metrics.csv", "weather_validation_report.json"):
        if not (ctx.artifact / f).exists():
            raise RuntimeError(f"{f} missing")
    check_probability_coverage(ctx)
    calib = read_json(ctx.artifact / "weather_calibration.json")
    rel = build_release(
        "weather_encoder", ctx.cfg["artifact"]["version"], [ctx.release.as_input_artifact()],
        config_sha256(ctx.cfg), int(ctx.cfg["seed"]), source_dir=Path(__file__).parent,
        class_map_version=CLASS_MAP_VERSION,
        extra={"protocol": PROTOCOL_VERSION, "strict_source_isolation": ctx.strict, "model_name": "WeatherNet",
               "loss": "BCEWithLogits", "frozen": True,
               "artifact_path": ctx.cfg["artifact"]["path_in_repo"], "encoder_sha256": calib["encoder_sha256"],
               "backbone": ctx.mcfg["backbone"], "weather_labels": ctx.labels,
               "weather_probabilities_manifest_version": ctx.release.manifest_version,
               "weather_probabilities_manifests": ctx.cfg["cache"]["manifests"], "is_smoke": ctx.smoke},
    )
    write_release(ctx.artifact / "release.json", rel)
    return rel
