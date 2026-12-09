"""Shared CLI bootstrap for the weather scripts."""
from __future__ import annotations

import argparse

from wkd_data.config import add_common_args, resolve_config
from wkd_data.utils import seed_everything, setup_logging


def parse(doc: str, extra=None) -> dict:
    ap = add_common_args(argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter))
    if extra:
        extra(ap)
    args = ap.parse_args()
    setup_logging()
    cfg = resolve_config(args)
    apply_pilot_train(cfg, args.set)
    seed_everything(int(cfg["seed"]))
    cfg["_args"] = vars(args)
    return cfg


def apply_pilot_train(cfg: dict, sets: list[str]) -> dict:
    """Pilot configs pin their own small train settings: re-applied after the GPU profile overlay, but an explicit
    ``--set train.<key>=...`` still wins (that is how a pilot sweep changes them)."""
    if not cfg.get("pilot"):
        return cfg
    explicit = {s.split("=", 1)[0].strip() for s in sets or []}
    for k, v in (cfg.get("pilot_train") or {}).items():
        if f"train.{k}" not in explicit:
            cfg.setdefault("train", {})[k] = v
    return cfg
