"""Frozen pipeline configuration (config/pipeline.json) and its checks against the experiment record.

`load_config()` refuses to return a configuration whose model settings differ from the frozen
experimental record in experiments/2026-12-optimisation/results/frozen_candidates.json, or whose
record files have changed since they were frozen. The checks need no dataset.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "pipeline.json"


class FrozenConfigError(RuntimeError):
    """The configuration does not match the frozen experimental record."""


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def params_hash(params: dict) -> str:
    """Hash of a parameter dictionary, independent of key order."""
    return hashlib.sha256(json.dumps(params, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def experiment_dir(cfg: dict) -> Path:
    return ROOT / cfg["experiment"]["folder"]


def frozen_candidates(cfg: dict) -> dict:
    """The frozen candidate list, after checking both record hashes."""
    results = experiment_dir(cfg) / "results"
    rules, frozen = results / "selection_rules.json", results / "frozen_candidates.json"
    if sha256_file(rules) != cfg["experiment"]["selection_rules_sha256"]:
        raise FrozenConfigError(f"{rules} changed after the selection rules were frozen")
    if sha256_file(frozen) != cfg["experiment"]["frozen_candidates_sha256"]:
        raise FrozenConfigError(f"{frozen} changed after the candidates were frozen")
    data = json.loads(frozen.read_text())
    if data["selection_rules_sha256"] != cfg["experiment"]["selection_rules_sha256"]:
        raise FrozenConfigError("frozen_candidates.json refers to different selection rules")
    return data


def verify_model_config(cfg: dict) -> None:
    """Check every model setting against the frozen experimental record. Raises FrozenConfigError."""
    cands = frozen_candidates(cfg)["candidates"]
    models = cfg["models"]
    for key, model in models.items():
        cand = cands.get(model["frozen_candidate"])
        if cand is None:
            raise FrozenConfigError(f"{key}: frozen candidate {model['frozen_candidate']!r} is not in the record")
        for name in model.get("frozen_keys", []):
            if model["params"][name] != cand["config"][name]:
                raise FrozenConfigError(f"{key}.{name} = {model['params'][name]!r}, frozen value {cand['config'][name]!r}")
    # Settings the experiment fixed in code rather than in frozen_candidates.json
    # (experiments/2026-12-optimisation/scripts/14_compare.py rf_make and lr_make).
    fixed = {
        "rf": {"n_estimators": 150, "min_samples_split": 8, "random_state": 42, "n_jobs": -1},
        "lr": {"C": cands["lr_prod"]["config"]["C"], "max_iter": 1000, "random_state": 42},
    }
    for key, want in fixed.items():
        for name, value in want.items():
            if models[key]["params"][name] != value:
                raise FrozenConfigError(f"{key}.{name} = {models[key]['params'][name]!r}, experiment used {value!r}")
    extra = set(models["rf"]["params"]) - set(fixed["rf"]) - set(models["rf"]["frozen_keys"])
    if extra:
        raise FrozenConfigError(f"rf has settings the experiment did not use: {sorted(extra)}")
    if set(models["gam"]["params"]) != set(models["gam"]["frozen_keys"]):
        raise FrozenConfigError("gam params must be exactly its frozen keys")


@lru_cache(maxsize=1)
def _load(path: str) -> str:
    return Path(path).read_text()


def load_config(path: str | Path = CONFIG_PATH, verify: bool = True) -> dict:
    cfg = json.loads(_load(str(path)))
    if verify:
        verify_model_config(cfg)
    return cfg
