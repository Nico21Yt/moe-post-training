from __future__ import annotations

import copy
from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    required = {"run", "model", "data", "routing", "output"}
    missing = required.difference(cfg)
    if missing:
        raise ValueError(f"Missing config sections: {sorted(missing)}")
    cfg = copy.deepcopy(cfg)
    cfg["_config_path"] = str(Path(path).resolve())
    return cfg


def results_root(cfg: dict) -> Path:
    return Path(cfg["output"]["results_dir"]).expanduser().resolve() / cfg["run"]["id"]

