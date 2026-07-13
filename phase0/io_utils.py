from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import SCHEMA_VERSION


def atomic_json(path: str | Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        os.replace(tmp, path)
    except Exception:
        os.unlink(tmp)
        raise


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path: str | Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fieldnames is None:
        raise ValueError("fieldnames required for empty CSV")
    fields = fieldnames or list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def write_parquet(path: str | Path, rows: list[dict]) -> None:
    import pandas as pd
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def config_digest(cfg: dict) -> str:
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return hashlib.sha256(json.dumps(clean, sort_keys=True).encode()).hexdigest()


def environment_manifest(allocation: dict, cfg: dict, transformers_version: str) -> dict:
    import torch
    import datasets
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        revision = None
    return {
        "schema_version": SCHEMA_VERSION, "run_id": cfg["run"]["id"], "config_sha256": config_digest(cfg),
        "python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
        "transformers": transformers_version, "datasets": datasets.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "git_revision": revision, **allocation,
    }


def environment_manifest_path(root: Path, stage: str) -> Path:
    job = os.environ.get("SLURM_JOB_ID", "local")
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    suffix = f"_{task}" if task is not None else ""
    return root / "manifests" / f"environment_{stage}_{job}{suffix}.json"


def safe_float(value):
    if value is None or not np.isfinite(value):
        return None
    return float(value)
