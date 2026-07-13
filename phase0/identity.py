from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import SCHEMA_VERSION
from .io_utils import config_digest


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def expected_run_identity(cfg: dict) -> dict:
    revisions = {key: value["revision"] for key, value in cfg["data"]["datasets"].items()}
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": cfg["run"]["id"],
        "config_sha256": config_digest(cfg),
        "model_name": cfg["model"]["name"],
        "model_commit": cfg["model"]["revision"],
        "dataset_revisions": revisions,
        "reference_dataset": cfg["data"]["reference"]["name"],
        "reference_revision": cfg["data"]["reference"]["revision"],
        "reference_sampling_policy": cfg["data"]["reference"]["sampling_policy"],
    }


def ensure_immutable_run_metadata(root: Path, cfg: dict) -> dict:
    expected = expected_run_identity(cfg)
    path = root / "manifests" / "run_identity.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        observed = json.loads(path.read_text())
        if observed != expected:
            raise RuntimeError(f"Immutable run identity mismatch at {path}: observed={observed}, expected={expected}")
    else:
        # Exclusive creation prevents concurrent array tasks from replacing an
        # identity established by another configuration.
        try:
            with open(path, "x", encoding="utf-8") as handle:
                json.dump(expected, handle, indent=2, sort_keys=True)
        except FileExistsError:
            observed = json.loads(path.read_text())
            if observed != expected:
                raise RuntimeError(f"Concurrent immutable run identity mismatch at {path}")
    config_copy = path.parent / "run_config.yaml"
    source = Path(cfg["_config_path"])
    if config_copy.exists():
        if config_copy.read_bytes() != source.read_bytes():
            raise RuntimeError(f"Immutable run configuration text mismatch at {config_copy}")
    else:
        try:
            with open(config_copy, "xb") as handle:
                handle.write(source.read_bytes())
        except FileExistsError:
            if config_copy.read_bytes() != source.read_bytes():
                raise RuntimeError(f"Concurrent immutable run configuration mismatch at {config_copy}")
    return expected


def validate_resolved_model_commit(cfg: dict, resolved: str | None) -> str:
    expected = cfg["model"]["revision"]
    if resolved != expected:
        raise RuntimeError(f"Resolved model commit mismatch: expected {expected}, observed {resolved}")
    return expected


def build_artifact_hashes(paths: list[Path]) -> dict[str, str]:
    return {path.name: sha256_file(path) for path in paths}


def validate_artifact_hashes(directory: Path, hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        path = directory / name
        if not path.is_file():
            raise RuntimeError(f"Required artifact is missing: {path}")
        observed = sha256_file(path)
        if observed != expected:
            raise RuntimeError(f"Artifact digest mismatch for {path}: {observed} != {expected}")
