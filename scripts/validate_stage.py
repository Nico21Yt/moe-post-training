#!/usr/bin/env python
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from phase0.config import load_config, results_root
from phase0.identity import ensure_immutable_run_metadata
from phase0.resume import validate_reference_outputs, validate_target_outputs

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--stage",required=True,choices=["smoke","invariance","small","reference","target"])
    ap.add_argument("--path"); args=ap.parse_args(); cfg=load_config(args.config); root=results_root(cfg)
    identity=ensure_immutable_run_metadata(root,cfg)
    if args.stage in {"smoke","invariance","small"}:
        default={"smoke":root/"smoke"/"_SUCCESS.json","invariance":root/"small"/"invariance_SUCCESS.json","small":root/"small"/"_SUCCESS.json"}[args.stage]
        path=Path(args.path) if args.path else default; marker=json.loads(path.read_text())
        if marker.get("schema_version")!="phase0.v2": raise RuntimeError(f"Stale {args.stage} schema")
        if args.stage!="small":
            if marker.get("config_sha256")!=identity["config_sha256"] or marker.get("model_commit")!=identity["model_commit"]:
                raise RuntimeError(f"Stale {args.stage} identity")
        else:
            if marker.get("config_sha256")!=identity["config_sha256"] or marker.get("model_commit")!=identity["model_commit"]:
                raise RuntimeError("Stale small-stage identity")
        return
    if args.stage=="reference":
        path=Path(args.path) if args.path else root/"reference"/"_SUCCESS.json"; marker=json.loads(path.read_text())
        expected={"run_id":cfg["run"]["id"],"config_sha256":identity["config_sha256"],"model_commit":identity["model_commit"],
            "reference_revision":identity["reference_revision"],"sampling_policy":identity["reference_sampling_policy"],
            "count":cfg["data"]["reference"]["count"],"num_layers":cfg["routing"]["num_layers"],"num_experts":cfg["routing"]["num_experts"]}
        validate_reference_outputs(root/"reference",marker,expected); return
    path=Path(args.path); marker=json.loads((path/"_SUCCESS.json").read_text())
    expected={key:marker[key] for key in ("run_id","config_sha256","model_commit","dataset_revision","reference_identity",
        "selected_sample_ids_sha256","included_sample_ids_sha256","requested_examples","num_included_examples","answer_mode",
        "max_length","num_layers","num_experts")}
    if expected["run_id"]!=cfg["run"]["id"] or expected["config_sha256"]!=identity["config_sha256"] or expected["model_commit"]!=identity["model_commit"]:
        raise RuntimeError("Target marker does not match immutable run identity")
    validate_target_outputs(path,marker,expected)
if __name__=="__main__": main()
