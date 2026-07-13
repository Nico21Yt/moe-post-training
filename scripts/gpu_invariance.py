#!/usr/bin/env python
from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np
from phase0.config import load_config, results_root
from phase0.data import load_and_sample
from phase0.io_utils import atomic_json
from phase0.identity import ensure_immutable_run_metadata, validate_resolved_model_commit
from phase0.model import load_model_and_tokenizer
from phase0.prompting import render_example
from phase0.runner import run_tokenized
from phase0.tokenization import tokenize_rendered

def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); a=ap.parse_args(); cfg=load_config(a.config)
 identity=ensure_immutable_run_metadata(results_root(cfg),cfg)
 model,tok,allocation,tv=load_model_and_tokenizer(cfg); validate_resolved_model_commit(cfg,allocation["resolved_model_commit"])
 examples,_=load_and_sample("gsm8k",8,42,cfg["data"].get("cache_dir"),cfg["data"]["datasets"]["gsm8k"]["revision"])
 tokens=[tokenize_rendered(render_example(x),tok,cfg["model"]["max_length"]) for x in examples]
 one,per1,r1=run_tokenized(model,tokens,1,tok.pad_token_id,16,64,8); four,per4,r4=run_tokenized(model,tokens,4,tok.pad_token_id,16,64,8)
 checks={}
 for key in ("prompt_hard_count","answer_hard_count"):
  checks[key]=bool(np.array_equal(getattr(one,key),getattr(four,key)))
 for key in ("prompt_soft_mass","answer_hard_loss_sum","answer_soft_mass","answer_soft_loss_sum"):
  checks[key]=bool(np.allclose(getattr(one,key),getattr(four,key),rtol=1e-5,atol=1e-5))
 # Per-example outputs must be unchanged despite different batch padding widths.
 checks["padding_invariance"]=all(np.allclose(per1[k],per4[k],rtol=1e-5,atol=1e-5) for k in per1)
 if not all(checks.values()): raise AssertionError(f"Invariance failure: {checks}")
 # Repeat batch-size 4 to enforce same-hardware deterministic reruns.
 repeat,per_repeat,_=run_tokenized(model,tokens,4,tok.pad_token_id,16,64,8)
 checks["repeated_run_determinism"]=all(np.array_equal(getattr(four,k),getattr(repeat,k)) for k in
   ("prompt_hard_count","answer_hard_count")) and all(np.allclose(per4[k],per_repeat[k],rtol=0,atol=0) for k in per4)
 if not all(checks.values()): raise AssertionError(f"Invariance failure after repeat: {checks}")
 atomic_json(results_root(cfg)/"small"/"invariance_SUCCESS.json",{"stage":"batch_and_padding_invariance",
  "schema_version":"phase0.v2","config_sha256":identity["config_sha256"],"model_commit":identity["model_commit"],"checks":checks,
  "batch_1_runtime":r1,"batch_4_runtime":r4,**allocation})
if __name__=="__main__": main()
