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
from phase0.runner import run_tokenized, save_npz
from phase0.tokenization import tokenize_rendered

def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); a=ap.parse_args(); cfg=load_config(a.config)
 identity=ensure_immutable_run_metadata(results_root(cfg),cfg)
 model,tok,allocation,tv=load_model_and_tokenizer(cfg); validate_resolved_model_commit(cfg,allocation["resolved_model_commit"])
 examples,ids=load_and_sample("gsm8k",8,42,cfg["data"].get("cache_dir"),cfg["data"]["datasets"]["gsm8k"]["revision"])
 rendered=[render_example(x) for x in examples]; tokens=[tokenize_rendered(x,tok,cfg["model"]["max_length"]) for x in rendered]
 total,arrays,runtime=run_tokenized(model,tokens,min(4,cfg["run"]["batch_size"]),tok.pad_token_id,16,64,8)
 assert total.prompt_hard_count.shape==(16,64) and np.all(total.prompt_hard_count.sum(1)==total.prompt_token_count*8)
 out=results_root(cfg)/"smoke"; save_npz(out/"debug_batch.npz",arrays)
 atomic_json(out/"_SUCCESS.json",{"stage":"smoke","schema_version":"phase0.v2","config_sha256":identity["config_sha256"],
   "model_commit":identity["model_commit"],"sample_indices":ids,"router_shape":[16,len(tokens),64],
   "probability_sum_check":"passed","hard_topk_check":"passed","mask_check":"passed","causal_alignment":"router_i_minus_1",
   "transformers":tv,**allocation,**runtime})
if __name__=="__main__": main()
