from __future__ import annotations

import os
import subprocess


def require_allocated_gpu() -> dict:
    """Hard guard against accidental model loading on a login node."""
    host = subprocess.check_output(["hostname"], text=True).strip()
    job_id = os.environ.get("SLURM_JOB_ID", "")
    if not job_id:
        raise RuntimeError(f"Refusing to load OLMoE without SLURM_JOB_ID (host={host})")
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version",
                                       "--format=csv,noheader"], text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        raise RuntimeError("Refusing to load OLMoE: nvidia-smi failed") from exc
    if "A100" not in gpu:
        raise RuntimeError(f"Phase-0 job requires an A100 allocation; observed: {gpu}")
    return {"hostname": host, "slurm_job_id": job_id, "gpu": gpu}


def load_tokenizer(cfg: dict):
    from transformers import AutoTokenizer
    model_cfg = cfg["model"]
    if len(model_cfg["revision"]) != 40:
        raise RuntimeError("Model revision must be an exact 40-character commit hash")
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"], revision=model_cfg["revision"], use_fast=True,
                                               cache_dir=model_cfg.get("cache_dir"))
    if not tokenizer.is_fast:
        raise RuntimeError("Phase-0 requires a fast tokenizer for offset mappings")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model_and_tokenizer(cfg: dict, tokenizer=None):
    allocation = require_allocated_gpu()
    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    model_cfg = cfg["model"]
    if cfg["run"].get("deterministic", False):
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
    tokenizer = tokenizer or load_tokenizer(cfg)
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"], revision=model_cfg["revision"], torch_dtype=torch.bfloat16,
        device_map=model_cfg.get("device_map", "auto"), attn_implementation=model_cfg.get("attn_implementation", "sdpa"),
        cache_dir=model_cfg.get("cache_dir"), low_cpu_mem_usage=True,
    )
    model.eval()
    c = model.config
    observed = {
        "num_hidden_layers": getattr(c, "num_hidden_layers", None),
        "num_experts": getattr(c, "num_experts", getattr(c, "num_local_experts", None)),
        "num_experts_per_tok": getattr(c, "num_experts_per_tok", None),
    }
    expected = {"num_hidden_layers": 16, "num_experts": 64, "num_experts_per_tok": 8}
    if observed != expected:
        raise AssertionError(f"OLMoE architecture mismatch: observed={observed}, expected={expected}")
    if any(p.requires_grad for p in model.parameters()):
        model.requires_grad_(False)
    allocation["resolved_model_commit"] = getattr(model.config, "_commit_hash", None)
    if allocation["resolved_model_commit"] != model_cfg["revision"]:
        raise RuntimeError(f"Loaded model commit mismatch: {allocation['resolved_model_commit']} != {model_cfg['revision']}")
    allocation["router_output_semantics"] = "pre_softmax_logits"
    return model, tokenizer, allocation, transformers.__version__
