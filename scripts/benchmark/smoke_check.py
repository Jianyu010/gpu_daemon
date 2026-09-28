#!/usr/bin/env python3
"""Minimal smoke check: does vLLM and HF load this checkpoint text-only?

Prints the vLLM config line, the loaded HF class, and both greedy first tokens
for the 4-token prompt so the full run can proceed with confidence.
"""
from __future__ import annotations

import json
import sys
import time


def smoke_vllm(checkpoint):
    from vllm import LLM, SamplingParams
    t0 = time.monotonic()
    llm = LLM(
        model=checkpoint,
        tensor_parallel_size=1,
        max_model_len=4096,
        seed=0,
        dtype="bfloat16",
        enforce_eager=False,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0, "video": 0},
        max_num_seqs=256,
        gpu_memory_utilization=0.90,
        trust_remote_code=False,
    )
    load_s = time.monotonic() - t0
    out = llm.generate([[23066] * 4],
                       sampling_params=SamplingParams(max_tokens=1, temperature=0),
                       use_tqdm=False)
    first = int(out[0].outputs[0].token_ids[0])
    print(f"[vllm] loaded in {load_s:.1f}s, first token {first}", flush=True)
    return {"first_token_id": first, "load_seconds": load_s}


def smoke_hf(checkpoint):
    import torch
    from transformers import AutoModelForImageTextToText
    t0 = time.monotonic()
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, dtype=torch.bfloat16, device_map="balanced",
        attn_implementation="eager", low_cpu_mem_usage=True,
        local_files_only=True, trust_remote_code=False,
    )
    model.eval()
    lm = model.model.language_model
    head = model.lm_head
    dev = next(lm.embed_tokens.parameters()).device
    ids = torch.tensor([[23066] * 4], device=dev)
    with torch.inference_mode():
        h = lm(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state[:, -1, :]
        first = int(torch.argmax(head(h), dim=-1).item())
    print(f"[hf] loaded class {type(model).__name__} in {time.monotonic()-t0:.1f}s, "
          f"first token {first}", flush=True)
    return {"loaded_class": type(model).__name__, "first_token_id": first,
            "load_seconds": time.monotonic() - t0}


def main():
    checkpoint = "/data/models/Qwen3.6-27B"
    result = {}
    try:
        result["vllm"] = smoke_vllm(checkpoint)
    except Exception as exc:
        result["vllm_error"] = repr(exc)
        print(f"VLLM ERROR: {exc}", file=sys.stderr, flush=True)
    try:
        result["hf"] = smoke_hf(checkpoint)
    except Exception as exc:
        result["hf_error"] = repr(exc)
        print(f"HF ERROR: {exc}", file=sys.stderr, flush=True)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
