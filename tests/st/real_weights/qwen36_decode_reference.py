#!/usr/bin/env python3
"""HF ground truth for the decode smoke: greedy argmax continuation of a
plain-text prompt, tokenized exactly like decode_smoke.py.

Why this exists: the decode baseline (" Paris.\n\n<think>...") was only ever
self-certified (2026-09-28 verified the drain mechanics, not the model).
PR #201 review finding 1 changed the first decode step's conv-window inputs
(commit the sequence's trailing three prefill rows, not just its last row)
and the smoke output changed shape — this script decides which shape matches
the model, token by token.

Robustness: the loop is teacher-forced full-sequence recompute (no KV cache,
no transformers cache classes), so it is independent of the installed
transformers version's decode/cache path and is exactly the semantics the
TAPID ring window must reproduce.

Example:
    python tests/st/real_weights/qwen36_decode_reference.py \
        --checkpoint /data/models/Qwen3.6-27B \
        --prompt "The capital of France is" --max-tokens 16
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="HF greedy ground truth mirroring decode_smoke's I/O")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--prompt", default="The capital of France is",
                        help="Same default prompt as decode_smoke")
    parser.add_argument("--max-tokens", type=int, default=16,
                        help="Same default budget as decode_smoke")
    parser.add_argument("--dtype", default="float32",
                        choices=("float32", "bfloat16"),
                        help="float32 = exact widening of the bf16 checkpoint, "
                             "the same reference standard as the prefill "
                             "reference (TAPID accumulates fp32)")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    checkpoint = args.checkpoint.resolve()
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False)
    # decode_smoke.py:147 — tokenizer(text).input_ids, no chat template,
    # no add_special_tokens override.
    ids = tokenizer(args.prompt).input_ids
    print(f"prompt tokens ({len(ids)}): {ids}")
    print(f"prompt tokens decoded: "
          f"{[tokenizer.decode([i]) for i in ids]}")

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        dtype=dtype,
        device_map="balanced",
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        local_files_only=True,
        trust_remote_code=False,
    )
    model.eval()
    device = next(model.parameters()).device

    def forward_argmax(seq):
        """Full-sequence forward; returns per-position argmax + top-3
        (id, logit) at the last position."""
        logits = model(
            input_ids=torch.tensor([seq], device=device)).logits[0, -1].float()
        top = torch.topk(logits, 3)
        return (logits.argmax().item(),
                [(i.item(), v.item()) for i, v in
                 zip(top.indices, top.values)])

    def show(tok_id, top3):
        alts = ", ".join(f"{i}({tokenizer.decode([i])!r}:{v:.3f})"
                         for i, v in top3[1:])
        print(f"    -> {tok_id} ({tokenizer.decode([tok_id])!r})"
              f"  logit {top3[0][1]:.3f}  next: {alts}")

    with torch.inference_mode():
        # Per-position prompt argmax — the TAPID prefill [T,2] rows' reference.
        print("per-position argmax (prefill [T,2] reference):")
        for t in range(len(ids)):
            tok, top3 = forward_argmax(ids[: t + 1])
            print(f"  pos {t}: {ids[t]!r} ->", end="")
            show(tok, top3)

        # Greedy loop, teacher-forced recompute each step.
        seq = list(ids)
        eos = tokenizer.eos_token_id
        print(f"greedy continuation (max {args.max_tokens} tokens, "
              f"eos={eos}):")
        for step in range(args.max_tokens):
            tok, top3 = forward_argmax(seq)
            margin = top3[0][1] - top3[1][1]
            print(f"  step {step:2d} (context {len(seq)} tokens, "
                  f"top1-top2 margin {margin:.3f}):", end="")
            show(tok, top3)
            seq.append(tok)
            if eos is not None and tok == eos:
                print("  (EOS)")
                break

    new_ids = seq[len(ids):]
    print(f"generated token ids ({len(new_ids)}): {new_ids}")
    print(f"generated decoded: "
          f"{tokenizer.decode(new_ids, skip_special_tokens=False)!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
