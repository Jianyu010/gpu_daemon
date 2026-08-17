"""issue #121 — does a REAL trained model do what the synthetic 64-layer golden does?

The #116 cadence grows its residual stream ~186x in rms over 64 layers and then
loses ~10% rel-rms to BF16 activation storage. The open question is whether that
is a property of deep transformers or a property of the synthetic golden, whose
weights were generated in FP32 and never saw BF16 rounding during training.

This measures a real BF16-released Qwen checkpoint:
  * per-layer residual-stream rms (the growth profile)
  * final-hidden-state relative difference between BF16 and FP32 activations,
    with the SAME weights (BF16 -> FP32 is lossless, so this isolates activation
    storage exactly)

    python3 -m tools.issue121_real_model_growth --model /data/models/Qwen3-8B
"""

from __future__ import annotations

import argparse
import sys


def run(model_path, dtype, prompt, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype, device_map=device, attn_implementation="eager")
    model.eval()
    ids = tok(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        out = model(**ids, output_hidden_states=True)
    # hidden_states[0] is the embedding output; [i] is the residual stream after
    # decoder layer i-1. Everything is compared in fp64 on the host.
    states = [h.detach().float().double().cpu() for h in out.hidden_states]
    del model, out
    torch.cuda.empty_cache()
    return states


def rms(t):
    return float((t.pow(2).mean()).sqrt())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="issue121_real_model_growth")
    ap.add_argument("--model", default="/data/models/Qwen3-8B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--prompt", default=(
        "The residual stream of a transformer grows with depth. "
        "Explain why this matters for low-precision inference."))
    args = ap.parse_args(argv)

    import torch

    print(f"model {args.model}")
    bf = run(args.model, torch.bfloat16, args.prompt, args.device)
    f32 = run(args.model, torch.float32, args.prompt, args.device)
    n = len(f32) - 1
    print(f"{n} decoder layers, {f32[0].shape[1]} tokens\n")

    print(f"{'layer':>6} {'|x|rms(f32)':>12} {'growth vs L0':>13} "
          f"{'bf16 rel-rms':>13} {'bf16 rel-max':>13}")
    base = rms(f32[0])
    for i in range(0, n + 1):
        a, b = f32[i], bf[i]
        e = (a - b)
        rel_rms = rms(e) / rms(a)
        rel_max = float(e.abs().max()) / float(a.abs().max())
        if i in (0, 1, 2, 4, 8, 16, 24, 32, n) or i == n:
            print(f"{i:>6} {rms(a):>12.5g} {rms(a) / base:>13.4g} "
                  f"{rel_rms:>13.3e} {rel_max:>13.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
