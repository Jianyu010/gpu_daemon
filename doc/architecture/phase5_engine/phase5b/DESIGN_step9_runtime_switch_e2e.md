# Phase 5b Step 9 DESIGN - Final Runtime-Switch E2E

## Goal

Prove the Phase 5b inference engine as a service-facing runtime: load Qwen,
run prefill, dump per-layer results, reload placement from DP-attn+EP-FFN to
AFD, and run again without recompiling or restarting TAPID.

## Scope

In scope:

- end-to-end `load_model -> feed -> gather`;
- DP-attn+EP-FFN deployment;
- AFD deployment;
- controlled runtime reload boundary;
- correctness against Hugging Face or CPU reference;
- per-layer dumps for norm, token mixer, MoE, residual, and head;
- all-position hidden/logit output for correctness plus last-token logits for
  serving smoke tests;
- final fence stress under real MoE all-to-all traffic.

Out of scope:

- production serving API compatibility;
- decode KV-cache;
- vision inputs;
- performance tuning beyond evidence needed to keep the design honest.

## Architecture

Step 9 ties previous steps into a service-style flow:

```text
TapidRuntime rt
  load_model(Qwen, placement=dp_attn_ep_ffn)
  feed(pre-tokenized token-id batch)
  gather(all-position logits + last-token logits + dumps)
  load_model(Qwen, placement=afd)   # controlled drain/reload
  feed(same token-id batch)
  gather(all-position logits + last-token logits + dumps)
```

Both runs use one TAPID service lifetime and one compiled vocabulary. Reloading
weights and placement is acceptable; relaunching service or recompiling is not.

## Verification

Exit proof:

- both placements produce reference-matching all-position logits and last-token
  logits;
- `dump_config` reflects each loaded placement;
- old work drains before new placement accepts inputs;
- no raw `set_program` appears in the service test;
- fence stress passes under the MoE all-to-all path;
- all per-layer dumps have stable names and can be diffed against reference.
