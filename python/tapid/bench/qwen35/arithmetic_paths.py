"""Explain shape-guarded arithmetic; these labels are dispatch conditions, not timings."""
def arithmetic_paths(tokens, flags):
    long = tokens == 1024
    return dict(tokens=tokens,
        gdn_ba="HF stripes" if flags.get("GDN_HF_OPERANDS") and long else "generic GemmTile",
        gdn_chunk="HF chunk for F32 DK=DV128 and 256 threads" if flags.get("GDN_HF_CHUNK") else "generic recurrence",
        fa_kv="HF eight K384 splits" if flags.get("FA_HF_OPERANDS") and long else "generic projection",
        attention="HF eager1024" if flags.get("FA_HF_OPERANDS") and long else "generic online softmax",
        shared_gate_up="HF M1024" if flags.get("MOE_HF_FFN") and long else "generic GateUpSwiGLU",
        shared_down="HF reduction" if flags.get("MOE_HF_FFN") else "generic Down",
        routed_ffn="HF table for contiguous M1..1024 F32/BF16 spans" if flags.get("MOE_HF_FFN") else "generic FFN",
        interpretation="calibrated dispatch constraints; short tolerance pass does not imply byte equality")

def log_arithmetic_paths(tokens, flags):
    import json
    result=arithmetic_paths(tokens,flags)
    print("[arithmetic-paths] "+json.dumps(result,sort_keys=True),flush=True)
    return result
