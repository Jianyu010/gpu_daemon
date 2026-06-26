# Phase 5a · Step 7 — Channel (progress) — **DISSOLVED** (relocated 2026-06-26)

**Status: NOT a standalone step.** Step 7 dissolved on review; see
[DESIGN_step7_channel.md](DESIGN_step7_channel.md) for the relocation record + reference material.
The checklist below is **not worked here** — each item moved to its new owner:

- **A. P2P + address map** → **Step 5 revision** (substrate `PeerWrite` + peer map; substrate-owned).
- **B. Issue-side remote claim** → **Step 5 revision** (uses Step-1 CAS, additive).
- **C. Completion ordering** (`__threadfence_system` + SBW acquire) → **Step 5 revision** (the one real
  correctness change; substrate-owned data-path fence).
- **D. Fallback** (no-P2P host path) → **Step 5 revision**.
- **E/F. Tests + node verify** (2-device deposit, CAS exclusivity, fence stress, fallback) → **5a freeze
  gate** (the minimal end-to-end smoke proving the 5 contracts compose).
- **D7.4 EPLB-coordinated map updates** → **5b** (with the Dispatch/Combine move).

## Notes (kept)
- The win is bytes: direct-to-remote avoids the local round trip. If a Sender daemon creeps in for data
  movement, re-read the design — SBW's flip is the only coordination needed.
- System-scope fence is the one mandatory correctness change; do not ship without the fence stress test.
