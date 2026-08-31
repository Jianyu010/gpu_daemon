# Issue 153 `n_pingpong` removal plan

### Task 1: RED contracts

- [x] Add a source contract that rejects `n_pingpong` in active code and protects
  `n_pinned` plus derived scratch demand.
- [x] Change the GDN source contract to require derivation rather than a literal.
- [x] Run the focused Python contracts and record RED.

### Task 2: Remove the redundant ABI input

- [x] Delete `SOP::n_pingpong`, reserve its byte, and assert all live ABI offsets
  remain unchanged.
- [x] Delete registration equality validation and obsolete H8 cases.
- [x] Remove every descriptor assignment and update Gate B/SDK assertions.
- [x] Update active comments and authoring documentation.
- [x] Run focused source and host gates GREEN on the ABI-preserving revision.

### Task 3: Verify on `gpu_node`

- [x] Build exact base/candidate artifacts from detached worktrees.
- [x] Run the full gate sweep through a four-card `gpu run` allocation; require
  `sop 37/0` and all other selected gates green.
- [x] Run the Python suite and source contracts.
- [x] Run order-rotated 4/64/1024 A/B, retain raw reports, hashes, correctness,
  per-round wall values, and medians.

### Task 4: Review and conditionally integrate

- [x] Request independent review and resolve all Critical/Important findings.
- [x] Create PR #158 targeting `substrate_refactor` with the complete evidence.
- [x] Merge only if the API removal is proven and runtime/correctness acceptance
  is green; otherwise leave the PR open.
