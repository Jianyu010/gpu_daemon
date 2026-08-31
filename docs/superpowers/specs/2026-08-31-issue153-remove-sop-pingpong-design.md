# Issue 153: remove `SOP::n_pingpong` design

## Goal

Remove the redundant `n_pingpong` input from the public SOP descriptor without
changing scratch allocation behavior or the neighboring, load-bearing
`n_pinned` field.

## Layout decision

`n_pingpong` is one byte, but deleting it does not reduce `sizeof(SOP)` on the
current ABI: `CombineRule` and `StageDirective` alignment absorb the byte as
padding. More importantly, moving `n_pinned` into byte 2 while leaving the size
at 340 would let an old precompiled descriptor pass the size-only registration
guard and then silently shift every live prefix field. The implementation keeps
byte 2 reserved, preserves `n_pinned` at byte 3 and every later live offset, and
keeps the total POD size unchanged. Compile-time and H7 contracts assert the
live offsets. This removes the author-facing input without introducing a silent
binary-compatibility hazard.

## Source changes

- Delete the field and its equality validation. Scratch demand remains solely
  `SopChainScratchSlabs(sop)`.
- Remove all descriptor assignments in built-ins, examples, SDK fixtures, and
  model/test SOPs.
- Delete the two H8 cases that can no longer be expressed. Retain the derived
  M_MAX check and the `EmitPerSequence` single-stage rule.
- Change Gate B from reading a redundant byte to checking the derived scratch
  count for the uploaded device descriptor.
- Preserve `n_pinned` checks and demand accounting.
- Update active SDK documentation and source contracts. Historical design/result
  records remain historical and are not rewritten.

## Acceptance and integration

The API improvement is proven by the absence of `n_pingpong` from active source,
the smaller descriptor authoring surface, the new offset contract, and unchanged
derived demand/colour binding. Runtime equivalence requires the full four-card
gate sweep (`sop 37/0` in particular), the Python suite, and interleaved real-model
A/B at 4/64/1024 tokens. Merge into `substrate_refactor` only if correctness is
green and wall time shows no repeatable regression.
