# Issue 176 Python Test Repair Design

## Goal

Remove the eight stale Python-unit deselections without restoring retired runtime
machinery or encoding implementation spellings as behavior. Every surviving test
must state a current contract and fail when that contract is broken.

## Scope

This change is test-only. It does not change CUDA runtime behavior, build capacity,
golden generation, or profiling implementation. It does not run GPU benchmarks or
use `gpu_node`.

## Decisions

1. Replace the three queue-era core-profile tests with current graph-era contracts:
   issuer phase accounting, dependency-graph worker acquisition/retirement, and an
   explicit assertion that retired queue/promoter instrumentation is absent.
   Issue #152 remains the owner of the missing worker-idle measurement.
2. Keep the FA DenseWeight ABI check, but verify the invariant: encoded dimensions
   occupy the first parameter word, packed roles occupy the final word, and the
   decoder reads that final word. Do not require one union-member spelling.
3. Parse Makefile flag sets into tokens. Verify `sopdev`, `pyshim`, and `profilepy`
   carry the intended flags independently of token order or additional flags.
4. Test the shipped analytic GDN scan golden as a deterministic analytic artifact.
   Keep the existing separate tests that validate the optional Transformers capture
   implementation.
5. Delete the PP test that requires the rejected 60-slab/15-ring experiment. Keep
   the ABI override/default tests that describe supported capacity configuration.
6. Verify the full-attention sigmoid gate semantically: the source calls
   `SigmoidGate` on the loaded gate value and the Python oracle has the expected
   numerical result. Do not pin local variable names.
7. Remove the eight Makefile deselections only after every replacement passes.

## Verification

- Run each changed test file while developing.
- Run all eight repaired/replacement test targets explicitly.
- Run `make test-python-unit` and require zero deselections and exit status 0.
- Run `git diff --check`.

