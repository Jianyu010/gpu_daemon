#ifndef QWEN27B_SOPS_EXAMPLE_SOP_CUH
#define QWEN27B_SOPS_EXAMPLE_SOP_CUH

// models/sop/qwen3_6_27b_dense/example_sop.cuh — the ids example_sop.cu registers.
//
// A developer SOP TU declares its node kind (and any op ids a test needs to
// name) in a companion header like this one, so the acceptance runner
// (tests/st/models/sop_gate_test.cu) references a symbol instead of a magic number. Public
// SDK headers only — the boundary lint scans this directory.

#include "tapid/sop.cuh"   // BlockClass, FuncType

namespace qwen27b_sopdev {

// BlockClass keyspace is < MAX_BLOCK_CLASS (64). Taken elsewhere in binaries that
// link this TU: 1..7 (sop_test_sops.cu), 33..38 (model_spec.cuh node
// namespace), 40 (sdk_dropin_sop_test.cu). Registration rejects a duplicate id,
// so a collision fails at InitRegistries with a named reason rather than at run.
inline constexpr BlockClass kExampleNodeKind = (BlockClass)50;

// WorkerOP ids stay below MAX_WORKER_OP (256); 0..63 are the common/test range.
// common_op owns 0..6, 8, 9; the SOP fixture owns
// StageTag=7 and ResidualAdd=24. Model ids start at 64 and are named in
// models/model_assembly/qwen3_6_27b_dense/model_spec.cuh; avoid its allocations and other linked test ids.
inline constexpr FuncType kExampleScaleOp = (FuncType)110;
inline constexpr FuncType kExampleBiasOp  = (FuncType)111;

}  // namespace qwen27b_sopdev

#endif  // QWEN27B_SOPS_EXAMPLE_SOP_CUH
