#ifndef QWEN27B_SOPS_EXAMPLE_SOP_CUH
#define QWEN27B_SOPS_EXAMPLE_SOP_CUH

// tests/qwen27b_sops/example_sop.cuh — the ids example_sop.cu registers.
//
// A developer SOP TU declares its node kind (and any op ids a test needs to
// name) in a companion header like this one, so the acceptance runner
// (tests/sop_gate_test.cu) references a symbol instead of a magic number. Public
// SDK headers only — the boundary lint scans this directory.

#include "tapid/sop.cuh"   // BlockClass, FuncType

namespace qwen27b_sopdev {

// BlockClass keyspace is < MAX_BLOCK_CLASS (64). Taken elsewhere in binaries that
// link this TU: 1..7 (sop_test_sops.cu), 33..38 (qwen27b_contract.cuh node
// namespace), 40 (sdk_dropin_sop_test.cu). Registration rejects a duplicate id,
// so a collision fails at InitRegistries with a named reason rather than at run.
inline constexpr BlockClass kExampleNodeKind = (BlockClass)50;

// Tier-2 WorkerOP ids: any free value < MAX_WORKER_OP (256) that is not in the
// FuncType enum (0..10), not 24 (sop_test_sops ResidualAdd), and not 64..75/127
// (qwen27b_contract.cuh op namespace).
inline constexpr FuncType kExampleScaleOp = (FuncType)110;
inline constexpr FuncType kExampleBiasOp  = (FuncType)111;

}  // namespace qwen27b_sopdev

#endif  // QWEN27B_SOPS_EXAMPLE_SOP_CUH
