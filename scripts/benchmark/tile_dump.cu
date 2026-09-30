// ====================================================================
// tile_dump -- offline (CPU, no GPU) dump of the Qwen3.6-27B tiling choices.
//
// Prints, for every production Qwen SOP stage (MLP / GDN LinearMixer / FA
// FullMixer / FinalNorm) and for rows in {1,4,16,64,1024}, the TileChoice,
// total jobs, and waves at n_workers in {120, 240}. It reproduces the exact
// host-side extent + tiling resolution of
// include/core/host_side/graph_builder.cuh::ResolveSopChoicesAtRows, except that
// the TileQuery.n_workers field is swept instead of pinned to
// N_WORKERS_PER_DEVICE. The list-group cap (capacity::kListGroupCap) and the
// cost table stay at the shipped values, matching the TAPID_TILING_N_WORKERS
// measurement macro (only the n_workers field of the TileQuery changes).
//
// The registered SOP / WorkerOP / tiling mirrors are filled at static-init
// (registries.cu Registrar ctor), so this binary runs on a CPU-only host.
//
// Build (one nvcc line, same sources as graph-builder-test):
//   make tile-dump
// Run: ./build/tile_dump
// ====================================================================

#include "models/workerop/common/op_ids.cuh"

#include <cstdint>
#include <cstdio>

#include "core/shared/capacity.cuh"
#include "core/shared/buffer_types.cuh"
#include "tapid/registry.cuh"
#include "tapid/tiling.cuh"
#include "tapid/stage_tiling.cuh"
#include "tapid/worker_op.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"
#include "models/sop/qwen3_6_27b_dense/mlp_sop.cuh"
#include "models/sop/qwen3_6_27b_dense/gdn_sop.cuh"
#include "models/sop/qwen3_6_27b_dense/fa_sop.cuh"

namespace {

const char* StageName(FuncType f)
{
    switch ((uint16_t)f) {
        case (uint16_t)qwen27b::op::RmsNorm: return "rmsnorm";
        case (uint16_t)common_op::GateUpSwiGLU: return "gate_up";
        case (uint16_t)qwen27b::op::DownAccum: return "down_accum";
        case (uint16_t)qwen27b::op::QkvProj: return "qkv_proj";
        case (uint16_t)qwen27b::op::QkNormRope: return "qk_norm_rope";
        case (uint16_t)qwen27b::op::FullAttnPrefill: return "full_attn";
        case (uint16_t)qwen27b::op::FaOutProjAccum: return "fa_out_proj";
        case (uint16_t)qwen27b::op::GdnInputProj: return "gdn_input_proj";
        case (uint16_t)qwen27b::op::GdnConvSiLU: return "gdn_conv_silu";
        case (uint16_t)qwen27b::op::GdnScanPrep: return "gdn_scan_prep";
        case (uint16_t)qwen27b::op::GdnScan: return "gdn_scan";
        case (uint16_t)qwen27b::op::GdnGateNorm: return "gdn_gate_norm";
        case (uint16_t)qwen27b::op::OutProjAccum: return "out_proj_accum";
        default: return "?";
    }
}

const char* ShapeName(StageShape s)
{
    switch (s) {
        case StageShape::Uniform: return "Uniform";
        case StageShape::RowReduce: return "RowReduce";
        case StageShape::Sequence: return "Sequence";
        default: return "?";
    }
}

// Mirror of graph_builder.cuh ResolveStageExtent's extent logic, without the
// registry upload (the host mirrors already hold the descriptors).
bool ResolveExtent(const StageDirective& stage, uint32_t rows,
                   uint32_t input_cols, tapid::KernelExtent* out)
{
    const tapid::KernelDescriptor* desc = tapid::HostWorkerDescriptorFor(stage.func);
    if (desc == nullptr) return false;
    const uint32_t inner_k = stage.params.gemm.tile_k != 0u
        ? stage.params.gemm.tile_k : input_cols;
    *out = tapid::ApplyDimRule(*desc, stage.params, rows, inner_k);
    return out->rows == rows && out->cols != 0u && out->inner_K != 0u &&
           out->inner_K <= input_cols && out->cols <= (uint32_t)TOKEN_COL_CAP;
}

void DumpSop(const char* tag, uint16_t node_kind, const uint32_t* rows_scan,
             uint32_t n_rows)
{
    const SOP* sop = tapid::HostSopFor(node_kind);
    const tapid::SopTiling* tiling = tapid::HostSopTilingFor(node_kind);
    if (sop == nullptr || tiling == nullptr) {
        std::printf("## %s: NOT REGISTERED\n", tag);
        return;
    }
    const uint32_t input_cols = sop->stage[0].params.gemm.tile_k;
    std::printf("\n## %s (kind %u, %u stages, input_cols %u)\n", tag, node_kind,
                sop->n_stages, input_cols);
    std::printf("| stage | rows | shape | cols | inner_K | nw | tile_rows x tile_cols | jobs | waves |\n");
    std::printf("|---|---|---:|---:|---:|---:|---|---:|---:|\n");
    for (uint32_t s = 0u; s < sop->n_stages; ++s) {
        const StageDirective& stage = sop->stage[s];
        const tapid::KernelDescriptor* desc = tapid::HostWorkerDescriptorFor(stage.func);
        const uint32_t red_width = desc != nullptr ? desc->reduction_width : 0u;
        uint32_t logical_cols = input_cols;
        for (uint32_t s0 = 0u; s0 < s; ++s0) {
            tapid::KernelExtent prev{};
            if (!ResolveExtent(sop->stage[s0], 1u, logical_cols, &prev)) break;
            logical_cols = prev.cols;
        }
        for (uint32_t ri = 0u; ri < n_rows; ++ri) {
            const uint32_t rows = rows_scan[ri];
            tapid::KernelExtent ext{};
            if (!ResolveExtent(stage, rows, logical_cols, &ext)) {
                std::printf("| %s | %u | %s | — | — | — | extent rejected | — | — |\n",
                            StageName(stage.func), rows, ShapeName(StageDirectiveShape(stage)));
                continue;
            }
            for (uint32_t nw : {120u, 240u}) {
                tapid::TileQuery q{StageDirectiveShape(stage), stage.dep, ext.rows,
                                   ext.cols, ext.inner_K, nw};
                tapid::TileChoice choice{};
                const bool ok = tiling->stage[s] != nullptr &&
                                tiling->stage[s](q, &choice);
                if (!ok) {
                    std::printf("| %s | %u | %s | %u | %u | %u | REJECTED | — | — |\n",
                                StageName(stage.func), rows,
                                ShapeName(StageDirectiveShape(stage)), ext.cols,
                                ext.inner_K, nw);
                    continue;
                }
                const tapid::RuntimeStageShape shape = tapid::ResolveStageShape(
                    StageDirectiveShape(stage), stage.dep, ext.rows, ext.cols,
                    choice, red_width);
                const uint32_t jobs = shape.valid ? shape.total_jobs : 0u;
                const uint32_t waves = jobs == 0u ? 0u : (jobs + nw - 1u) / nw;
                std::printf("| %s | %u | %s | %u | %u | %u | %ux%u%s | %u | %u |\n",
                            StageName(stage.func), rows,
                            ShapeName(StageDirectiveShape(stage)), ext.cols,
                            ext.inner_K, nw, choice.tile_rows, choice.tile_cols,
                            shape.valid ? "" : " (invalid)", jobs, waves);
            }
        }
    }
}

}  // namespace

int main()
{
    const uint32_t rows_scan[] = {1u, 4u, 16u, 64u, 1024u};
    const uint32_t n_rows = sizeof(rows_scan) / sizeof(rows_scan[0]);
    std::printf("# Qwen3.6-27B tiling dump (kListGroupCap=%u, kWorkersPerDevice=%u)\n",
                tapid::capacity::kListGroupCap, tapid::capacity::kWorkersPerDevice);
    DumpSop("MLP", (uint16_t)qwen27b_sopdev::kMlpNodeKind, rows_scan, n_rows);
    DumpSop("GDN LinearMixer", (uint16_t)qwen27b::node::LinearMixer, rows_scan, n_rows);
    DumpSop("FA FullMixer", (uint16_t)qwen27b::node::FullMixer, rows_scan, n_rows);
    DumpSop("FinalNorm", (uint16_t)qwen27b::node::FinalNorm, rows_scan, n_rows);
    return 0;
}
