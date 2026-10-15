#pragma once
// Private mixer compatibility contract for Qwen3.5-122B.
// Snapshot of the existing prefill descriptors and unencoded fallback dimensions.
// Production mixer SOPs always supply this model's encoded head dimensions.
// Keeping these definitions private prevents dense decode changes from changing MoE.
#include "model_spec.cuh"
#include "tapid/worker_op.cuh"
namespace qwen35_122b::mixer {
inline constexpr uint32_t kHidden          = 5120;
inline constexpr uint32_t kNumQHeads       = 24;
inline constexpr uint32_t kNumKVHeads      = 4;
inline constexpr uint32_t kHeadDim         = 256;
inline constexpr uint32_t kLinKeyHeads     = 16;
inline constexpr uint32_t kLinValueHeads   = 48;
inline constexpr uint32_t kLinKeyHeadDim   = 128;
inline constexpr uint32_t kLinValueHeadDim = 128;
inline constexpr uint32_t kLinQKDim        = kLinKeyHeads   * kLinKeyHeadDim;
inline constexpr uint32_t kLinVDim         = kLinValueHeads * kLinValueHeadDim;
inline constexpr uint32_t kLinConvWidth    = 4;
inline constexpr uint32_t kLinQkvDim       = kLinQKDim * 2 + kLinVDim;
namespace desc {
inline constexpr tapid::KernelDescriptor RmsNorm{
    1u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::RowReduce, 0u, 128u, 0u, 0u};
inline constexpr tapid::KernelDescriptor GdnInputProj{
    1u, 2u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes,
    128u, 256u, 16384u};
inline constexpr tapid::KernelDescriptor GdnConvSiLU{
    1u, 1u, StageDependency::FullBarrier, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, 0u, 128u, 0u, 0u};
inline constexpr tapid::KernelDescriptor GdnScanPrep{
    1u, 2u, StageDependency::FullBarrier, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes,
    128u, 256u, 0u};
inline constexpr tapid::KernelDescriptor GdnScan{
    1u, 0u, StageDependency::FullBarrier, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Sequence, tapid::capacity::kWorkerSmemBytes,
    0u, 256u, 0u};
inline constexpr tapid::KernelDescriptor GdnGateNorm{
    1u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::RowReduce, 0u, 128u, 0u, 0u, 0u, 128u};
inline constexpr tapid::KernelDescriptor OutProjAccum{
    2u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes,
    128u, 256u, 16384u};
inline constexpr tapid::KernelDescriptor QkvProj{
    1u, 3u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes,
    128u, 256u, 16384u};
inline constexpr tapid::KernelDescriptor QkNormRope{
    1u, 2u, StageDependency::RowStripe, tapid::KernelDimRule::Identity,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::OpDefined,
    StageShape::RowReduce, tapid::capacity::kWorkerSmemBytes,
    128u, 0u, 0u, 0u, 256u};
inline constexpr tapid::KernelDescriptor FullAttnPrefill{
    2u, 0u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes,
    128u, 256u, 0u};
inline constexpr tapid::KernelDescriptor FaOutProjAccum{
    2u, 1u, StageDependency::RowStripe, tapid::KernelDimRule::GemmLike,
    tapid::WeightLayoutRule::StagePacked, tapid::WeightExtentRule::ByDimRule,
    StageShape::Uniform, tapid::capacity::kWorkerSmemBytes,
    128u, 256u, 16384u};
}  // namespace desc
}  // namespace qwen35_122b::mixer
