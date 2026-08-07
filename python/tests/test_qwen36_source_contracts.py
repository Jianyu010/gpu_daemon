"""Source-only architecture gates for the Qwen3.6 first-kernel slice."""

from __future__ import annotations

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
CLIENT = ROOT / "clients" / "qwen36"


def read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def function_body(relative: str, marker: str) -> str:
    """Return one C/C++ function body using balanced braces.

    Source contracts intentionally inspect only the post-launch install
    function, not shutdown/initialization code elsewhere in the same file.
    """
    text = read(relative)
    start = text.index(marker)
    brace = text.index("{", start)
    depth = 0
    for index in range(brace, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[brace:index + 1]
    raise AssertionError(f"unterminated function after {marker!r} in {relative}")


def test_client_translation_units_stay_on_public_sdk():
    forbidden = re.compile(
        r"scheduler_daemons\.cuh|sop_registry\.cuh|func_registry\.cuh|"
        r"device_config\.cuh|data_substrate\.cuh|kernels/"
    )
    for path in CLIENT.glob("*.[ch]u"):
        text = path.read_text(encoding="utf-8")
        assert not forbidden.search(text), path
    worker = read("clients/qwen36/rmsnorm_workerop.cu")
    sops = read("clients/qwen36/rmsnorm_sops.cu")
    assert '#include "tapid/worker_op.cuh"' in worker
    assert '#include "tapid/sop.cuh"' in sops


def test_frozen_ids_and_descriptor_contract():
    ids = read("clients/qwen36/qwen36_ids.cuh")
    worker = read("clients/qwen36/rmsnorm_workerop.cu")
    assert "kWorkerOpBegin = 64u" in ids
    assert "kWorkerOpEnd = 95u" in ids
    assert "MAX_WORKER_OP" in ids
    assert "KernelDimRule::NormLike" in worker
    assert "StageDependency::RowStripe" in worker
    assert "REGISTER_WORKER_OP(qwen36_rmsnorm" in worker


def test_full_width_reduction_is_generic_not_model_branch():
    scheduler = read("src/scheduler_daemons.cu")
    scheduler_header = read("include/scheduler_daemons.cuh")
    types = read("include/buffer_types.cuh")
    assert "RowStripe1D" in types
    assert "DirectiveTileColDim" in scheduler_header
    assert "DirectiveTileColCount" in scheduler_header
    assert "DirectiveTileColDim(stage_directive" in scheduler
    assert "qwen" not in scheduler.lower()


def test_dense_weight_path_is_live_and_role_driven():
    substrate = read("include/data_substrate.cuh")
    scheduler = read("src/scheduler_daemons.cu")
    runtime = read("src/tapid/tapid_runtime.cu")
    assert "DenseWeightSlotIndex(ref)" in substrate
    assert "return d;   // Phase 5.2" not in substrate
    assert "sop_weight_src == WeightSource::DenseWeight" in scheduler
    assert "sd.params.norm.reserved0" in scheduler
    assert "sched_.InstallDenseWeights" in runtime
    assert "DenseWeight is cold-load-only" in runtime


def test_dense_weight_post_launch_path_does_not_use_blocking_cudamalloc():
    """CODEX-P1-001 / P1-002 contract: after LaunchAll the install path uses
    cudaMallocAsync + cudaMemcpyAsync + cudaEventRecord on a dedicated
    non-blocking upload stream. The blocking cudaMalloc / cudaMemcpy legacy
    calls (no Async suffix) on the install path must be gone, and a
    device-wide cudaDeviceSynchronize must not appear in the install path.
    """
    install = function_body(
        "src/device_agent.cu", "bool DeviceAgent::InstallDenseWeights")
    runtime = read("src/tapid/tapid_runtime.cu")
    scheduler_install = function_body(
        "src/host_scheduler.cu", "bool HostScheduler::InstallDenseWeights")
    # The install body uses stream-ordered allocation on the upload stream.
    assert re.search(r"\bcudaMallocAsync\s*\(", install)
    assert re.search(r"\bcudaMemcpyAsync\s*\(", install)
    assert re.search(r"\bcudaEventRecord\s*\(", install)
    # The legacy blocking install calls on the post-LaunchAll path are gone.
    assert not re.search(r"\bcudaMalloc\s*\(", install)
    assert not re.search(r"\bcudaMemcpy\s*\(", install)
    assert not re.search(r"\bcudaDeviceSynchronize\s*\(", install)
    # Every cleanup call captures its return instead of silently discarding it.
    for line in install.splitlines():
        if "cudaFreeAsync(" in line:
            assert "=" in line, line
    # HostScheduler checks the per-device completion event and poisons on error.
    assert "status = cudaEventSynchronize" in scheduler_install
    assert "status != cudaSuccess" in scheduler_install
    assert "kDenseLoadStatePoisoned" in scheduler_install
    # The runtime delegates to HostScheduler and uses the new state accessors.
    assert "IsDenseLoadInstalled" in runtime
    assert "IsDenseLoadPoisoned" in runtime
    # Per-facade gate must be gone (CODEX-P1-003): the field carried by the
    # facade is no longer the source of truth.
    assert "dense_weight_load_attempted_" not in runtime


def test_dense_weight_cold_load_state_lives_on_host_scheduler():
    """CODEX-P1-003 contract: the cold-load state is owned by HostScheduler,
    not the TapidRuntime facade. The state machine must reject empty follow-up
    manifests and concurrent loads atomically, and on a CUDA-side failure mark
    the scheduler Poisoned.
    """
    scheduler_header = read("include/host_scheduler.cuh")
    scheduler = read("src/host_scheduler.cu")
    runtime = read("src/tapid/tapid_runtime.cu")
    assert "enum class DenseLoadState" in scheduler_header
    assert "kDenseLoadStatePoisoned" in scheduler_header
    assert "dense_load_state_" in scheduler_header
    assert "IsDenseLoadInstalled" in scheduler_header
    assert "IsDenseLoadPoisoned" in scheduler_header
    # Every manifest participates in one scheduler-owned CAS gate; the dense
    # state separately performs Idle -> Loading before device mutation.
    assert "model_load_in_progress_" in scheduler_header
    assert "TryBeginModelLoad" in scheduler_header
    assert "EndModelLoad" in scheduler_header
    begin = function_body("src/host_scheduler.cu",
                          "bool HostScheduler::TryBeginModelLoad")
    assert "compare_exchange_strong" in begin
    assert "model_load_in_progress_.store(false" in begin
    assert "TryBeginModelLoad" in runtime
    assert runtime.index("TryBeginModelLoad") < runtime.index("InstallDenseWeights")
    assert runtime.count("EndModelLoad") >= 3
    assert "if (dense_device_mutated) sched_.MarkDenseLoadPoisoned()" in runtime
    # Empty follow-up manifest rejected: scheduler observes Installed and the
    # runtime also rejects the program-only manifest path.
    assert "kDenseLoadStateInstalled" in scheduler
    assert "program-only manifest after a dense " in runtime
    assert "install is rejected under cold-load" in runtime
    # Guard against the incomplete GLM edit that dropped the class terminator.
    assert "};\n\n#endif // HOST_SCHEDULER_CUH" in scheduler_header


def test_rmsnorm_lane_coverage_does_not_require_warp_aligned_width():
    """Codex correction of GLM-FINDING-P2-001: the col += warpSize stride
    covers [0, N) exactly for any positive integer N. The contract test pins
    the absence of an incorrect N % warpSize == 0 guard in the workerop.
    """
    worker = read("clients/qwen36/rmsnorm_workerop.cu")
    assert "col += warpSize" in worker
    # An incorrect guard that rejects non-32-multiple widths would re-introduce
    # the bug Codex corrected; make sure it is not present.
    assert "N % warpSize" not in worker
    assert "ctx.N % warpSize" not in worker


def test_full_path_watchdog_target_exists():
    """CODEX-P2-001: a second GPU test file distinct from the WorkerBody micro
    kernel test, driving TapidRuntime + DenseWeight install + set_program.
    """
    watchdog = read("tests/qwen36_fullpath_watchdog_gpu_test.cu")
    makefile = read("Makefile")
    dockerfile = read("Dockerfile")
    assert "TapidRuntime" in watchdog
    assert "HostScheduler" in watchdog
    assert "runtime.feed(" in watchdog
    assert "runtime.gather(" in watchdog
    assert "ApplyRmsNormOracle" in watchdog
    assert "float64 two-RMSNorm oracle" in watchdog
    assert "RmsNormSliceShape" in watchdog
    assert "all_device_mask" in watchdog
    assert "fresh_facade" in watchdog
    assert "visible_devices < static_cast<int>(N_DEVICES)" in watchdog
    assert "scheduler.IsDenseLoadInstalled" in watchdog
    assert "scheduler.IsDenseLoadPoisoned" in watchdog
    assert "QWEN36_FULLPATH_GPU_TEST_TARGET" in makefile
    assert "qwen36-fullpath-watchdog-gpu-test" in makefile
    phony = next(line for line in makefile.splitlines() if line.startswith(".PHONY:"))
    assert "qwen36-fullpath-watchdog-gpu-test" in phony
    assert "qwen36-fullpath-watchdog-gpu-test" in dockerfile


def test_qk_norm_is_not_misregistered_at_hidden_width():
    sops = read("clients/qwen36/rmsnorm_sops.cu")
    profile = read("clients/qwen36/qwen36_profile.cuh")
    assert "kHiddenSize = 5120u" in profile
    assert "kHeadDim = 256u" in profile
    assert "REGISTER_SOP(qwen36_query_norm" not in sops
    assert "REGISTER_SOP(qwen36_key_norm" not in sops


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_")]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {test.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    raise SystemExit(1 if failures else 0)
