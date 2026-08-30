from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_core_profile_has_an_isolated_build_flag_and_object_set():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

    assert "profilepy" in makefile
    assert "-DTAPID_TEST_CORE_PROFILE" in makefile
    assert "tapid-profile-pyshim" in makefile
    assert "SETFLAGS_none  :=" in makefile
    assert "o-profilepy/scheduler_daemons.o" in makefile
    assert "--maxrregcount=112" in makefile


def test_core_profile_is_sidecar_only():
    header = (ROOT / "include/core_profile.cuh").read_text(encoding="utf-8")

    assert "#ifdef TAPID_TEST_CORE_PROFILE" in header
    assert "struct CoreProfile" in header
    for forbidden in ("struct Job {", "struct SOP {", "struct StageDirective {"):
        assert forbidden not in header


def test_core_profile_has_a_guarded_device_to_python_readback_path():
    required = {
        "include/device_config.cuh": "CoreProfile* core_profile",
        "include/device_agent.cuh": "ResetCoreProfile",
        "include/host_scheduler.cuh": "ReadAgentCoreProfile",
        "src/tapid/pyshim.cu": "tapid_core_profile_layout",
        "python/tapid/bench/session.py": "def read_core_profile",
    }

    for relative, symbol in required.items():
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert symbol in source, f"{relative} is missing {symbol}"

    pyshim = (ROOT / "src/tapid/pyshim.cu").read_text(encoding="utf-8")
    assert "tapid_read_core_profile" in pyshim

    for relative in (
        "include/device_config.cuh",
        "include/device_agent.cuh",
        "include/host_scheduler.cuh",
        "src/tapid/pyshim.cu",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert "TAPID_TEST_CORE_PROFILE" in source


def test_core_profile_readback_does_not_serialize_behind_persistent_kernel():
    source = (ROOT / "src/device_agent.cu").read_text(encoding="utf-8")
    header = (ROOT / "include/device_agent.cuh").read_text(encoding="utf-8")

    assert "core_profile_stream_" in header
    assert "h_core_profile_staging_" in header
    assert "cudaStreamNonBlocking" in source
    reset = source[source.index("void DeviceAgent::ResetCoreProfile"):]
    assert "cudaMemcpyAsync" in reset
    assert "core_profile_stream_" in reset


def test_jobissuer_profile_names_every_requested_phase_and_stall():
    header = (ROOT / "include/core_profile.cuh").read_text(encoding="utf-8")
    scheduler = (ROOT / "src/scheduler_daemons.cu").read_text(encoding="utf-8")

    for name in (
        "SourcePoll",
        "SinkClaim",
        "ScoreboardClaim",
        "PlanAndBind",
        "PreIssue",
        "StageIssue",
        "JobQueueFull",
        "WaitListFull",
        "SlotContention",
    ):
        assert name in header or name in scheduler

    assert "CoreEnqueueProbe profile_stage_probe" in scheduler
    assert "CoreBlockReduceEnqueue" in scheduler
    assert "CoreEnqueueAccumulate" in scheduler


def test_sbw_profile_separates_promotion_completion_cleanup_and_idle_scans():
    header = (ROOT / "include/core_profile.cuh").read_text(encoding="utf-8")
    scheduler = (ROOT / "src/scheduler_daemons.cu").read_text(encoding="utf-8")

    for name in (
        "promotion_scan",
        "completion_check",
        "cleanup",
        "inactive_scan",
        "active_visit_gap",
        "readiness_to_promotion",
        "dependencies_ready",
        "promotion_queue_failures",
    ):
        assert name in header

    assert "CoreSbwAtomicAccumulatePromotion" in header
    assert "CoreEnqueueAtomicAccumulate" in header
    assert "CoreDependencyReadyNs" in scheduler
    assert "CoreFleetIdleCloseCapture" in scheduler
    assert "capture_end_ns" in header


def test_worker_profile_covers_dequeue_body_retirement_and_starvation_states():
    worker = (ROOT / "src/workers.cu").read_text(encoding="utf-8")
    header = (ROOT / "include/core_profile.cuh").read_text(encoding="utf-8")

    for symbol in (
        "CoreWorkerOnDequeue",
        "CoreWorkerOnDispatch",
        "CoreWorkerOnBodyComplete",
        "CoreWorkerOnRetirement",
        "CoreWorkerObserveIdle",
        "CorePublishDependencyReady",
        "ReadyQueuesEmptyWaitListEmpty",
        "ReadyQueuesEmptyWaitListNonempty",
        "active_waitlist_jobs",
    ):
        assert symbol in worker

    assert "JobQueueBecameEmpty" in header
    assert "PromotionQueueBecameEmpty" in header
    assert "CoreLookupScoreboardIndex" in worker
    assert "CORE_PROFILE_WORKER_SAMPLE_RATE" in worker
    assert "jobs_seen" in header
    assert "switch (job.sb->stage_directive[job.stage_idx].dep)" in worker
    assert "profile_idle_poll" in worker
    assert "Align every lane to the measured dispatch boundary" not in worker


def test_worker_profile_owns_idle_fleet_and_active_scoreboard_transitions():
    worker = (ROOT / "src/workers.cu").read_text(encoding="utf-8")
    scheduler = (ROOT / "src/scheduler_daemons.cu").read_text(encoding="utf-8")
    header = (ROOT / "include/core_profile.cuh").read_text(encoding="utf-8")

    for symbol in (
        "CoreFleetIdleEnter",
        "CoreFleetIdleLeave",
        "CoreFleetIdleCloseCapture",
        "idle_workers_state",
        "fleet_idle_member",
        "current_active_workers",
        "reset_epoch",
        "reset_acks",
    ):
        assert symbol in header or symbol in worker or symbol in scheduler

    assert "CoreFleetIdleEnter(profile" in worker
    assert "CoreFleetIdleLeave(profile" in worker
    assert "CoreScoreboardWorkerEnter" in worker
    assert "CoreScoreboardWorkerLeave" in worker
    assert "CoreFleetIdleCloseCapture" in scheduler
    assert "s_profile_dispatch_counted" in worker
    assert "s_profile_scoreboard_index" in worker
    assert "CoreWorkerAcknowledgeReset" in worker
    assert "CoreProfileAcknowledgeReset" in worker
    assert "CoreProfileAcknowledgeReset" in scheduler
    assert "CoreProfileWaitForResetRelease" in scheduler
    assert "CORE_PROFILE_RESET_PARTICIPANTS" in header
    assert "CORE_PROFILE_RESET_ISSUER_ACK" in header
    assert "CORE_PROFILE_RESET_WORKER_MASK" in header
    assert "reset_pause" in header
    device_agent = (ROOT / "src/device_agent.cu").read_text(encoding="utf-8")
    assert "core-profile reset could not quiesce all device writers" in device_agent
    reset = device_agent[device_agent.index("void DeviceAgent::ResetCoreProfile"):]
    assert reset.index("core_profile_reset_epoch_ = next_epoch") < reset.index(
        "uint32_t acks = 0u")
    assert "worker_acks >= (uint32_t)N_WORKERS_PER_DEVICE && issuer_ack" in reset
    assert reset.index("offsetof(CoreProfile, reset_pause)") < reset.index(
        "offsetof(CoreProfile, reset_epoch)")
    issuer = scheduler[scheduler.index("__device__ void JobIssuer()"):]
    assert issuer.index("CoreProfileAcknowledgeReset") < issuer.index(
        "const uint64_t health_now")
