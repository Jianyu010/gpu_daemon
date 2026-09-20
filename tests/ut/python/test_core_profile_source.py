from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def test_core_profile_has_an_isolated_build_flag_and_object_set():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

    assert "profilepy" in makefile
    assert "-DTAPID_TEST_CORE_PROFILE" in makefile
    assert "tapid-profile-pyshim" in makefile
    assert "SETFLAGS_none  :=" in makefile
    assert "o-profilepy/scheduler_daemons.o" in makefile
    assert "--maxrregcount=112" in makefile


def test_core_profile_is_sidecar_only():
    header = (ROOT / "include/core/shared/core_profile.cuh").read_text(encoding="utf-8")

    assert "#ifdef TAPID_TEST_CORE_PROFILE" in header
    assert "struct CoreProfile" in header
    for forbidden in ("struct Job {", "struct SOP {", "struct StageDirective {"):
        assert forbidden not in header


def test_core_profile_has_a_guarded_device_to_python_readback_path():
    required = {
        "include/core/shared/device_config.cuh": "CoreProfile* core_profile",
        "include/core/host_side/device_agent.cuh": "ResetCoreProfile",
        "include/core/host_side/host_scheduler.cuh": "ReadAgentCoreProfile",
        "src/core/host_side/pyshim.cu": "tapid_core_profile_layout",
        "python/tapid/bench/session.py": "def read_core_profile",
    }

    for relative, symbol in required.items():
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert symbol in source, f"{relative} is missing {symbol}"

    pyshim = (ROOT / "src/core/host_side/pyshim.cu").read_text(encoding="utf-8")
    assert "tapid_read_core_profile" in pyshim

    for relative in (
        "include/core/shared/device_config.cuh",
        "include/core/host_side/device_agent.cuh",
        "include/core/host_side/host_scheduler.cuh",
        "src/core/host_side/pyshim.cu",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert "TAPID_TEST_CORE_PROFILE" in source


def test_core_profile_readback_does_not_serialize_behind_persistent_kernel():
    source = (ROOT / "src/core/host_side/device_agent.cu").read_text(encoding="utf-8")
    header = (ROOT / "include/core/host_side/device_agent.cuh").read_text(encoding="utf-8")

    assert "core_profile_stream_" in header
    assert "h_core_profile_staging_" in header
    assert "cudaStreamNonBlocking" in source
    reset = source[source.index("void DeviceAgent::ResetCoreProfile"):]
    assert "cudaMemcpyAsync" in reset
    assert "core_profile_stream_" in reset


def test_jobissuer_profile_records_every_current_issue_phase():
    scheduler = (ROOT / "src/core/device_side/daemon/scheduler_daemons.cu").read_text(encoding="utf-8")

    for name in (
        "SourcePoll",
        "SinkClaim",
        "ScoreboardClaim",
        "PlanAndBind",
        "PreIssue",
        "StageIssue",
    ):
        assert f"CoreIssuerPhase::{name}" in scheduler

    assert "CoreEnqueueProbe profile_stage_probe" in scheduler
    assert "profile_warp_scratch" in scheduler
    assert "CoreBlockReduceEnqueue" in scheduler
    assert "d_config.core_profile->issuer.func[" in scheduler
    assert "(uint8_t)pipeline_snapshot.stages[stage].func" in scheduler


def test_core_profile_no_longer_depends_on_retired_queue_or_watcher_paths():
    scheduler = (ROOT / "src/core/device_side/daemon/scheduler_daemons.cu").read_text(encoding="utf-8")
    worker = (ROOT / "src/core/device_side/worker/workers.cu").read_text(encoding="utf-8")

    for retired in (
        "JobPromoter()",
        "ScoreBoardWatcher()",
        "profile_promotion_shared",
        "active_waitlist_jobs.fetch_add",
        "active_waitlist_jobs.fetch_sub",
    ):
        assert retired not in scheduler

    for retired_event in ("JobQueueBecameEmpty", "PromotionQueueBecameEmpty"):
        assert retired_event not in worker

    assert "CleanupTail(s_j.sb, t)" in worker
    assert "capture_end_ns" in scheduler
    assert "CoreDependencyReadyNs" in scheduler


def test_worker_profile_covers_graph_acquisition_body_and_retirement():
    worker = (ROOT / "src/core/device_side/worker/workers.cu").read_text(encoding="utf-8")
    header = (ROOT / "include/core/shared/core_profile.cuh").read_text(encoding="utf-8")

    for symbol in (
        "CoreWorkerOnDequeue",
        "CoreWorkerOnDispatch",
        "CoreWorkerOnBodyComplete",
        "CoreWorkerOnRetirement",
        "CoreWorkerObserveIdle",
        "CorePublishDependencyReady",
    ):
        assert symbol in worker

    assert "tapid::graph::AcquireDynamicJob" in worker
    assert "tapid::graph::RetireDynamicJob" in worker
    assert "d_config.node_rt[sb_idx].proto" in worker
    assert "CoreLookupScoreboardIndex" in worker
    assert "CORE_PROFILE_WORKER_SAMPLE_RATE" in worker
    assert "jobs_seen" in header
    assert "switch (job.sb->stage_directive[job.stage_idx].dep)" in worker
    assert "profile_idle_poll" in worker
    assert "Align every lane to the measured dispatch boundary" not in worker


def test_issue172_epoch_worker_trace_is_guarded_and_emitted():
    buf = (ROOT / "include/core/shared/buffer_types.cuh").read_text(encoding="utf-8")
    profile = (ROOT / "include/core/shared/core_profile.cuh").read_text(encoding="utf-8")
    scheduler = (ROOT / "src/core/device_side/daemon/scheduler_daemons.cu").read_text(encoding="utf-8")
    worker = (ROOT / "src/core/device_side/worker/workers.cu").read_text(encoding="utf-8")
    abi = (ROOT / "python/tapid/bench/abi.py").read_text(encoding="utf-8")

    for name in ("FirstJobStart", "LastJobEnd"):
        assert name in buf, f"trace name {name} missing from TraceEvent"
        assert name in abi, f"trace name {name} missing from TRACE_EVENT_NAMES"

    for field in ("first_job_start_ns", "last_job_end_ns"):
        assert field in profile, f"{field} missing from CoreScoreboardProfile"
        assert field in scheduler, f"{field} reset/emit missing from scheduler"
        assert field in worker, f"{field} CAS/max missing from workers.cu"

    assert "EmitEpochWorkerTrace" in scheduler
    assert "atomicCAS" in worker
    assert "InitScoreboard" in scheduler

    # The epoch markers must not leak into production ScoreBoard/Job ABI: the
    # fields live only behind the TAPID_TEST_CORE_PROFILE guard in the sidecar.
    core_guard = profile.index("#ifdef TAPID_TEST_CORE_PROFILE")
    assert core_guard != -1
    assert profile.index("first_job_start_ns") > core_guard
    assert profile.index("last_job_end_ns") > core_guard
