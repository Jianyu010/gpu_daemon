from pathlib import Path


def test_ipc_no_plan_case_exercises_both_submit_protocols_without_installing_plan():
    root = Path(__file__).resolve().parents[3]
    source = (root / "tests/st/core/ipc_e2e_runner.cu").read_text(encoding="utf-8")
    case = source.split("bool CaseSubmitNoPlan(", 1)[1].split(
        "bool CaseSubmitFetch(", 1
    )[0]

    assert "IpcSubmitTokenPayload" in case
    assert "IpcRequestType::SubmitToken," in case
    assert "IpcSubmitTokenTypedPayload" in case
    assert "IpcRequestType::SubmitTokenTyped," in case
    assert case.count("ExpectNoPlanError(") == 2
    assert "InstallMatrixSumPipeline" not in case
    assert "sched.HasExecutionPlan()" in case
