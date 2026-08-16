from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_core_profile_has_an_isolated_build_flag_and_object_set():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

    assert "profilepy" in makefile
    assert "-DTAPID_TEST_CORE_PROFILE" in makefile
    assert "tapid-profile-pyshim" in makefile
    assert "SETFLAGS_none  :=" in makefile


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
        "src/tapid/pyshim.cu": "tapid_read_core_profile",
        "python/tapid/bench/session.py": "def read_core_profile",
    }

    for relative, symbol in required.items():
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert symbol in source, f"{relative} is missing {symbol}"

    for relative in (
        "include/device_config.cuh",
        "include/device_agent.cuh",
        "include/host_scheduler.cuh",
        "src/tapid/pyshim.cu",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert "TAPID_TEST_CORE_PROFILE" in source
