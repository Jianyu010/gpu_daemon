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
