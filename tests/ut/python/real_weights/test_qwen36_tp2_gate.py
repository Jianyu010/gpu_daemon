import hashlib
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "tests/st/real_weights"))
sys.path.insert(0, str(REPO_ROOT / "scripts/benchmark"))

from qwen36_tp_2card_golden_check import (  # noqa: E402
    _single_deployment_bundles,
    _tp_deployment,
    collect_gate_cases,
    parse_args,
    strict_rel_rms_accepts,
)


def _write_reference_set(root, prompts, entries):
    root.mkdir(parents=True)
    prompts = list(prompts)
    prompts.extend(f"unused-{index}" for index in range(len(prompts), 10))
    prompts_path = root / "prompts.json"
    prompts_path.write_text(json.dumps(prompts), encoding="utf-8")
    prompts_hash = hashlib.sha256(
        json.dumps(prompts, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    reference_dir = root / "reference"
    reference_dir.mkdir()
    manifest = {
        "model_id": "Qwen/Qwen3.6-27B",
        "revision": "revision-123",
        "index_sha256": "index-123",
        "prompts_sha256": prompts_hash,
        "prompts": {
            str(index): {
                "artifact": f"prompt-{index:02d}.safetensors",
                "prompt": prompts[index],
                "token_count": tokens,
            }
            for index, tokens in entries.items()
        },
    }
    (reference_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return reference_dir, prompts_path


def test_collect_gate_cases_covers_four_required_token_sizes(tmp_path):
    short = _write_reference_set(
        tmp_path / "short",
        ["four", "thirty-two", "sixty-four"],
        {0: 4, 1: 32, 2: 64},
    )
    long = _write_reference_set(tmp_path / "long", ["1024"], {0: 1024})

    cases = collect_gate_cases(
        [(short[0], short[1], "0,1,2"), (long[0], long[1], "0")],
        expected_provenance={
            "model_id": "Qwen/Qwen3.6-27B",
            "revision": "revision-123",
            "index_sha256": "index-123",
        },
    )

    assert [case.tokens for case in cases] == [4, 32, 64, 1024]
    assert [case.prompt for case in cases] == ["four", "thirty-two", "sixty-four", "1024"]


def test_collect_gate_cases_rejects_duplicate_token_sizes(tmp_path):
    one = _write_reference_set(tmp_path / "one", ["four"], {0: 4})
    two = _write_reference_set(tmp_path / "two", ["also four"], {0: 4})

    try:
        collect_gate_cases(
            [(one[0], one[1], "0"), (two[0], two[1], "0")],
            expected_provenance={
                "model_id": "Qwen/Qwen3.6-27B",
                "revision": "revision-123",
                "index_sha256": "index-123",
            },
        )
    except ValueError as exc:
        assert "duplicate token count" in str(exc)
    else:
        raise AssertionError("duplicate token sizes must be rejected")


def test_strict_rel_rms_allows_only_configured_baseline_drift():
    expected = 0.003905662999636448
    assert strict_rel_rms_accepts(expected, 4, relative_tolerance=0.01)
    assert strict_rel_rms_accepts(expected * 1.009, 4, relative_tolerance=0.01)
    assert not strict_rel_rms_accepts(expected * 1.011, 4, relative_tolerance=0.01)
    assert not strict_rel_rms_accepts(expected, 8, relative_tolerance=0.01)


def test_runtime_sequence_option_is_available():
    args = parse_args([
        "--checkpoint", "/checkpoint",
        "--reference-dir", "/short-reference",
        "--reference-1024-dir", "/long-reference",
        "--runtime-sequence",
    ])

    assert args.runtime_sequence is True
    assert args.gpu2 == 2
    assert args.gpu3 == 3
    assert args.tp_degree == 2
    assert args.owner == 1


def test_single_deployment_binds_a_small_valid_source_on_idle_devices():
    weights = ["full-model-weight-0", "final-norm"]

    bundles = _single_deployment_bundles(weights, active_devices=3)

    assert bundles == {
        0: weights,
        1: ["final-norm"],
        2: ["final-norm"],
    }


def test_tp2_deployment_enables_replica_check_and_requested_quota():
    deployment = _tp_deployment(
        owner=2, tp_degree=2, inflight_quota=2, tp_group=0b110
    )

    assert deployment.tp_degree == 2
    assert deployment.tp_group == 0b110
    assert deployment.residual_owner == 2
    assert deployment.flags == 1
    assert deployment.inflight_quota == 2


def test_tp4_cli_selects_four_devices_and_a_member_as_residual_owner():
    args = parse_args([
        "--checkpoint", "/checkpoint",
        "--reference-dir", "/short-reference",
        "--reference-1024-dir", "/long-reference",
        "--tp-degree", "4",
        "--owner", "3",
    ])

    assert args.tp_degree == 4
    assert args.owner == 3


def test_runtime_sequence_requires_tp_owner_in_selected_group():
    try:
        parse_args([
            "--checkpoint", "/checkpoint",
            "--reference-dir", "/short-reference",
            "--reference-1024-dir", "/long-reference",
            "--runtime-sequence",
            "--owner", "0",
        ])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("runtime TP owner must be in logical group 1,2")
