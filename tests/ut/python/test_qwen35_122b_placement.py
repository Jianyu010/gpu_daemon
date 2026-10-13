"""CPU regression tests for the multi-card EP/AFD payload sharding and plan
construction (issue #188 G2.2-G2.7 harness, see
models/model_assembly/qwen3_5_122b_moe/placement.py).

These run with torch (CPU) only — no CUDA, no transformers, no built
libtapid_py.so. They pin:

  * the routed-expert shard math (contiguous, covering, skewed zero-dest),
  * the Deployment plan masks for each gate (ep_group / mixer_group),
  * the plan ABI byte layout (the 16-byte ParallelPlan header),
  * the explicit blocked-vs-supported policy (AFD raised, not silently skipped),
  * the weight-bundle routing of build_loaded_model_for_plan (via a recorded
    build_expert_bindings stub, so no multi-GB CUDA tensors are materialized).

The find-and-verify contract: if the host feed ever gains a mixer-aware path
(tapid::ps::FeedTargets becomes a real host call instead of dead code), these
tests are where the AFD-unblock decision is recorded and re-pinned.
"""

from __future__ import annotations

import pytest

from tapid.bench.session import Deployment

from models.model_assembly.qwen3_5_122b_moe import loader, placement


# ---- shard math ------------------------------------------------------------

def test_shard_routed_experts_ep2():
    assert placement.shard_routed_experts(256, (0, 1)) == [
        (0, 0, 128), (1, 128, 256)]


def test_shard_routed_experts_ep4():
    assert placement.shard_routed_experts(256, (0, 1, 2, 3)) == [
        (0, 0, 64), (1, 64, 128), (2, 128, 192), (3, 192, 256)]


def test_shard_routed_experts_covers_within_uneven_split():
    shards = placement.shard_routed_experts(256, (0, 1, 2))
    assert sum(end - beg for _, beg, end in shards) == 256
    covered = [e for _, beg, end in shards for e in range(beg, end)]
    assert covered == list(range(256))
    assert [d for d, _, _ in shards] == [0, 1, 2]


def test_shard_routed_experts_rejects_bad_devices():
    with pytest.raises(ValueError):
        placement.shard_routed_experts(256, ())
    with pytest.raises(ValueError):
        placement.shard_routed_experts(256, (0, 0))
    with pytest.raises(ValueError):
        placement.shard_routed_experts(2, (0, 1, 2))  # too few experts


# ---- plan masks + ABI ------------------------------------------------------

def test_build_plan_ep2_masks():
    plan = placement.build_plan("ep2")
    assert plan.ep_group == 0b11
    assert plan.mixer_group == 0b11  # DP-attention: BOTH devices are mixers (G2.2)
    assert plan.tp_degree == 1 and plan.pp_stages == 1


def test_build_plan_ep4_masks():
    plan = placement.build_plan("ep4")
    assert plan.ep_group == 0b1111
    assert plan.mixer_group == 0b1111  # DP-attention: ALL four devices are mixers


def test_ep2_ep4_mixers_are_full_dp_attention_set():
    # G2.2/G2.6 require every ep device to run the mixer+router+attention, so the
    # mixer origin set must equal the ep device set — not a single origin.
    assert placement.placement_for("ep2").mixer_devices == (0, 1)
    assert placement.placement_for("ep4").mixer_devices == (0, 1, 2, 3)
    assert set(placement.placement_for("ep2").mixer_devices) == \
        set(placement.placement_for("ep2").expert_devices)
    assert set(placement.placement_for("ep4").mixer_devices) == \
        set(placement.placement_for("ep4").expert_devices)


def test_build_plan_single_looks_like_default():
    plan = placement.build_plan("single")
    assert plan == Deployment(inflight_quota=1) or (
        plan.ep_group == 0 and plan.mixer_group == 0 and plan.tp_degree == 1)


def test_plan_bytes_carry_ep_and_mixer_masks():
    # The 16-byte ParallelPlan header is byte-walked; prove the masks land at
    # their ABI offsets (see python/tapid/bench/abi.py ParallelPlan).
    plan = placement.build_plan("ep2")
    raw = plan.plan_bytes()
    assert len(raw) == 16
    assert raw[2] == 0b11      # ep_group
    assert raw[3] == 0b11      # mixer_group
    assert raw[0] == 1         # tp_degree
    assert raw[4] == 1         # pp_stages


def test_inflight_quota_is_recorded_in_plan_bytes():
    plan = placement.build_plan("ep2", inflight_quota=2)
    # ParallelPlan layout: 8 header bytes (6 single-byte fields + 3-x-u16
    # pp_split) then inflight_quota at offset 12.
    assert plan.plan_bytes()[12] == 2


# ---- supported vs blocked policy -------------------------------------------

def test_supported_gates_are_exactly_the_runnable_set():
    assert placement.supported_gates() == ["single", "ep2", "ep2-skew", "ep4", "ep8", "afd-1a1f", "afd-2a2f", "afd-1a3f"]


def test_ep8_shards_and_plan_preserve_all_experts():
    p = placement.placement_for("ep8")
    shards = p.routed_expert_shards()
    assert shards == [(d, d * 32, (d + 1) * 32) for d in range(8)]
    plan = placement.build_plan("ep8")
    assert plan.plan_bytes()[2:4] == bytes([255, 255])
    assert p.mixer_devices == p.expert_devices == tuple(range(8))


def test_afd_gates_have_disjoint_mixer_and_expert_masks():
    for gate in ("afd-1a1f", "afd-2a2f", "afd-1a3f"):
        assert placement.blocker_for(gate) is None
        plan = placement.build_plan(gate)
        assert plan.mixer_group and plan.ep_group
        assert not (plan.mixer_group & plan.ep_group)


def test_unknown_gate_is_reported():
    assert placement.blocker_for("tp8") is not None


def test_placement_for_skew_carries_explicit_shards():
    p = placement.placement_for("ep2-skew")
    assert p.routed_expert_shards() == [
        (0, 0, 256), (1, 256, 256)]


def test_placement_for_ep2_contiguous():
    p = placement.placement_for("ep2")
    assert p.routed_expert_shards() == [(0, 0, 128), (1, 128, 256)]


# ---- bundle routing --------------------------------------------------------

def _recorded_loader(monkeypatch):
    calls = {"dense": [], "experts": []}

    def fake_dense(raw):
        calls["dense"].append(raw)
        return ["dense"]  # placeholder bundle

    def fake_experts(raw, device=None, expert_ids=None, include_shared=True):
        calls["experts"].append(
            (device, list(expert_ids) if expert_ids is not None else None,
             include_shared))
        return ["expert"]  # placeholder binding

    monkeypatch.setattr(loader, "build_dense_weights", fake_dense)
    monkeypatch.setattr(loader, "build_expert_bindings", fake_experts)
    return calls


def test_loaded_model_routes_dense_to_mixers_and_experts_to_owners(monkeypatch):
    calls = _recorded_loader(monkeypatch)
    deployment = placement.build_plan("ep2")
    model = placement.build_loaded_model_for_plan(
        {}, deployment, gpu_ids=(0, 1), placement=placement.placement_for("ep2"))

    assert set(model.dense) == {0, 1}          # mixer only
    assert set(model.experts) == {0, 1}     # both expert owners + shared on mixer
    expert_calls = {(c[0], tuple(c[1] or ()), c[2]) for c in calls["experts"]}
    assert ("cuda:0", tuple(range(0, 128)), False) in expert_calls
    assert ("cuda:0", (), True) in expert_calls            # shared expert on mixer
    assert ("cuda:1", tuple(range(128, 256)), False) in expert_calls


def test_loaded_model_skew_omits_empty_shard_and_binds_shared(monkeypatch):
    calls = _recorded_loader(monkeypatch)
    deployment = placement.build_plan("ep2-skew")
    model = placement.build_loaded_model_for_plan(
        {}, deployment, gpu_ids=(0, 1),
        placement=placement.placement_for("ep2-skew"))

    expert_calls = {(c[0], tuple(c[1] or ()), c[2]) for c in calls["experts"]}
    assert ("cuda:0", tuple(range(0, 256)), False) in expert_calls
    assert ("cuda:0", (), True) in expert_calls            # shared expert
    # dev1 is a zero-destination: no routed expert binding materialized.
    assert not any(c[0] == "cuda:1" and not c[2] for c in calls["experts"])


def test_loaded_model_stubs_idle_ranks(monkeypatch):
    calls = _recorded_loader(monkeypatch)
    deployment = placement.build_plan("ep2")
    # A 4-GPU session running a 2-GPU gate: devices 2 and 3 are idle and must
    # still have a weight source (the host's "every device bound" check).
    model = placement.build_loaded_model_for_plan(
        {}, deployment, gpu_ids=(0, 1, 2, 3),
        placement=placement.placement_for("ep2"))

    assert model.dense[2] == ["dense"]
    assert model.dense[3] == ["dense"]
    assert model.experts[2] == [] and model.experts[3] == []


def test_loaded_model_rejects_missing_physical_gpu(monkeypatch):
    _recorded_loader(monkeypatch)
    # ep2 needs experts on logical device 1, but the session only launched GPU 0.
    with pytest.raises(ValueError):
        placement.build_loaded_model_for_plan(
            {}, placement.build_plan("ep2"), gpu_ids=(0,),
            placement=placement.placement_for("ep2"))
