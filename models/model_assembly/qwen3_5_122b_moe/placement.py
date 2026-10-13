"""Multi-card EP/AFD deployment sharding + plan construction (issue #188 G2.2-G2.7).

This module is the *loader-owned* half of the deployment decision that is NOT part
of the ``ParallelPlan`` ABI (see ``tapid.bench.session.Deployment.expert_placement``
and the design spec §6.5 / §8.5). It turns a gate name ("ep2", "afd-1a1f", ...) into:

  * the ``Deployment`` whose ``ep_group`` / ``mixer_group`` / ``inflight_quota``
    drive the core_ep_dispatch / core_ep_return fan-out masks, and
  * an ``ExpertPlacement`` that the fixture loader uses to shard routed experts
    and replicate dense + shared-expert weights across the launched devices.

Everything here is pure Python over the fixture constants and is CPU-testable
(see tests/ut/python/test_qwen35_122b_placement.py). No CUDA, no transformers.

It is also the single place that records which deployments the CURRENT
production host feed actually supports, and why the rest are blocked.

G2.2/G2.6 are DP-attention: every device runs the mixer + router + attention and
is a dispatch *origin*, so ``mixer_group`` must be the full ep mask (EP2 -> 0b11,
EP4 -> 0b1111). The host sends each request to one
mixer device, choosing the shortest queue and rotating ties. Actual feed origins
are recorded by trace builds and audited alongside the numerical results.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from tapid.bench.session import Deployment, LoadedModel

from . import loader

NUM_EXPERTS = loader.NUM_EXPERTS


class UnsupportedDeployment(RuntimeError):
    """A gate depends on a production path that does not exist yet.

    Raised *instead of* fabricating a PASS or silently skipping: the message
    names the exact production blocker and its source location so the primary
    can decide whether to build the missing path.
    """


@dataclass(frozen=True)
class ExpertPlacement:
    """Loader-owned expert/weight layout for one multi-card deployment.

    ``mixer_devices`` run the mixer + router and host the shared expert (they are
    the dispatch *origins*); ``expert_devices`` own the routed experts. A device
    may appear in both (EP co-location) or neither (an idle rank during a
    reduced-card redeploy). Every launched device still needs some weight source
    bound, which the loader satisfies independently of this struct.

    ``shards`` is an optional explicit ``((device, beg, end), ...)`` override for
    skewed placements (e.g. a device owning zero routed experts); when None the
    experts split contiguously across ``expert_devices``.
    """

    mixer_devices: tuple[int, ...]
    expert_devices: tuple[int, ...]
    shards: tuple = None

    def routed_expert_shards(self):
        if self.shards is not None:
            return list(self.shards)
        return shard_routed_experts(NUM_EXPERTS, self.expert_devices)


# ---- routed-expert sharding -------------------------------------------------


def shard_routed_experts(n_experts: int, devices: Sequence[int]):
    """Contiguous [beg, end) routed-expert ranges, one per device, in order.

    The expert id space is split as evenly as possible while keeping each shard
    a contiguous run so ``ComputeExpertPlacement`` (which only records residency,
    not ownership) and the contiguous self-lane dispatch agree.
    """
    if not devices:
        raise ValueError("shard_routed_experts needs at least one device")
    if any(d < 0 for d in devices) or len(set(devices)) != len(devices):
        raise ValueError(f"devices must be distinct non-negative ids: {devices}")
    if n_experts < len(devices):
        raise ValueError(f"cannot shard {n_experts} experts across {len(devices)} devices")
    n = len(devices)
    base, rem = divmod(n_experts, n)
    shards = []
    cursor = 0
    for i, device in enumerate(devices):
        size = base + (1 if i < rem else 0)
        shards.append((int(device), cursor, cursor + size))
        cursor += size
    return shards


# ---- per-gate plan + placement ---------------------------------------------

# Gate name -> (ep_group, mixer_group, routed expert devices) plus an optional
# explicit `shards` override ((device, beg, end) tuples) for skewed placements.
# When `shards` is absent the routed experts split contiguously (see
# shard_routed_experts). `mixers` is the dispatch-origin set: under DP-attention
# every mixer device runs the mixer + router + attention, so it is the full ep
# device set (G2.2/G2.6).
_GATES: dict[str, dict] = {
    # Single card: everything self-lane. ep_group/mixer_group are 0 (off) so the
    # plan is byte-identical to Deployment() and lowering is a verbatim no-op for
    # the unmarked/self-lane path.
    "single": dict(ep_group=0, mixer_group=0, experts=(0,), mixers=(0,)),
    # EP2 (G2.2, DP-attention): dev0/dev1 both run the mixer+router+attention;
    # routed experts split 0-127 / 128-255 across the same two devices.
    "ep2": dict(ep_group=0b11, mixer_group=0b11, experts=(0, 1), mixers=(0, 1)),
    # EP2 skewed (G2.3): every routed expert lives on dev0 so dev1 receives zero
    # routed rows — the zero-destination fan-out is still published and the run
    # must complete and return its budget. dev1 still runs the DP mixer.
    "ep2-skew": dict(ep_group=0b11, mixer_group=0b11, experts=(0, 1), mixers=(0, 1),
                     shards=((0, 0, NUM_EXPERTS), (1, NUM_EXPERTS, NUM_EXPERTS))),
    # EP4 (G2.6 first half, DP-attention): all four devices run the mixer and
    # each owns a contiguous 64-expert shard.
    "ep4": dict(ep_group=0b1111, mixer_group=0b1111, experts=(0, 1, 2, 3),
                mixers=(0, 1, 2, 3)),
    "ep8": dict(ep_group=0xff, mixer_group=0xff, experts=tuple(range(8)),
                mixers=tuple(range(8))),
    # AFD 1A+1F: mixer on dev0, all 256 routed experts on dev1 (disjoint sets).
    "afd-1a1f": dict(ep_group=0b10, mixer_group=0b01, experts=(1,), mixers=(0,)),
    # AFD 2A+2F: mixers on dev0/dev1, routed experts on dev2/dev3.
    "afd-2a2f": dict(ep_group=0b1100, mixer_group=0b0011, experts=(2, 3),
                     mixers=(0, 1)),
    # AFD 1A+3F: one mixer on dev0; 256 routed experts split 86/85/85
    # across dev1/dev2/dev3. The shared expert remains on the mixer origin.
    "afd-1a3f": dict(ep_group=0b1110, mixer_group=0b0001,
                     experts=(1, 2, 3), mixers=(0,)),
}


def supported_gates() -> list[str]:
    """Gates whose placement/plan path exists end to end, in roadmap order.

    ``k2`` and ``redeploy`` are runner-level modes layered on ``ep2`` (and, for
    redeploy, on the AFD stage); they are not distinct gates.
    """
    return ["single", "ep2", "ep2-skew", "ep4", "ep8", "afd-1a1f", "afd-2a2f", "afd-1a3f"]


# G2.5: {dev0} -> EP2 -> AFD-1A+1F in one process. The final AFD stage is what
# makes redeploy PENDING until the mixer-aware host feed lands.
REDEPLOY_SEQUENCE = (("single", 1), ("ep2", 1), ("afd-1a1f", 1))

# Runner modes that reuse an existing gate's masks/placement.
_UNDERLYING_GATE = {"k2": "ep2"}

_FULL48_BLOCKER = (
    "Use qwen35_122b_full48.py with an EP4 deployment and a 48-layer streamed "
    "reference. This fixture runner uses four layers. EP4 needs 3120 expert "
    "table slots per device. Other full48 placements need measured HBM fit "
    "and their own acceptance runners."
)


def blocker_for(gate: str, *, allow_afd: bool = False) -> str | None:
    """The concrete production blocker for a gate, or None when it is supported.

    ``allow_afd`` is retained for compatibility with earlier harness commands.
    Mixer-aware host feeding is implemented, so AFD needs no feature override.
    """
    if gate == "full48":
        return _FULL48_BLOCKER
    if gate == "k2":
        return blocker_for("ep2", allow_afd=allow_afd)
    if gate == "redeploy":
        stages = [name for name, _quota in REDEPLOY_SEQUENCE]
        for stage in stages:
            blocker = blocker_for(stage, allow_afd=allow_afd)
            if blocker is not None:
                return (
                    f"redeploy G2.5 ({' -> '.join(stages)}) is PENDING: stage "
                    f"{stage!r} is blocked -> {blocker}"
                )
        return None
    if gate not in _GATES:
        return f"unknown gate {gate!r} (known: {sorted(_GATES)})"
    return None


def build_plan(gate: str, *, inflight_quota: int = 1,
               allow_afd: bool = False) -> Deployment:
    """Build the Deployment (ParallelPlan fields) for a gate.

    Raises UnsupportedDeployment for a blocked gate so a run never proceeds
    past an unsupported path.
    """
    gate = _UNDERLYING_GATE.get(gate, gate)
    blocker = blocker_for(gate, allow_afd=allow_afd)
    if blocker is not None:
        raise UnsupportedDeployment(f"{gate}: {blocker}")
    spec = _GATES[gate]
    return Deployment(
        ep_group=spec["ep_group"],
        mixer_group=spec["mixer_group"],
        residual_owner=0,
        inflight_quota=inflight_quota,
    )


def placement_for(gate: str) -> ExpertPlacement:
    gate = _UNDERLYING_GATE.get(gate, gate)
    if gate == "redeploy":
        gate = REDEPLOY_SEQUENCE[0][0]  # first-stage placement (single)
    spec = _GATES[gate]
    return ExpertPlacement(mixer_devices=spec["mixers"],
                           expert_devices=spec["experts"],
                           shards=spec.get("shards"))


# ---- weight sharding --------------------------------------------------------


def build_loaded_model_for_plan(
    raw: Mapping[str, object],
    deployment: Deployment,
    gpu_ids: Sequence[int],
    *,
    placement: ExpertPlacement | None = None,
) -> LoadedModel:
    """Shard the four-layer fixture into per-device dense + expert bundles.

    * dense (mixer + router + norms) is replicated on every mixer device;
    * routed experts are split contiguously across the expert devices;
    * the shared expert (id 256) is bound on every mixer device (each is a
      potential dispatch origin, and the shared expert resolves to the origin).

    Every launched device receives at least one weight bundle; a device in
    neither set (idle rank during a reduced-card redeploy) gets a minimal dense
    bundle (the final norm) so it still has a weight source, mirroring the
    existing multi-card idiom in qwen36_tp_2card_golden_check.py.

    Empty expert bundles explicitly clear tables on idle ranks during redeploy.
    """
    placement = placement or placement_for_current(deployment)
    dense_bundles: dict[int, list] = {}
    expert_bundles: dict[int, list] = {}

    dense_all = loader.build_dense_weights(raw)
    for m in placement.mixer_devices:
        dense_bundles[m] = dense_all

    shards = placement.routed_expert_shards()
    device = _device_string(
        placement.expert_devices + placement.mixer_devices, gpu_ids)
    for logical_id, beg, end in shards:
        if beg == end:
            continue  # zero-routed-expert device: publishes zeros but binds none
        expert_bundles[logical_id] = loader.build_expert_bindings(
            raw, device=device[logical_id], expert_ids=range(beg, end),
            include_shared=False,
        )
    for m in placement.mixer_devices:
        shared = loader.build_expert_bindings(
            raw, device=device[m], expert_ids=(), include_shared=True,
        )
        expert_bundles.setdefault(m, []).extend(shared)

    # Idle ranks (present in the session but not in this gate) still need a
    # weight source for the host's "every device bound" check.
    active = set(placement.mixer_devices) | set(placement.expert_devices)
    for logical_id in range(len(gpu_ids)):
        if logical_id in active:
            continue
        if logical_id not in dense_bundles and logical_id not in expert_bundles:
            dense_bundles[logical_id] = [dense_all[-1]]  # final norm as a stub

    for logical_id in range(len(gpu_ids)):
        expert_bundles.setdefault(logical_id, [])
    return LoadedModel(dense=dense_bundles, experts=expert_bundles)


def placement_for_current(deployment: Deployment) -> ExpertPlacement:
    """Recover the placement implied by a plan's masks (single-origin only)."""
    mixers = [d for d in range(8) if (deployment.mixer_group or 1) >> d & 1]
    experts = [d for d in range(8) if deployment.ep_group >> d & 1]
    if not mixers:
        mixers = [0]
    if not experts:
        experts = list(mixers)
    return ExpertPlacement(mixer_devices=tuple(mixers),
                           expert_devices=tuple(experts))


def _device_string(logical_devices: Sequence[int],
                   gpu_ids: Sequence[int]) -> dict[int, str]:
    """Map a logical device id to its physical GPU string for expert materialization."""
    out: dict[int, str] = {}
    for d in set(logical_devices):
        if d >= len(gpu_ids):
            raise ValueError(f"logical device {d} has no physical GPU in {gpu_ids}")
        out[d] = f"cuda:{gpu_ids[d]}"
    return out
