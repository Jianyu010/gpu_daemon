import pytest
from tapid.bench.moe_balance import Demand, Helper, HotReplicaPolicy

BYTES = 18 * 1024 * 1024

def helper(*, free=BYTES, queue=0, rate=BYTES):
    return Helper(1, free, queue, rate)

def demand(expert=0, queue=20):
    return Demand(0, expert, 0, queue, BYTES)

def test_copy_is_rejected_when_queue_saving_cannot_pay_for_transfer():
    policy = HotReplicaPolicy()
    assert policy.choose([demand(queue=1)], [helper()], [10, 0], 0) is None
    chosen = policy.choose([demand()], [helper()], [10, 0], 0)
    assert chosen.helper == 1
    assert chosen.predicted_tmt_ms == 1
    assert chosen.predicted_queue_saving_ms == 9

def test_pending_replica_reserves_hbm_before_another_expert_is_selected():
    policy = HotReplicaPolicy()
    small = helper(free=BYTES + 1024)
    chosen = policy.choose([demand()], [small], [10, 0], 0)
    policy.reserve(chosen)
    assert policy.choose([demand(1)], [small], [10, 0], 0) is None
    policy.finish(chosen, 1, success=False)
    assert policy.choose([demand(1)], [small], [10, 0], 2) is not None

def test_failure_cooldown_and_success_residency_prevent_repeat_copies():
    policy = HotReplicaPolicy(cooldown_ms=50)
    chosen = policy.choose([demand()], [helper()], [10, 0], 0)
    policy.reserve(chosen)
    policy.finish(chosen, 0, success=False)
    assert policy.choose([demand()], [helper()], [10, 0], 49_000_000) is None
    retry = policy.choose([demand()], [helper()], [10, 0], 50_000_000)
    policy.reserve(retry)
    policy.finish(retry, 50_000_000, success=True)
    assert policy.choose([demand()], [helper()], [10, 0], 100_000_000) is None

def test_hysteresis_retains_a_hot_state_until_the_release_threshold():
    policy = HotReplicaPolicy(trigger_ratio=1.3, release_ratio=1.1)
    assert policy.choose([demand()], [helper()], [12, 8], 0) is None
    assert policy.choose([demand()], [helper()], [14, 6], 1) is not None
    assert policy.choose([demand()], [helper()], [12, 8], 2) is not None
    assert policy.choose([demand()], [helper()], [11, 9], 3) is None
    assert policy.choose([demand()], [helper()], [12, 8], 4) is None

def test_busy_helpers_and_zero_load_do_not_trigger_work():
    policy = HotReplicaPolicy()
    assert policy.choose([demand()], [helper(queue=10)], [10, 0], 0) is None
    assert policy.choose([demand()], [helper()], [0, 0], 1) is None
    with pytest.raises(ValueError):
        policy.choose([demand()], [helper(rate=0)], [10, 0], 2)


def test_safety_reserve_is_kept_after_pending_weight_reservations():
    policy = HotReplicaPolicy(hbm_reserve_bytes=1024)
    assert policy.choose([demand()], [helper(free=BYTES + 1023)], [10, 0], 0) is None
    assert policy.choose([demand()], [helper(free=BYTES + 1024)], [10, 0], 0) is not None
    with pytest.raises(ValueError, match="HBM reserve"):
        HotReplicaPolicy(hbm_reserve_bytes=-1)


def test_third_replica_uses_marginal_saving_and_waits_for_previous_publication():
    policy = HotReplicaPolicy(cooldown_ms=0)
    helpers = [helper(), Helper(2, BYTES, 0, BYTES)]
    first = policy.choose([demand()], helpers, [20, 0, 0], 0)
    assert first.predicted_queue_saving_ms == 9
    policy.reserve(first)
    assert policy.choose([demand()], helpers, [20, 0, 0], 1) is None
    policy.finish(first, 2, success=True)
    third = policy.choose([demand()], helpers, [20, 0, 0], 3)
    assert third.helper == 2
    assert third.predicted_queue_saving_ms == pytest.approx(20 / 6 - 1)


def test_existing_owner_count_is_part_of_the_cost_model():
    policy = HotReplicaPolicy()
    already_replicated = Demand(0, 0, 0, 20, BYTES, base_replicas=2)
    decision = policy.choose([already_replicated], [helper()], [20, 0], 0)
    assert decision.predicted_queue_saving_ms == pytest.approx(20 / 6 - 1)


def test_safe_publication_cost_cannot_be_omitted_from_the_copy_decision():
    policy = HotReplicaPolicy()
    fast_dma_slow_bind = Helper(1, BYTES, 0, BYTES, copy_fixed_ms=10)
    assert policy.choose([demand()], [fast_dma_slow_bind], [20, 0], 0) is None

