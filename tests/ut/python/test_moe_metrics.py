import pytest
from tapid.bench.moe_metrics import SCHEMA, analyse, imbalance, worker_utilisation, worker_body_occupancy
from tapid.bench.moe_balance import Demand, Helper, HotReplicaPolicy


def event(op, name, ns, **fields):
    return dict(schema=SCHEMA, operation_id=str(op), event=name, t_ns=ns,
                clock_domain="host_monotonic", **fields)


def test_all_workerop_occupancy_includes_transport_and_auditable_denominator():
    profile = {"capture_span_ns": 100, "worker": {"ops": {
        "expert": {"body_total_ns_estimate": 80, "jobs_seen": 2, "timing_samples": 2, "sample_scale": 1},
        "core_ep_recv": {"body_total_ns_estimate": 20},
    }}}
    result = worker_body_occupancy([profile], 2)
    assert result["worker_op_utilisation"] == [0.5]
    assert result["worker_compute_utilisation"] == [0.4]
    assert result["worker_transport_utilisation"] == [0.1]
    assert result["worker_capacity_ns"] == [200]
    assert result["operator_body"][0]["expert"]["timing_samples"] == 2
    assert worker_body_occupancy([dict(profile, capture_span_ns=0)], 2)["worker_op_utilisation"] == [None]
    empty = {"capture_span_ns": 100, "worker": {"ops": {}}}
    assert worker_body_occupancy([empty], 2)["worker_op_utilisation"] == [0]


def test_all_workerop_body_gate_catches_invalid_transport_and_total_overcapacity():
    for amount in (float("nan"), -1, 210):
        profile = {"capture_span_ns": 100, "worker": {"ops": {
            "core_ep_recv": {"body_total_ns_estimate": amount}}}}
        with pytest.raises(ValueError):
            worker_body_occupancy([profile], 2)


def test_transfer_is_separate_from_ready_and_missing_is_not_zero():
    rows = [event(1,"weights_copy_begin",0),event(1,"weights_copy_end",2_000_000),
            event(1,"router_publish_end",8_000_000),event(2,"weights_copy_begin",0)]
    m = analyse(rows,min_samples=1)["metrics"]
    assert m["weight_transfer"]["p50_ms"] == 2
    assert m["weight_service_ready"]["p50_ms"] == 8
    assert m["weight_transfer"]["verdict"] == "incomplete"
    assert m["weight_transfer"]["missing_operations"] == ["2"]
    assert m["token_transfer"]["p50_ms"] is None


def test_clock_domains_and_duplicate_boundaries_are_rejected():
    rows = [event(1,"token_send_begin",1),event(1,"token_arrive",2)]
    rows[1]["clock_domain"] = "gpu_1_globaltimer"
    with pytest.raises(ValueError,match="cross-clock"):analyse(rows)
    with pytest.raises(ValueError,match="duplicate"):analyse([rows[0],rows[0]])


def test_uncertainty_cannot_falsely_prove_millisecond_sla():
    rows = [event(1,"scale_requested",0,mode="warm"),
            event(1,"all_added_ranks_compute_begin",12_000_000,
                  t_lower_ns=8_000_000,mode="warm")]
    metric=analyse(rows,min_samples=1)["metrics"]["warm_expansion"]
    assert metric["verdict"] == "clock_uncertainty"
    assert metric["p95_lower_ms"] == 8
    assert metric["p95_ms"] == 12


def test_cold_and_warm_do_not_share_statistics():
    rows=[]
    for op,mode,ms in [(1,"warm",2),(2,"cold",3500)]:
        rows += [event(op,"scale_requested",0,mode=mode),
                 event(op,"all_added_ranks_compute_begin",ms*1_000_000,mode=mode)]
    m=analyse(rows,min_samples=1)["metrics"]
    assert m["warm_expansion"]["verdict"] == "pass"
    assert m["cold_expansion"]["verdict"] == "fail"


def test_idle_eligible_ranks_and_worker_normalisation():
    assert imbalance([100,0,0,0])["max_over_mean"] == 4
    assert imbalance([0,0])["max_over_mean"] is None
    assert worker_utilisation(1000,10,200) == .5
    with pytest.raises(ValueError):worker_utilisation(2100,10,200)


def test_policy_accounts_for_transfer_cost_capacity_and_cooldown():
    policy=HotReplicaPolicy(cooldown_ms=50)
    d=Demand(34,21,0,100,1_000_000)
    helpers=[Helper(1,2_000_000,0,1_000_000), Helper(2,500_000,0,1_000_000)]
    choice=policy.choose([d],helpers,[100,0,0],0)
    assert choice.helper == 1 and choice.predicted_tmt_ms == 1
    policy.reserve(choice)
    assert policy.choose([d],helpers,[100,0,0],1) is None
    policy.finish(choice,2,success=False)
    assert policy.choose([d],helpers,[100,0,0],49_000_000) is None
    assert policy.choose([d],helpers,[100,0,0],51_000_000).helper == 1
    assert policy.choose([d],[Helper(1,2_000_000,0,1000)],[100,0],60_000_000) is None


def test_reserved_bytes_prevent_double_booking_helper_hbm():
    policy=HotReplicaPolicy()
    helper=[Helper(1,1_500_000,0,1_000_000)]
    a=policy.choose([Demand(0,7,0,100,1_000_000)],helper,[100,0],0)
    policy.reserve(a)
    assert policy.choose([Demand(1,8,0,100,1_000_000)],helper,[100,0],0) is None
