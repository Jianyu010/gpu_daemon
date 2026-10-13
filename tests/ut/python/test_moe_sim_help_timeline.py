from types import SimpleNamespace
import pytest
from tapid.bench.moe_sim_help import SimulationHelpPolicy, original_simulation
from tapid.bench.moe_worker_timeline import decode_worker_intervals, active_and_wait, per_layer_utilisation


def test_original_selection_global_pool_and_exclusive_routes():
    policy=SimulationHelpPolicy([[0]*3,[0]*3],2,[0,2])
    hist=[[80,2,8],[3,7,9]]
    publish=lambda *_: 12.
    grants,_=policy.update(hist,10.,publish)
    assert [(s.layer_idx,s.expert_id) for s in grants]==[(0,1)]
    assert policy.routes()[(0,1)]==[1]
    assert policy.routes()[(0,0)]==[0]
    grants,_=policy.update(hist,13.,publish)
    assert [(s.layer_idx,s.expert_id) for s in grants]==[(1,0)]
    assert policy.manager.pool_used_summary()==[0,2]
    grants,_=policy.update(hist,14.,publish)
    assert not grants
    assert policy.manager.pool_used_summary()==[0,2]
    bindings={r:[SimpleNamespace(layer=l,expert_id=e) for (l,e),ranks in policy.routes().items() if r in ranks] for r in range(2)}
    policy.assert_exclusive_layout(bindings,3)
    bindings[0].append(SimpleNamespace(layer=0,expert_id=1))
    with pytest.raises(ValueError,match="exclusive"): policy.assert_exclusive_layout(bindings,3)


def test_adapter_decisions_match_unmodified_simulator():
    policy=SimulationHelpPolicy([[0]*4],2,[0,3])
    cls,_=original_simulation()
    direct=cls(2,[0,3],0.)
    histogram=[[70,5,7,9]]
    raw=[{e:{0:n} for e,n in enumerate(histogram[0])}]
    for step in range(3):
        direct.step(float(step),raw,policy.strategy,[91])
        expected=[(s.layer_idx,s.expert_id,s.provider_gpu) for s in direct.pending]
        grants,_=policy.update(histogram,float(step),lambda *_: float(step))
        assert [(s.layer_idx,s.expert_id,s.provider_gpu) for s in grants]==expected
        for grant in direct.pending: grant.active=True
        direct.active.extend(direct.pending);direct.pending.clear()
        assert direct.exclusive_routing()==policy.manager.exclusive_routing()


def test_failed_copy_does_not_activate_grant_or_leak_pool():
    policy=SimulationHelpPolicy([[0]*2],2,[0,1])
    def fail(*_): raise RuntimeError("copy rejected")
    with pytest.raises(RuntimeError): policy.update([[90,10]],0.,fail)
    assert policy.manager.pool_used_summary()==[0,0]
    assert not policy.manager.active and not policy.manager.pending
    assert all(r==[0] for r in policy.routes().values())


def trace_pair():
    begin=dict(round=0,event=32,reserve_peak=0,free_before=7,free_after=8,
        reserved_n=1,source_dblock=4,sink_dblock=10,layer_idx=0,pc=2,batch_id=3,
        src_device=1,clock_ns=100)
    end={**begin,"round":1,"event":33,"clock_ns":150}
    return [begin,end]


def test_trace_pair_preserves_device_duration_and_clock_bounds():
    calibration=dict(offset_lower_ns=10,offset_upper_ns=20)
    rows=decode_worker_intervals(trace_pair(),[("WorkerOp",7,"moe_down")],1,calibration,calibration)
    assert rows[0]["duration_ns"]==50
    assert (rows[0]["start_ns"],rows[0]["end_ns"])==(115,165)
    assert rows[0]["start_lower_ns"]==110
    assert rows[0]["end_upper_ns"]==170
    for malformed in [trace_pair()[:1],[{**r,"round":r["round"]+65536} for r in trace_pair()]]:
        with pytest.raises(ValueError): decode_worker_intervals(malformed,[("WorkerOp",7,"moe_down")],1,calibration,calibration)


def test_union_wait_and_worker_utilisation_do_not_double_count_concurrency():
    rows=[dict(layer=0,start_ns=10,end_ns=40),dict(layer=0,start_ns=20,end_ns=50)]
    active,wait=active_and_wait(rows,0,100)
    assert active==[[10,50]] and wait==[[0,10],[50,100]]
    metric=per_layer_utilisation(rows,[(0,0,100)],2)[0]
    assert metric["worker_op_utilisation"]==.3
    assert metric["any_worker_active_fraction"]==.4


def test_mutated_header_layer_is_rejected():
    rows=trace_pair()+[{**r,"round":r["round"]+2,"layer_idx":3,"clock_ns":r["clock_ns"]+100} for r in trace_pair()]
    calibration=dict(offset_lower_ns=0,offset_upper_ns=0)
    with pytest.raises(ValueError,match="inconsistent layer"):
        decode_worker_intervals(rows,[("WorkerOp",7,"moe_down")],1,calibration,calibration)
