import pytest
from tapid.bench.moe_controller import ReplicaController


def observation(a,b):
    return [{"expert_telemetry":{"0":{
        "1":{"routed_tokens":32 if a>b else 16,"jobs":4,"body_ns":a},
        "2":{"routed_tokens":16 if a>b else 32,"jobs":2,"body_ns":b}}}},
        {"expert_telemetry":{}}]


def controller():
    return ReplicaController({(0,1):0,(0,2):0},{1:1000},weight_bytes=100,
        copy_cost_ms=1,workers=1,alpha=1,cooldown_ms=5,hbm_reserve_bytes=100)


def test_live_backlog_and_measured_body_drive_publication_shift_and_idle_retraction():
    c=controller()
    a=c.observe(observation(10_000_000,1_000_000),completed_requests=2,waiting_requests=10,now_ns=0)
    assert a['kind']=='replicate' and a['decision']['expert']==1
    d=c.reserve(a)
    c.published(d,0,success=True)
    assert c.observe(observation(1_000_000,10_000_000),completed_requests=2,
        waiting_requests=10,now_ns=1)['kind']=='hold'
    r=c.observe(observation(1_000_000,10_000_000),completed_requests=2,
        waiting_requests=10,now_ns=6_000_000)
    assert r['kind']=='retract' and r['reason']=='hotspot_shift'
    c.retracted(r,6_000_000)
    service=dict(c.service_ms)
    a=c.plan(r['observation'],6_000_001)
    assert a['kind']=='replicate' and a['decision']['expert']==2
    assert c.service_ms==service
    c.published(c.reserve(a),6_000_001,success=True)
    r=c.observe(observation(1_000_000,10_000_000),completed_requests=2,
        waiting_requests=0,now_ns=6_000_002)
    assert r['kind']=='retract' and r['reason']=='backlog_drained'


def test_no_backlog_no_replica_and_missing_telemetry_rejected():
    c=controller()
    assert c.observe(observation(10_000_000,0),completed_requests=2,
        waiting_requests=0,now_ns=0)['kind']=='hold'
    with pytest.raises(ValueError,match='actual routed-token'):
        c.observe([{}],completed_requests=1,waiting_requests=1,now_ns=0)


def test_failed_publication_does_not_mark_resident_and_hbm_reserve_is_respected():
    c=controller()
    a=c.observe(observation(10_000_000,0),completed_requests=1,waiting_requests=10,now_ns=0)
    c.published(c.reserve(a),0,success=False)
    assert not c.bindings
    c.helpers={1:150}
    assert c.observe(observation(10_000_000,0),completed_requests=1,
        waiting_requests=10,now_ns=6_000_000)['kind']=='hold'
