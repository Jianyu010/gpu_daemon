from types import SimpleNamespace
import pytest
from tapid.bench.moe_sim_help import SimulationHelpPolicy, original_simulation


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
