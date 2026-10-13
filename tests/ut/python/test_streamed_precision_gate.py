from copy import deepcopy
import pytest
from tapid.bench.precision_gate import assess_streamed

def fixture():
    output=dict(passed=True,finite=True,sha256='same')
    layer=dict(output=output,router_set_mismatch_rows=[],router_order_mismatch_rows=0)
    return dict(layers=2,completed_layers=2,cases={f'4-r{r}':dict(layers={str(l):deepcopy(layer) for l in range(2)},final=deepcopy(output)) for r in range(2)})

def test_matching_numerics_routes_and_every_layer_repeat_pass():
    report=assess_streamed(fixture(),[4],2)
    assert report['passed'] and report['router_gate_passed'] and report['intermediate_repeat_identity']['4']

@pytest.mark.parametrize('changed',['set','order','intermediate_repeat','nonfinite','incomplete','resident'])
def test_no_numerical_pass_can_hide_another_failed_acceptance_gate(changed):
    report=fixture();layer=report['cases']['4-r1']['layers']['0']
    if changed=='set':layer['router_set_mismatch_rows']=[666]
    if changed=='order':layer['router_order_mismatch_rows']=1
    if changed=='intermediate_repeat':layer['output']['sha256']='different'
    if changed=='nonfinite':layer['output']['finite']=False
    if changed=='incomplete':report['cases']['4-r1']['layers'].pop('1')
    if changed=='resident':report['resident_bitwise_equivalence']={'4':False}
    result=assess_streamed(report,[4],2)
    assert not result['passed']
    if changed in ('set','order'):
        assert result['numerical_gate_passed'] and not result['router_gate_passed']
