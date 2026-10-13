from types import SimpleNamespace
import pytest
from tapid.bench.moe_worker_timeline import decode_worker_intervals,active_and_wait,per_layer_utilisation
from tapid.bench.session import Session
from tapid.bench.abi import IssueTraceRecord,TRACE_EVENT_NAMES

CAL=dict(offset_lower_ns=10,offset_upper_ns=20)
REG=[('WorkerOp',7,'moe_down')]
def pair():
    begin=dict(round=0,event=32,reserve_peak=0,free_before=7,free_after=8,reserved_n=1,
        source_dblock=4,sink_dblock=10,layer_idx=0,pc=2,batch_id=3,src_device=1,clock_ns=100)
    return [begin,{**begin,'round':1,'event':33,'clock_ns':150}]
def decode(records,capacity=4096):
    return decode_worker_intervals(records,REG,1,CAL,CAL,trace_capacity=capacity)

def test_actual_pair_keeps_device_duration_and_clock_uncertainty():
    row=decode(pair())[0]
    assert row['duration_ns']==50 and (row['start_ns'],row['end_ns'])==(115,165)
    assert (row['start_lower_ns'],row['end_upper_ns'])==(110,170)
    assert TRACE_EVENT_NAMES[32]=='WorkerBodyBegin' and TRACE_EVENT_NAMES[33]=='WorkerBodyEnd'

@pytest.mark.parametrize('capacity',[4096,65536])
def test_full_or_wrapped_ring_is_never_accepted_as_a_complete_window(capacity):
    records=[{**pair()[i%2],'round':i} for i in range(capacity)]
    with pytest.raises(ValueError,match='wrapped|missing'):decode(records,capacity)
    with pytest.raises(ValueError):decode([{**r,'round':r['round']+capacity} for r in pair()],capacity)

@pytest.mark.parametrize('change',['missing','duplicate','negative','unknown','rank','orphan','metadata','layer'])
def test_malformed_capture_is_rejected(change):
    rows=pair()
    if change=='missing':rows.pop()
    if change=='duplicate':rows.append(rows[0])
    if change=='negative':rows[1]['clock_ns']=99
    if change=='unknown':rows=[{**r,'free_before':99} for r in rows]
    if change=='rank':rows=[{**r,'src_device':0} for r in rows]
    if change=='orphan':rows=rows[1:]
    if change=='metadata':rows[1]['free_after']=9
    if change=='layer':rows+=[{**r,'round':r['round']+2,'layer_idx':3} for r in pair()]
    with pytest.raises(ValueError):decode(rows)

def test_session_reads_entire_compiled_ring_and_calls_decoder():
    s=Session.__new__(Session);s._handle=None;s.abi=SimpleNamespace(trace_capacity=4096)
    seen=[]
    def read(rank,cap):
        seen.append((rank,cap))
        result=[]
        for row in pair():
            record=IssueTraceRecord()
            for key,value in row.items():setattr(record,key,value)
            result.append(record)
        return result
    s.read_trace=read;s.registry=lambda:REG
    assert s.read_worker_intervals(1,CAL,CAL)[0]['duration_ns']==50
    assert seen==[(1,4096)]

def test_utilisation_sums_workers_while_activity_unions_time():
    rows=[dict(layer=0,start_ns=10,end_ns=40),dict(layer=0,start_ns=20,end_ns=50)]
    assert active_and_wait(rows,0,100)==([[10,50]],[[0,10],[50,100]])
    metric=per_layer_utilisation(rows,[(0,0,100)],2)[0]
    assert metric['worker_op_utilisation']==.3 and metric['any_worker_active_fraction']==.4
