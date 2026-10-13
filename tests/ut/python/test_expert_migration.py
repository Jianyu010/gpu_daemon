"""Publication ordering and geometry gates using a fake CUDA transport."""
from contextlib import nullcontext
from types import SimpleNamespace as NS
import sys
import pytest
from tapid.bench.expert_migration import replicate_expert, MigrationSlot

class Tensor:
    def __init__(self,gpu,shape=(2,3)):
        self.device=NS(index=gpu);self.shape=shape;self.dtype='bf16';self.copies=[]
    def numel(self):return self.shape[0]*self.shape[1]
    def element_size(self):return 2
    def copy_(self,other,non_blocking):self.copies.append(other);assert non_blocking
class Event:
    def __init__(self,events,name):self.events=events;self.name=name
    def record(self,stream):self.events.append(self.name)
    def synchronize(self):self.events.append('synchronized')
    def elapsed_time(self,end):assert 'synchronized' in self.events;return 2.5
class Timeline:
    def __init__(self):self.events=[]
    def mark(self,op,event,**fields):
        row=dict(t_ns=len(self.events)*1000000,event=event,**fields);self.events.append(row);return row

def setup(monkeypatch):
    events=[]
    monkeypatch.setitem(sys.modules,'torch',NS(cuda=NS(device=lambda _:nullcontext(),stream=lambda _:nullcontext())))
    source=NS(layer=2,expert_id=17,gate_up=Tensor(0),down=Tensor(0))
    slot=MigrationSlot(Tensor(3),Tensor(3),object(),Event(events,'copy_start'),Event(events,'copy_end'))
    published=[]
    session=NS(active_device_count=2,gpu_ids=[0,3],bind_expert_weights=lambda rank,entries,timeout_ms:published.append((rank,entries)))
    return source,slot,session,events,published,Timeline()

def test_both_matrices_finish_before_table_publication(monkeypatch):
    source,slot,session,events,published,timeline=setup(monkeypatch)
    def bind(rank,entries,timeout_ms):
        assert events==['copy_start','copy_end','synchronized']
        assert slot.gate_up.copies==[source.gate_up] and slot.down.copies==[source.down]
        published.append((rank,entries))
    session.bind_expert_weights=bind
    updated,report=replicate_expert(session,source,1,[],timeline,'move',slot=slot)
    assert published==[(1,updated)] and report['bytes']==24 and report['cuda_copy_ms']==2.5
    names=[e['event'] for e in timeline.events]
    assert names.index('weights_copy_end')<names.index('router_publish_begin')<names.index('router_publish_end')

@pytest.mark.parametrize('bad',['shape','dtype','device','rank','already_owned'])
def test_invalid_slot_or_target_never_publishes(monkeypatch,bad):
    source,slot,session,events,published,timeline=setup(monkeypatch)
    previous=[];rank=1
    if bad=='shape':slot.down.shape=(3,2)
    if bad=='dtype':slot.down.dtype='f32'
    if bad=='device':slot.down.device.index=0
    if bad=='rank':rank=2
    if bad=='already_owned':previous=[source]
    with pytest.raises(ValueError):replicate_expert(session,source,rank,previous,timeline,'move',slot=slot)
    assert not published and not events
