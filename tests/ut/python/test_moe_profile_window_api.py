"""CPU API gates; the real native Window rerun is recorded separately."""
from types import SimpleNamespace
import pytest
from tapid.bench.abi import Abi, N_TRACE, TapidError
from tapid.bench.session import Session

@pytest.mark.parametrize('capacity', [4096,65536])
def test_trace_capacity_comes_from_loaded_library(capacity):
    abi=Abi.__new__(Abi)
    abi.values=[0]*N_TRACE+[capacity]
    assert abi.trace_capacity==capacity

def test_old_library_cannot_silently_guess_trace_capacity():
    abi=Abi.__new__(Abi);abi.values=[0]*N_TRACE
    with pytest.raises(TapidError,match='rebuild'): _=abi.trace_capacity

def test_explicit_window_can_close_after_multiple_fetched_requests():
    calls=[]
    class Lib:
        def tapid_reset_core_profile(self,h,rank,mode):calls.append(('reset',rank,mode));return 0
        def tapid_finish_core_profile_window(self,h,rank):calls.append(('finish',rank));return 0
    session=Session.__new__(Session);session._handle=object();session._lib=Lib()
    session.abi=SimpleNamespace(core_profile_size=1,last_error=lambda:'error')
    for rank in [0,1]:session.reset_core_profile(3,rank)
    calls.extend([('fetched',1),('fetched',2)])
    for rank in [0,1]:session.finish_core_profile_window(rank)
    assert calls==[('reset',0,3),('reset',1,3),('fetched',1),('fetched',2),('finish',0),('finish',1)]
    session._handle=None
