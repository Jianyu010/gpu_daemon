import pytest
from tapid.bench.abi import TapidError
from tapid.bench.session import Session

def test_partial_launch_failure_closes_peers_before_releasing_borrowed_weights():
    session = Session.__new__(Session)
    borrowed = object()
    session._handle = object()
    session._launched = False
    session._bound_keepalive = [borrowed]
    class Library:
        closed = 0
        def tapid_launch(self, handle):
            return -6
        def tapid_close(self, handle):
            assert session._bound_keepalive == [borrowed]
            self.closed += 1
    class Abi:
        def last_error(self):
            return "omni_entry launch on gpu 1: out of memory"
    session._lib = Library()
    session.abi = Abi()
    with pytest.raises(TapidError, match="gpu 1: out of memory"):
        session.launch()
    assert session._lib.closed == 1
    assert session._handle is None
    assert session._bound_keepalive == []
    with pytest.raises(TapidError, match="closed"):
        session.launch()
    session.close()
    assert session._lib.closed == 1

