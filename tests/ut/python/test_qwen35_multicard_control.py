from pathlib import Path
from types import SimpleNamespace
import importlib.util
import sys
import pytest
import torch

PATH = Path(__file__).resolve().parents[3] / 'python/tapid/bench/qwen35/qwen35_122b_g2_multi.py'
spec = importlib.util.spec_from_file_location('ep_multi_control', PATH)
multi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(multi)


def args():
    return SimpleNamespace(repeats=3, timeout_ms=100, atol=.01, rtol=.01,
                           report_path=None, allow_afd=True)


class SessionProbe:
    abi = None
    def __init__(self, golden):
        self.golden = golden
        self.pending = {}
        self.ids = []
        self.max_pending = 0
    def reset_trace(self, origin):
        self.trace_start = len(self.ids)
    def read_trace(self, origin, max_n):
        ids = self.ids[self.trace_start:]
        return [SimpleNamespace(batch_id=rid,event=event,clock_ns=clock+i)
                for event,clock in [(1,10),(8,20)] for i,rid in enumerate(ids)]
    def submit(self, rid, embedding, rows, cols, **kwargs):
        assert rid not in self.ids
        self.ids.append(rid)
        self.pending[rid] = rows
        self.max_pending = max(self.max_pending, len(self.pending))
    def fetch(self, rid, capacity, **kwargs):
        rows = self.pending.pop(rid)
        assert capacity == self.golden.numel()
        return self.golden.flatten().tolist(), rows, 3072


def test_k2_submits_each_id_once_and_fetches_a_complete_cohort():
    golden = torch.ones(4, 3072)
    s = SessionProbe(golden)
    result = multi._run_k2_cohort(s, {'embed_out': golden, 'final_norm_out': golden}, 4, args())
    assert result['passed']
    assert len(s.ids) == 6 and s.max_pending == 2 and not s.pending


def test_redeploy_runs_single_ep2_afd_in_order_with_unique_requests(monkeypatch):
    golden = torch.ones(4, 3072)
    s = SessionProbe(golden)
    gates = []
    monkeypatch.setattr(multi, '_load_one', lambda session, gate, *a, **k: gates.append(gate))
    result = multi.run_mode(s, 'redeploy', {}, [0,1],
        {4: {'embed_out': golden, 'final_norm_out': golden}}, [4], args())
    assert gates == ['single', 'ep2', 'afd-1a1f']
    assert len(result) == 3 and all(x['passed'] for x in result.values())
    assert len(s.ids) == 12 and len(set(s.ids)) == 12


def test_raw_identity_distinguishes_signed_zero():
    assert multi.bitwise_sha256(torch.tensor([0.])) != multi.bitwise_sha256(torch.tensor([-0.]))


def test_empty_and_single_repeat_cannot_pass():
    for outputs in ([], [torch.ones(1)]):
        with pytest.raises(ValueError, match='at least two'):
            multi._outputs_result(outputs, torch.ones(1),1,args(),'ep2',[0,1],[],[],[])


def test_each_repeat_must_match_golden():
    result = multi._outputs_result([torch.zeros(1),torch.ones(1)],torch.ones(1),1,
                                   args(),'ep2',[0,1],[],[],[])
    assert not result['passed'] and not result['golden_within_tolerance']


def test_nonfinite_repeat_cannot_pass():
    with pytest.raises(ValueError, match='non-finite'):
        multi._outputs_result([torch.ones(1),torch.tensor([float('nan')])],
                              torch.ones(1),1,args(),'ep2',[0,1],[],[],[])


def test_k2_compares_each_distinct_sequence_to_its_own_golden():
    first, second = torch.ones(4,3072), torch.full((32,3072),2.)
    class DistinctProbe(SessionProbe):
        def fetch(self, rid, capacity, **kwargs):
            rows = self.pending.pop(rid)
            out = first if rows == 4 else second
            assert capacity == out.numel()
            return out.flatten().tolist(),rows,3072
    s = DistinctProbe(first)
    result = multi._run_k2_cohort(s,{'embed_out':first,'final_norm_out':first},4,args(),
        {'embed_out':second,'final_norm_out':second},32)
    assert result['passed'] and result['cohort_token_lengths'] == [4,32]
    assert s.max_pending == 2 and len(s.ids) == 6


def test_k2_rejects_numerically_correct_but_serialized_execution():
    golden = torch.ones(4,3072)
    s = SessionProbe(golden)
    def serialized(origin,max_n):
        return [SimpleNamespace(batch_id=rid,event=event,clock_ns=i*100+t)
                for i,rid in enumerate(s.ids[s.trace_start:]) for event,t in [(1,10),(8,20)]]
    s.read_trace = serialized
    result = multi._run_k2_cohort(s,{'embed_out':golden,'final_norm_out':golden},4,args())
    assert not result['passed'] and not result['device_overlap_observed']


def test_redeploy_checks_every_requested_length_in_same_session(monkeypatch):
    refs = {n: {"embed_out": torch.full((n, 3072), float(n)),
                "final_norm_out": torch.full((n, 3072), float(n))}
            for n in (4, 32)}

    class LengthProbe(SessionProbe):
        def fetch(self, rid, capacity, **kwargs):
            rows = self.pending.pop(rid)
            golden = refs[rows]["final_norm_out"]
            assert capacity == golden.numel()
            return golden.flatten().tolist(), rows, 3072

    s = LengthProbe(refs[4]["final_norm_out"])
    gates = []
    monkeypatch.setattr(multi, "_load_one", lambda session, gate, *a, **k: gates.append(gate))
    result = multi.run_mode(s, "redeploy", {}, [0, 1], refs, [4, 32], args())
    assert gates == ["single", "ep2", "afd-1a1f"]
    assert list(result) == [f"step{step}_{gate}_{n}"
                            for step, gate in enumerate(gates) for n in (4, 32)]
    assert all(row["passed"] and row["mismatched_elements"] == 0
               for row in result.values())
    assert len(s.ids) == 24 and len(set(s.ids)) == 24
