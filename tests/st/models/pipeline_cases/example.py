"""Ports of the sop_gate_test rows that need no weight staging.

These exist to prove the python scaffold is FAITHFUL: same node kinds, same
input, same oracle, same tolerance as the C++ rows, so `pdev.sh example` and
`sdev.sh example` must agree. Divergence means the scaffold is wrong, not the
SOP. Keep them in step with tests/st/models/sop_gate_test.cu.

A real new SOP gets its own file next to this one; see `example` for the shape.
"""

from __future__ import annotations

from tapid.bench.abi import EXPERT_DIM_0, N_TOKEN_BUFFER
from tapid.bench.case import Case

# config.cuh: fill value for input buffers.
TEST_INPUT_VALUE = 1.0


def _block_dims(abi):
    return abi[N_TOKEN_BUFFER], abi[EXPERT_DIM_0]


def uniform_input(value: float):
    """Every element of the checked block gets the same value."""
    def make(case: Case):
        return [value] * (case.rows * case.cols)
    return make


def elementwise_oracle(f):
    """want[i] = f(in[i]). Covers any SOP whose effect on a value does not
    depend on its neighbours -- tags, residual adds, activations."""
    def expect(case: Case, submitted):
        n = case.rows * case.cols
        return [f(float(submitted[i])) for i in range(n)]
    return expect


def build(abi):
    """Return this module's cases. Takes `abi` because rows/cols come from the
    compiled caps, not from constants duplicated here."""
    rows, cols = _block_dims(abi)

    return [
        # tests/st/models/sop_gate_test.cu "example" — the drop-in template SOP.
        # 2 stages over a ping-pong scratch, out = 2*in + 5.
        Case(
            name="example",
            blurb="template: 2-stage SOP over a ping-pong scratch, out = 2*in + 5",
            nodes=["qwen27b_example_sop"],
            rows=rows, cols=cols,
            expert_hint=1, tol=1e-5,
            make_input=uniform_input(TEST_INPUT_VALUE),
            expect=elementwise_oracle(lambda x: 2.0 * x + 5.0),
            ports_from="example",
        ),

        # tests/st/models/sop_gate_test.cu "chain" — Gate C's value oracle. Four stages
        # over three registered SOPs, one RowStripe edge and one FullBarrier
        # edge: proves SopFor drives the stage lists, both M4 predicate shapes
        # clear, and claimed scratch chains.
        #   TestA(+1 expert) -> TestB(+10,+100) -> FullBarrier(+10,+100) -> TestA(+1)
        Case(
            name="chain",
            blurb="multi-SOP program: RowStripe + FullBarrier edges, claimed-scratch chaining",
            nodes=["sop_a", "sop_b", "sop_fullbar", "sop_a"],
            rows=rows, cols=cols,
            expert_hint=1, tol=1e-5,
            make_input=uniform_input(TEST_INPUT_VALUE),
            expect=elementwise_oracle(lambda x: x + 222.0),
            ports_from="chain",
        ),

        # tests/st/models/sop_gate_test.cu "residual" — Gate R. The stage-1 body declares
        # n_inputs=2 and reads the SOP SOURCE through ctx.in(1): the transformer
        # fork-join h = x + Mixer(x).
        Case(
            name="residual",
            blurb="fork-join inside one SOP: stage-1 body reads the SOP source via ctx.in(1)",
            nodes=["sop_residual"],
            rows=rows, cols=cols,
            expert_hint=1, tol=1e-5,
            make_input=uniform_input(TEST_INPUT_VALUE),
            expect=elementwise_oracle(lambda x: 2.0 * x + 10.0),
            ports_from="residual",
        ),
    ]
