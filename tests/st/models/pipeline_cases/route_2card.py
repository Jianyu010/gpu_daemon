"""2-card PP mechanism proof with NON-qwen SOPs.

Pipeline: [qwen27b_example_sop -> qwen27b_route_to_dev1_block -> qwen27b_example_sop]
split across GPU0 and GPU1. The route node is a pure P2P row-copy (no compute, no
weights), so the 2-card output MUST equal the same two SOPs chained on one card:
    2*(2*in + 5) + 5 = 4*in + 15
Passing proves the cross-card land-!=-run boundary (BulkByDevice fan-out -> peer
recv-ring -> receiver picks up at the next pc) works. It deliberately does NOT
exercise the qwen multi-stage GDN path, which is a separate (upstream) issue.

Run: ./scripts/pdev.sh --gpus 0,1 route_2card   (or python -m tapid.bench --gpus 0,1 route_2card)
"""

from __future__ import annotations

from tapid.bench.abi import EXPERT_DIM_0, N_TOKEN_BUFFER
from tapid.bench.case import Case
from .example import elementwise_oracle, uniform_input


def build(abi):
    rows, cols = abi[N_TOKEN_BUFFER], abi[EXPERT_DIM_0]
    return [
        Case(
            name="route_2card",
            blurb="2-card PP: example -> route_to_dev1 -> example (route=identity; oracle 4*x+15)",
            nodes=[
                "qwen27b_example_sop",
                "qwen27b_route_to_dev1_block",
                "qwen27b_example_sop",
            ],
            rows=rows,
            cols=cols,
            expert_hint=1,
            tol=1e-5,
            make_input=uniform_input(1.0),
            expect=elementwise_oracle(lambda x: 2.0 * (2.0 * x + 5.0) + 5.0),  # 4x + 15
        ),
    ]
