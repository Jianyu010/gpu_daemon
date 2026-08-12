"""Pipeline — a list of SOP node kinds -> a SetProgramPayload.

Deliberately identical in behaviour to BuildProgram() in tests/sop_gate_test.cu:
one step per node kind, running straight through, layer_idx = position, the last
step TERMINAL | TERMINAL_META so its sink comes from the host-output pool and
FetchResult can see it. That equivalence is the point -- it is what makes
"pdev.sh <case> agrees with sdev.sh <case>" a meaningful check rather than two
runners that merely both produce numbers.

The one thing this adds is that a node may be named by STRING. sop_gate_test
writes `(BlockClass)6`; here you write "sop_ffn" and the id is resolved from the
binary's own registration list.
"""

from __future__ import annotations

from typing import Sequence

from .abi import (
    Abi,
    MAX_PROGRAM_SECTIONS,
    MAX_SECTION_STEPS,
    SECTION_FLAT,
    STEP_FLAG_TERMINAL,
    STEP_FLAG_TERMINAL_META,
    TapidError,
)


class Pipeline:
    """A straight-through pc-program.

    nodes: SOP names (resolved via the registry) and/or raw BlockClass ints.
    Mixing is allowed -- the Step-3 gate SOPs are registered under names like
    "sop_ffn", but a case porting from sop_gate_test may still want to spell a
    raw id while checking the two agree.
    """

    def __init__(self, nodes: Sequence, abi: Abi):
        if not nodes:
            raise TapidError("Pipeline needs at least one node")
        self.abi = abi
        self.names = list(nodes)
        self.kinds = [self._resolve(n) for n in nodes]

        cap = abi[MAX_PROGRAM_SECTIONS] * abi[MAX_SECTION_STEPS]
        if len(self.kinds) > cap:
            raise TapidError(
                f"{len(self.kinds)} steps exceeds what one SetProgramPayload holds "
                f"({abi[MAX_PROGRAM_SECTIONS]} sections x {abi[MAX_SECTION_STEPS]} "
                f"steps = {cap}). Raise MAX_PROGRAM_SECTIONS/MAX_SECTION_STEPS in "
                f"config.cuh, or fold repeated layers into a REPEAT section."
            )

    def _resolve(self, node) -> int:
        if isinstance(node, int):
            return node
        sops = {n: i for plane, i, n in self.abi.registry() if plane == "Sop"}
        if node not in sops:
            raise TapidError(
                f"no SOP named {node!r} in this binary. Registered: "
                f"{', '.join(sorted(sops)) or '(none)'}. A SOP is only present if "
                f"its TU is linked into libtapid_py.so — check PYSHIM_SRCS."
            )
        return sops[node]

    def payload(self):
        """Build the SetProgramPayload.

        Steps are laid out flat across as many FLAT sections as it takes, and
        next_pc is the ABSOLUTE unrolled index, so splitting across sections is
        invisible to the program: ValidateAndUnrollProgram concatenates them in
        order. The final step points at itself, matching sop_gate_test.
        """
        p = self.abi.SetProgramPayload()
        p.entry_pc = 0
        n = len(self.kinds)
        per = self.abi[MAX_SECTION_STEPS]
        n_sections = (n + per - 1) // per
        p.n_sections = n_sections

        for s in range(n_sections):
            beg = s * per
            end = min(beg + per, n)
            sec = p.sections[s]
            sec.tag = SECTION_FLAT
            sec.n_steps = end - beg
            sec.base_layer = 0
            sec.layer_stride = 0
            sec.count = 1
            for i in range(beg, end):
                st = sec.steps[i - beg]
                st.node_kind = self.kinds[i]
                st.layer_idx = i
                st.next_pc = i + 1 if i + 1 < n else i
                st.flags = 0
        # Terminal flags land on the last step of the last section.
        last = p.sections[n_sections - 1].steps[(n - 1) % per]
        last.flags = (self.abi[STEP_FLAG_TERMINAL] |
                      self.abi[STEP_FLAG_TERMINAL_META])
        return p

    def __repr__(self) -> str:
        pairs = ", ".join(f"{n}={k}" for n, k in zip(self.names, self.kinds))
        return f"Pipeline({pairs})"
