"""Pipeline — a list of SOP node kinds -> a SetProgramPayload.

Deliberately identical in behaviour to BuildProgram() in tests/sop_gate_test.cu:
one step per node kind, running straight through. Bare nodes use position as
layer_idx; explicit Node objects let several SOPs share a transformer layer.
The last step is TERMINAL | TERMINAL_META so its sink comes from the host-output pool and
FetchResult can see it. That equivalence is the point -- it is what makes
"pdev.sh <case> agrees with sdev.sh <case>" a meaningful check rather than two
runners that merely both produce numbers.

The one thing this adds is that a node may be named by STRING. sop_gate_test
writes `(BlockClass)6`; here you write "sop_ffn" and the id is resolved from the
binary's own registration list.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .abi import (
    Abi,
    DTYPE_BF16,
    DTYPE_F32,
    MAX_PROGRAM_SECTIONS,
    MAX_SECTION_STEPS,
    SECTION_FLAT,
    STEP_FLAG_TERMINAL,
    STEP_FLAG_TERMINAL_META,
    TapidError,
)


@dataclass(frozen=True)
class Node:
    """One SOP invocation in a pipeline.

    Bare strings/ids keep the historical behaviour (their position is also
    their layer id).  Use Node when multiple SOPs belong to the same transformer
    layer, for example GDN and the dense MLP at layer 0.
    """

    kind: object
    layer_idx: int


class Pipeline:
    """A straight-through pc-program.

    nodes: SOP names (resolved via the registry) and/or raw BlockClass ints.
    Mixing is allowed -- the Step-3 gate SOPs are registered under names like
    "sop_ffn", but a case porting from sop_gate_test may still want to spell a
    raw id while checking the two agree.
    """

    def __init__(self, nodes: Sequence, abi: Abi,
                 activation_dtype: int = DTYPE_F32):
        if not nodes:
            raise TapidError("Pipeline needs at least one node")
        if activation_dtype not in (DTYPE_F32, DTYPE_BF16):
            raise TapidError(
                f"unsupported pipeline activation dtype {activation_dtype}"
            )
        self.abi = abi
        self.activation_dtype = activation_dtype
        self.nodes = [n if isinstance(n, Node) else Node(n, i)
                      for i, n in enumerate(nodes)]
        for node in self.nodes:
            if not 0 <= node.layer_idx <= 0xFFFF:
                raise TapidError(
                    f"layer_idx must fit uint16_t, got {node.layer_idx}"
                )
        self.names = [self._dtype_name(n.kind) for n in self.nodes]
        self.kinds = [self._resolve(n) for n in self.names]
        self.layer_indices = [n.layer_idx for n in self.nodes]

        cap = abi[MAX_PROGRAM_SECTIONS] * abi[MAX_SECTION_STEPS]
        if len(self.kinds) > cap:
            raise TapidError(
                f"{len(self.kinds)} steps exceeds what one SetProgramPayload holds "
                f"({abi[MAX_PROGRAM_SECTIONS]} sections x {abi[MAX_SECTION_STEPS]} "
                f"steps = {cap}). Raise MAX_PROGRAM_SECTIONS/MAX_SECTION_STEPS in "
                f"config.cuh, or fold repeated layers into a REPEAT section."
            )

    def _dtype_name(self, node):
        if self.activation_dtype == DTYPE_F32:
            return node
        if isinstance(node, int):
            raise TapidError(
                "BF16 pipelines require registered SOP names, not raw BlockClass ids"
            )
        return node if node.endswith("_bf16") else f"{node}_bf16"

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
                st.layer_idx = self.layer_indices[i]
                st.next_pc = i + 1 if i + 1 < n else i
                st.flags = 0
        # Terminal flags land on the last step of the last section.
        last = p.sections[n_sections - 1].steps[(n - 1) % per]
        last.flags = (self.abi[STEP_FLAG_TERMINAL] |
                      self.abi[STEP_FLAG_TERMINAL_META])
        return p

    def __repr__(self) -> str:
        pairs = ", ".join(
            f"{n}={k}@layer{layer}"
            for n, k, layer in zip(self.names, self.kinds, self.layer_indices)
        )
        return f"Pipeline({pairs})"
