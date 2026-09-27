"""Pipeline — a list of SOP node kinds -> a SetProgramPayload.

Deliberately identical in behaviour to BuildProgram() in tests/st/models/sop_gate_test.cu:
one step per node kind, running straight through. Bare nodes use position as
layer_idx; explicit Node objects let several SOPs share a transformer layer.
The last step is TERMINAL | TERMINAL_META so its sink comes from the host-output pool and
FetchResult can see it. That equivalence is the point -- it is what makes
"pdev.sh <case> agrees with sdev.sh <case>" a meaningful check rather than two
runners that merely both produce numbers.

The one thing this adds is that a node may be named by STRING. sop_gate_test
writes `(BlockClass)6`; here you write "sop_ffn" and the id is resolved from the
binary's own registration list.

A node list may also contain Repeat blocks: a Repeat folds a multi-layer body into
one SECTION_REPEAT (Direction 1, issue #111). Each body step carries a per-step
`layer_delta`, so the unroll stamps `layer_idx = base + r*stride + delta`, letting a
3 GDN : 1 FA cadence group span four distinct layers. The terminal step must land in
a FLAT section (a REPEAT body's flags are copied to every repeat, so a terminal body
step would end execution after the first group).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

from .abi import (
    Abi,
    DTYPE_BF16,
    DTYPE_F32,
    MAX_PROGRAM_SECTIONS,
    MAX_PROGRAM_STEPS,
    MAX_SECTION_STEPS,
    SECTION_FLAT,
    SECTION_REPEAT,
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

    `delta` is the per-step layer offset used ONLY inside a Repeat body (Direction 1):
    the unroll computes layer_idx = base + r*stride + delta, so one repeat body can
    span several consecutive layers.
    """

    kind: object
    layer_idx: int
    delta: int = 0
    marks: int = 0   # issue #187: STEP_FLAG_TP_PARTIAL (0x08) etc., OR-ed into Step.flags


@dataclass(frozen=True)
class Repeat:
    """A folded layer body: `body` emitted `count` times, layer_idx = base + r*stride + delta.

    body entries are Node objects; their `layer_idx` is ignored (the unroll owns it),
    and their `delta` is the per-step offset within each repeat. `count` repeats advance
    the base layer by `stride` each iteration, e.g. a Qwen group
    [gdn@0, mlp@0, gdn@1, mlp@1, gdn@2, mlp@2, fa@3, mlp@3] becomes
    Repeat(body, count=16, stride=4, base=0).
    """

    body: Tuple[Node, ...]
    count: int
    stride: int = 1
    base: int = 0


class Pipeline:
    """A straight-through pc-program.

    nodes: a mix of SOP names (resolved via the registry), raw BlockClass ints,
    Node objects, and Repeat blocks. Mixing is allowed -- the Step-3 gate SOPs are
    registered under names like "sop_ffn", but a case porting from sop_gate_test may
    still want to spell a raw id while checking the two agree.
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
        self.nodes = []
        for i, entry in enumerate(nodes):
            if isinstance(entry, Repeat):
                body = tuple(
                    n if isinstance(n, Node) else Node(n, 0) for n in entry.body
                )
                self.nodes.append(Repeat(body, entry.count, entry.stride, entry.base))
            else:
                # Bare entries keep the historical behaviour: position is layer id.
                self.nodes.append(entry if isinstance(entry, Node) else Node(entry, i))

        for node in self._flat_nodes():
            if not 0 <= node.layer_idx <= 0xFFFF:
                raise TapidError(
                    f"layer_idx must fit uint16_t, got {node.layer_idx}"
                )

        self._kind_cache = {}
        self.names = [self._dtype_name(n.kind) for n in self._flat_nodes()]
        self.kinds = [self._resolve(n.kind) for n in self._flat_nodes()]
        self.layer_indices = [n.layer_idx for n in self._flat_nodes()]
        self._sections = self._build_sections()
        self._n_steps = self._check_caps(self._sections)

    # --- kind resolution ---------------------------------------------------

    def _flat_nodes(self):
        """Every Node in program order; a Repeat contributes its body ONCE.

        Used for the descriptive `names`/`kinds`/`layer_indices` views and for the
        layer_idx range check. The unrolled per-repeat layer ids are stamped by
        ValidateAndUnrollProgram, not here.
        """
        out = []
        for entry in self.nodes:
            out.extend(entry.body if isinstance(entry, Repeat) else (entry,))
        return out

    def _dtype_name(self, node):
        if self.activation_dtype == DTYPE_F32:
            return node
        if isinstance(node, int):
            raise TapidError(
                "BF16 pipelines require registered SOP names, not raw BlockClass ids"
            )
        return node if node.endswith("_bf16") else f"{node}_bf16"

    def _resolve(self, kind) -> int:
        """Resolve a raw node kind (name or BlockClass id) for this pipeline dtype."""
        node = self._dtype_name(kind)
        if isinstance(node, int):
            return node
        key = node
        if key in self._kind_cache:
            return self._kind_cache[key]
        sops = {n: i for plane, i, n in self.abi.registry() if plane == "Sop"}
        if node not in sops:
            raise TapidError(
                f"no SOP named {node!r} in this binary. Registered: "
                f"{', '.join(sorted(sops)) or '(none)'}. A SOP is only present if "
                f"its TU is linked into libtapid_py.so — check PYSHIM_SRCS."
            )
        self._kind_cache[key] = sops[node]
        return sops[node]

    # --- section folding ---------------------------------------------------

    def _build_sections(self):
        """Fold nodes into section specs: ("repeat", body, count, stride, base)
        and ("flat", steps), where body/steps carry resolved (kind, ...) tuples."""
        per = self.abi[MAX_SECTION_STEPS]
        sections = []
        flat_run = []

        def flush_flat():
            while flat_run:
                sections.append(("flat", flat_run[:per]))
                del flat_run[:per]

        for entry in self.nodes:
            if isinstance(entry, Repeat):
                flush_flat()
                n = len(entry.body)
                if n == 0 or n > per:
                    raise TapidError(
                        f"Repeat body has {n} steps, must be 1..{per} "
                        f"(MAX_SECTION_STEPS). The Qwen 3:1 cadence group is 8 steps "
                        f"and the 4-layer MoE cadence group is 12 (issue #188)."
                    )
                if entry.count <= 0:
                    raise TapidError(f"Repeat count must be > 0, got {entry.count}")
                body = [(self._resolve(n.kind), n.delta, n.marks) for n in entry.body]
                sections.append(("repeat", body, entry.count, entry.stride, entry.base))
            else:
                flat_run.append((self._resolve(entry.kind), entry.layer_idx, entry.marks))
        flush_flat()

        if not sections:
            raise TapidError("Pipeline folded to zero sections")
        if sections[-1][0] != "flat":
            raise TapidError(
                "the terminal step must live in a FLAT section (a REPEAT body's "
                "flags are copied to every repeat). Append a flat tail for the last "
                "layer(s) so the terminal lands on a single step."
            )
        return sections

    def _check_caps(self, sections) -> int:
        if len(sections) > self.abi[MAX_PROGRAM_SECTIONS]:
            raise TapidError(
                f"{len(sections)} sections exceeds MAX_PROGRAM_SECTIONS "
                f"({self.abi[MAX_PROGRAM_SECTIONS]}). Fold more layers per REPEAT body."
            )
        total = 0
        for sec in sections:
            if sec[0] == "repeat":
                total += sec[2] * len(sec[1])
            else:
                total += len(sec[1])
        if total > self.abi[MAX_PROGRAM_STEPS]:
            raise TapidError(
                f"{total} unrolled steps exceeds MAX_PROGRAM_STEPS "
                f"({self.abi[MAX_PROGRAM_STEPS]})."
            )
        return total

    def payload(self):
        """Build the SetProgramPayload.

        REPEAT sections carry the folded body; their body-authored layer_idx/next_pc are
        placeholders -- ValidateAndUnrollProgram owns absolute fallthrough and stamps
        layer_idx = base + r*stride + layer_delta. FLAT sections carry explicit layer_idx
        and absolute next_pc (patched here, since the FLAT unroll copies steps verbatim).
        The terminal flag lands on the last step of the last (FLAT) section.
        """
        p = self.abi.SetProgramPayload()
        p.entry_pc = 0
        p.n_sections = len(self._sections)
        n = self._n_steps

        offset = 0  # absolute unrolled step index
        for si, sec in enumerate(self._sections):
            s = p.sections[si]
            if sec[0] == "repeat":
                _, body, count, stride, base = sec
                s.tag = SECTION_REPEAT
                s.n_steps = len(body)
                s.base_layer = base
                s.layer_stride = stride
                s.count = count
                for i, (kind, delta, marks) in enumerate(body):
                    st = s.steps[i]
                    st.node_kind = kind
                    st.layer_idx = 0       # placeholder; unroll stamps base+r*stride+delta
                    st.layer_delta = delta
                    st.next_pc = 0         # placeholder; unroll owns absolute fallthrough
                    st.flags = marks
                offset += count * len(body)
            else:
                _, steps = sec
                s.tag = SECTION_FLAT
                s.n_steps = len(steps)
                s.base_layer = 0
                s.layer_stride = 0
                s.count = 1
                for i, (kind, layer_idx, marks) in enumerate(steps):
                    st = s.steps[i]
                    st.node_kind = kind
                    st.layer_idx = layer_idx
                    st.layer_delta = 0
                    abs_i = offset + i
                    st.next_pc = abs_i + 1 if abs_i + 1 < n else abs_i
                    st.flags = marks
                offset += len(steps)

        # Terminal flags land on the last step of the last (FLAT) section.
        last = p.sections[len(self._sections) - 1]
        last_step = last.steps[last.n_steps - 1]
        last_step.flags |= (
            self.abi[STEP_FLAG_TERMINAL] | self.abi[STEP_FLAG_TERMINAL_META]
        )
        last_step.next_pc = n - 1
        return p

    def __repr__(self) -> str:
        return f"Pipeline({len(self.nodes)} nodes, {len(self._sections)} sections)"
