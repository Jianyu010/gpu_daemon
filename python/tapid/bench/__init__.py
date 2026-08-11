"""tapid.bench — python pipeline scaffold.

The third development loop, beside kdev.sh (one WorkerOP body, no scheduler) and
sdev.sh (one SOP through the real daemons, C++ case row + oracle lambda). Here a
case is one python file: input, weights and oracle together.

It drives the engine IN-PROCESS through build/libtapid_py.so, because
BindExpertPool borrows the caller's device pointer -- the ownership model built
for vLLM and user torch scripts. This package takes that owner role.

Not a replacement for sop_gate_test: the C++ gate stays, and agreeing with it on
the ported cases is how this package proves it is faithful.

See docs/superpowers/specs/2026-08-11-python-pipeline-scaffold-design.md
"""

from .abi import Abi, TapidError

__all__ = ["Abi", "TapidError"]
