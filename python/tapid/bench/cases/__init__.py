"""Pipeline test cases. One module per SOP; drop a file in and it is discovered.

A module contributes by defining `build(abi) -> list[Case]`. There is no table to
edit -- the same wildcard ergonomics tests/qwen27b_sops/ has in the Makefile.
"""
