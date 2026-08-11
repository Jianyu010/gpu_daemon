"""Fixture: a dev case module that illegally claims a shipped case name.

Exists only so `test_dev_case_may_not_shadow_a_shipped_case` proves the
collision guard fires. Never discovered automatically — it lives outside
`cases_dev/` and is reachable only by explicit --module path.
"""


def _never_called(dims):
    raise AssertionError("shadowing case should be rejected before it is called")


CASES = {"rmsnorm": _never_called}
