from tapid.bench.session import Deployment, Session


class _Pipeline:
    def payload(self):
        return b"program"


def _session_probe():
    session = object.__new__(Session)
    bound = []
    loaded = []
    session._require_open = lambda: None
    session.bind_weights_from_host = lambda dev, weights, timeout_ms: bound.append(
        (dev, weights, timeout_ms))
    session.load_program = lambda payload, deployment, timeout_ms: loaded.append(
        (payload, deployment, timeout_ms))
    return session, bound, loaded


def test_load_model_binds_each_rank_bundle_to_its_logical_device():
    session, bound, loaded = _session_probe()
    deployment = Deployment(tp_degree=2, tp_group=0b11)
    bundles = {0: ["rank0"], 1: ["rank1"]}
    got = session.load_model(_Pipeline(), lambda dep: bundles, deployment, 42)
    assert got is session
    assert bound == [(0, ["rank0"], 42), (1, ["rank1"], 42)]
    assert loaded == [(b"program", deployment, 42)]


def test_load_model_keeps_legacy_single_bundle_contract():
    session, bound, loaded = _session_probe()
    session.load_model(_Pipeline(), lambda dep: ["single"], timeout_ms=42)
    assert bound == [(0, ["single"], 42)]
    assert loaded[0][0] == b"program"
