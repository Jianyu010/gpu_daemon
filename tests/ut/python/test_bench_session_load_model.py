from tapid.bench.session import (
    Deployment,
    DenseWeight,
    ExpertWeightBinding,
    LoadedModel,
    Session,
)


class _Pipeline:
    def payload(self):
        return b"program"


def _session_probe():
    session = object.__new__(Session)
    bound = []
    loaded = []
    session._require_open = lambda: None
    session._launched = True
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


def _session_probe_with_experts():
    session = object.__new__(Session)
    dense_bound = []
    expert_bound = []
    loaded = []
    session._require_open = lambda: None
    session._launched = True
    session.bind_weights_from_host = lambda dev, weights, timeout_ms: dense_bound.append(
        (dev, weights, timeout_ms))
    session.bind_expert_weights = lambda dev, bindings, timeout_ms: expert_bound.append(
        (dev, bindings, timeout_ms))
    session.load_program = lambda payload, deployment, timeout_ms: loaded.append(
        (payload, deployment, timeout_ms))
    return session, dense_bound, expert_bound, loaded


def test_load_model_binds_dense_and_expert_bundles_before_program_install():
    session, dense, experts, loaded = _session_probe_with_experts()
    deployment = Deployment(tp_degree=1)
    dense_weights = [DenseWeight(layer_idx=0, role=0, data=[1.0])]
    expert_weights = [ExpertWeightBinding(layer=0, expert_id=0,
                                          gate_up="g0", down="d0")]
    result = LoadedModel(dense={0: dense_weights}, experts={0: expert_weights})
    session.load_model(_Pipeline(), lambda dep: result, deployment, 42)
    assert dense == [(0, dense_weights, 42)]
    assert experts == [(0, expert_weights, 42)]
    assert loaded == [(b"program", deployment, 42)]


def test_load_model_orders_binds_before_program_install():
    session, dense, experts, loaded = _session_probe_with_experts()
    result = LoadedModel(experts={1: [ExpertWeightBinding(0, 0, "g", "d")]})
    session.load_model(_Pipeline(), lambda dep: result, timeout_ms=7)
    assert dense == []
    assert experts == [(1, [ExpertWeightBinding(0, 0, "g", "d")], 7)]
    assert loaded[0][0] == b"program"


def test_load_model_launches_between_binds_and_program_install():
    # The program install needs a resident daemon to ack it (the pyshim now
    # fail-fasts an unlaunched session instead of blocking until the timeout),
    # while weight binds are safe in the pre-launch window. load_model must
    # therefore launch exactly once, after the binds and before load_program.
    session = object.__new__(Session)
    events = []
    session._require_open = lambda: None
    session._launched = False
    session.bind_weights_from_host = (
        lambda dev, weights, timeout_ms: events.append("bind"))
    session.bind_expert_weights = (
        lambda dev, bindings, timeout_ms: events.append("bind-expert"))
    def fake_launch():
        session._launched = True
        events.append("launch")
    session.launch = fake_launch
    session.load_program = (
        lambda payload, deployment, timeout_ms: events.append("install"))
    session.load_model(_Pipeline(), lambda dep: ["w"], timeout_ms=42)
    assert events == ["bind", "launch", "install"]


def test_load_model_does_not_relaunch_an_already_launched_session():
    session = object.__new__(Session)
    events = []
    session._require_open = lambda: None
    session._launched = True
    session.bind_weights_from_host = (
        lambda dev, weights, timeout_ms: events.append("bind"))
    session.launch = lambda: events.append("launch")
    session.load_program = (
        lambda payload, deployment, timeout_ms: events.append("install"))
    session.load_model(_Pipeline(), lambda dep: ["w"], timeout_ms=42)
    assert events == ["bind", "install"]


def test_load_model_explicit_empty_expert_bundle_clears_before_install():
    session, dense, experts, loaded = _session_probe_with_experts()
    events = []
    session.clear_expert_weights = lambda dev, timeout_ms: events.append(("clear", dev))
    session.load_program = lambda *args, **kwargs: events.append(("install",))
    session.load_model(_Pipeline(), lambda _: LoadedModel(experts={0: []}), timeout_ms=7)
    assert events == [("clear", 0), ("install",)]
    assert not experts
