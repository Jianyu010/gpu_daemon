from scripts.benchmark import qwen36_tp2_benchmark as benchmark


def test_latency_and_throughput_phases_share_one_live_session():
    events = []

    class FakeSession:
        def __enter__(self):
            events.append(("enter", id(self)))
            return self

        def __exit__(self, *_exc):
            events.append(("exit", id(self)))

    def session_factory():
        events.append(("open", None))
        return FakeSession()

    def setup(session):
        events.append(("setup", id(session)))

    def latency(session):
        events.append(("latency", id(session)))

    def throughput(session):
        events.append(("throughput", id(session)))

    assert hasattr(benchmark, "run_benchmark_phases")
    benchmark.run_benchmark_phases(session_factory, setup, latency, throughput)

    session_ids = {event[1] for event in events if event[0] != "open"}
    assert [event[0] for event in events] == [
        "open", "enter", "setup", "latency", "throughput", "exit"
    ]
    assert len(session_ids) == 1
