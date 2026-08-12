from tapid.bench.cases.gdn import build


def test_gdn_pipeline_case_is_discovered_shape():
    cases = build({})

    assert len(cases) == 1
    case = cases[0]
    assert case.name == "gdn"
    assert (case.rows, case.cols) == (257, 128)
    assert case.nodes == ["qwen27b_gdn_e2e"]
    assert case.ports_from == "gdn"
