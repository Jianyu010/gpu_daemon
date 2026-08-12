from pathlib import Path


def test_tapid_submit_rejects_out_of_range_expert_before_forwarding():
    source = (Path(__file__).resolve().parents[2] / "src/tapid/pyshim.cu").read_text()
    submit = source.split("int tapid_submit(", 1)[1].split("int64_t tapid_fetch(", 1)[0]

    bounds_check = submit.find("expert_hint >= (uint32_t)MAX_EXPERT_ID")
    forward = submit.find("s->sched.SubmitToken")

    assert bounds_check >= 0, "tapid_submit must reject expert_hint >= MAX_EXPERT_ID"
    assert bounds_check < forward, "expert_hint must be validated before SubmitToken"
    assert "return TAPID_ERR_ARG;" in submit[bounds_check:forward]
