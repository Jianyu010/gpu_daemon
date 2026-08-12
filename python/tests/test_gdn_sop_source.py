from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_gdn_fixture_contract_is_public_and_core_free():
    contract = (ROOT / "include/models/gdn_prefill_e2e.cuh").read_text()

    assert "kRows = 257u" in contract
    assert "kHidden = 128u" in contract
    assert "kKeyHeads = 2u" in contract
    assert "kKeyHeadDim = 16u" in contract
    assert "kValueHeads = 6u" in contract
    assert "kValueHeadDim = 16u" in contract
    assert "kPackedFlag" in contract
    assert "EncodeParams" in contract
    assert "DecodeParams" in contract
    assert "WeightLayout" in contract
    assert "kPaddedWeightElements = 131072u" in contract
    assert "include/tapid/" not in contract
