import pytest
from tapid.bench.moe_clock import ClockProbe


def test_mapping_preserves_before_after_drift_envelope():
    before={"offset_lower_ns":100,"offset_upper_ns":130}
    after={"offset_lower_ns":90,"offset_upper_ns":140}
    assert ClockProbe.map_event(1000,before,after)==(1090,1140)


def test_calibration_rejects_nonintersecting_samples():
    probe=ClockProbe.__new__(ClockProbe)
    class Fake:
        calls=0
        def tapid_moe_clock_probe(self,gpu,device,before,after):
            self.calls+=1
            device._obj.value=1000
            before._obj.value=1100 if self.calls==1 else 1200
            after._obj.value=1110 if self.calls==1 else 1210
            return 0
    probe.library=Fake()
    with pytest.raises(ValueError,match="do not intersect"):
        probe.calibrate(0,repeats=2)
