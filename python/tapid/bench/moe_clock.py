"""Bounded mapping from one GPU's globaltimer to this host's monotonic clock."""
import ctypes


class ClockProbe:
    def __init__(self, library):
        self.library=ctypes.CDLL(str(library))
        fn=self.library.tapid_moe_clock_probe
        fn.argtypes=[ctypes.c_int,*([ctypes.POINTER(ctypes.c_uint64)]*3)]
        fn.restype=ctypes.c_int

    def calibrate(self, gpu, repeats=8):
        samples=[]
        for _ in range(repeats):
            device,before,after=(ctypes.c_uint64() for _ in range(3))
            code=self.library.tapid_moe_clock_probe(gpu,ctypes.byref(device),
                ctypes.byref(before),ctypes.byref(after))
            if code:raise RuntimeError(f"CUDA clock probe failed: {code}")
            samples.append((before.value-device.value,after.value-device.value))
        # Every bracket must contain the true offset. Empty intersections can
        # mean drift, an incompatible clock, or a broken sample; never ignore it.
        lo,hi=max(s[0] for s in samples),min(s[1] for s in samples)
        if lo>hi:raise ValueError("clock calibration intervals do not intersect")
        return {"gpu":gpu,"offset_lower_ns":lo,"offset_upper_ns":hi,
                "uncertainty_ns":hi-lo,"samples":samples}

    @staticmethod
    def map_event(device_ns, before, after):
        # Allow the measured before/after offset range to contain drift. Report
        # the entire conservative envelope rather than one fitted timestamp.
        lo=min(before["offset_lower_ns"],after["offset_lower_ns"])
        hi=max(before["offset_upper_ns"],after["offset_upper_ns"])
        return device_ns+lo,device_ns+hi
