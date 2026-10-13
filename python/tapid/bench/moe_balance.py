"""Host prototype policy for layer/expert replicas, with measured transfer costs."""
from dataclasses import dataclass
import math
from .moe_metrics import imbalance


@dataclass(frozen=True)
class Demand:
    layer: int
    expert: int
    source: int
    pending_compute_ms: float
    weight_bytes: int
    # pending_compute_ms is total unserved work for this expert, summed over
    # its owners. The policy's own successful additions are counted separately.
    base_replicas: int = 1


@dataclass(frozen=True)
class Helper:
    rank: int
    free_bytes: int
    pending_compute_ms: float
    copy_bytes_per_ms: float
    copy_fixed_ms: float = 0.0


@dataclass(frozen=True)
class Decision:
    layer: int
    expert: int
    source: int
    helper: int
    weight_bytes: int
    predicted_tmt_ms: float
    predicted_queue_saving_ms: float


class HotReplicaPolicy:
    def __init__(self, *, trigger_ratio=1.3, release_ratio=1.1, cooldown_ms=50,
                 hbm_reserve_bytes=0):
        if not 1 <= release_ratio < trigger_ratio or cooldown_ms < 0:
            raise ValueError("hysteresis requires 1 <= release < trigger and nonnegative cooldown")
        self.trigger_ratio, self.release_ratio = trigger_ratio, release_ratio
        self.cooldown_ns = int(cooldown_ms * 1e6)
        if not isinstance(hbm_reserve_bytes, int) or hbm_reserve_bytes < 0:
            raise ValueError("HBM reserve must be a nonnegative integer byte count")
        self.hbm_reserve_bytes = hbm_reserve_bytes
        self.last_change = {}
        self.pending = {}
        self.resident = set()
        self.hot = False

    def choose(self, demands, helpers, rank_loads, now_ns):
        ratio = imbalance(rank_loads)["max_over_mean"]
        if ratio is None:
            self.hot = False
            return None
        self.hot = ratio > (self.release_ratio if self.hot else self.trigger_ratio)
        if not self.hot:
            return None
        choices = []
        for d in demands:
            if (d.weight_bytes <= 0 or not math.isfinite(d.pending_compute_ms)
                    or d.pending_compute_ms < 0 or not isinstance(d.base_replicas, int)
                    or d.base_replicas < 1):
                raise ValueError("demand needs measured nonnegative compute and positive bytes")
            if any(key[:2] == (d.layer, d.expert) for key in self.pending):
                # Re-evaluate only after publication; simultaneous reservations
                # must not each predict the same two-replica saving.
                continue
            replicas = d.base_replicas + sum(key[:2] == (d.layer, d.expert)
                                             for key in self.resident)
            for h in helpers:
                if (h.copy_bytes_per_ms <= 0 or not math.isfinite(h.copy_bytes_per_ms) or
                        not math.isfinite(h.pending_compute_ms) or h.pending_compute_ms < 0 or
                        not math.isfinite(h.copy_fixed_ms) or h.copy_fixed_ms < 0):
                    raise ValueError("helper needs valid queue and measured copy costs")
                key = (d.layer, d.expert, h.rank)
                reserved = sum(v.weight_bytes for v in self.pending.values() if v.helper == h.rank)
                if (h.rank == d.source or key in self.resident or key in self.pending or
                    now_ns - self.last_change.get(key, -self.cooldown_ns) < self.cooldown_ns or
                    h.free_bytes - reserved - self.hbm_reserve_bytes < d.weight_bytes):
                    continue
                tmt = d.weight_bytes / h.copy_bytes_per_ms + h.copy_fixed_ms
                # Uniform routing reduces a rank's expert service from Q/n to
                # Q/(n+1). It does not halve the same work again for a third copy.
                saving = d.pending_compute_ms / (replicas * (replicas + 1)) - h.pending_compute_ms - tmt
                if saving > 0:
                    choices.append(Decision(d.layer, d.expert, d.source, h.rank,
                                            d.weight_bytes, tmt, saving))
        return max(choices, key=lambda c: (c.predicted_queue_saving_ms, -c.helper)) if choices else None

    def reserve(self, decision):
        key = (decision.layer, decision.expert, decision.helper)
        if key in self.pending or key in self.resident:
            raise ValueError("replica already resident or reserved")
        self.pending[key] = decision

    def finish(self, decision, now_ns, *, success):
        key = (decision.layer, decision.expert, decision.helper)
        self.pending.pop(key)
        self.last_change[key] = now_ns
        if success:
            self.resident.add(key)

    def retract(self, layer, expert, helper, now_ns):
        # Caller must first unpublish, drain consumers and release weight storage.
        key = (layer, expert, helper)
        self.resident.remove(key)
        self.last_change[key] = now_ns
