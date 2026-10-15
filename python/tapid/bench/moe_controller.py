"""Batch-boundary replica control driven by measured EP work and real host backlog.

The backlog is the number of waiting requests, not a synthetic multiplier.
Future per-expert demand is an EWMA forecast from completed routed requests;
it is explicitly an estimate, not a GPU queue measurement.
"""
from dataclasses import asdict
from .moe_balance import Demand, Helper, HotReplicaPolicy


class ReplicaController:
    def __init__(self, owners, helpers, *, weight_bytes, copy_cost_ms,
                 workers, alpha=.5, cooldown_ms=50, switch_ratio=1.15,
                 hbm_reserve_bytes=0):
        if workers < 1 or weight_bytes < 1 or not 0 < alpha <= 1 or copy_cost_ms <= 0:
            raise ValueError("valid workers, bytes, EWMA alpha and measured copy cost required")
        self.owners, self.helpers = dict(owners), dict(helpers)
        self.weight_bytes, self.workers = weight_bytes, workers
        self.copy_cost_ms, self.alpha, self.switch_ratio = copy_cost_ms, alpha, switch_ratio
        self.policy = HotReplicaPolicy(cooldown_ms=cooldown_ms,
                                      hbm_reserve_bytes=hbm_reserve_bytes)
        self.service_ms = {}
        self.tokens = {}
        self.bindings = {}

    def observe(self, profiles, *, completed_requests, waiting_requests, now_ns):
        if completed_requests < 1 or waiting_requests < 0:
            raise ValueError("observations need completed requests and a nonnegative real backlog")
        measured = {}
        counts = {}
        rank_loads = []
        for profile in profiles:
            body = 0
            for layer, experts in profile.get("expert_telemetry", {}).items():
                for expert, value in experts.items():
                    key = (int(layer), int(expert))
                    if key not in self.owners:
                        continue
                    counts[key] = counts.get(key, 0) + value["routed_tokens"]
                    measured[key] = measured.get(key, 0) + value["body_ns"]
                    body += value["body_ns"]
            rank_loads.append(body)
        if not counts:
            raise ValueError("no actual routed-token telemetry; rebuild the profiling library")
        for key in self.owners:
            sample = measured.get(key, 0) / (completed_requests * self.workers * 1e6)
            self.service_ms[key] = self.alpha * sample + (1-self.alpha) * self.service_ms.get(key, sample)
            self.tokens[key] = counts.get(key, 0) / completed_requests
        demands = [Demand(layer, expert, source, self.service_ms[(layer,expert)] * waiting_requests,
                          self.weight_bytes) for (layer,expert),source in self.owners.items()]
        ranked = sorted(demands, key=lambda d:(self.tokens[(d.layer,d.expert)],
                                              -d.layer,-d.expert), reverse=True)
        hottest = ranked[0]
        observation = dict(waiting_requests=waiting_requests,
            demand_semantics="EWMA completed expert body/Workers per request times actual waiting host requests",
            rank_loads_body_ns=rank_loads, hot_layer=hottest.layer, hot_expert=hottest.expert,
            hot_tokens_per_request=self.tokens[(hottest.layer,hottest.expert)],
            forecast_pending_ms=hottest.pending_compute_ms)
        # One preallocated slot per helper. A slot is reused only after the
        # executor has unpublished and drained its previous consumers.
        for helper, key in sorted(self.bindings.items()):
            changed = (key != (hottest.layer,hottest.expert) and
                       self.tokens[(hottest.layer,hottest.expert)] > self.tokens[key] * self.switch_ratio)
            expired = now_ns-self.policy.last_change[(key[0],key[1],helper)] >= self.policy.cooldown_ns
            if waiting_requests == 0 or (changed and expired):
                return dict(kind="retract", helper=helper, layer=key[0], expert=key[1],
                            reason="backlog_drained" if waiting_requests == 0 else "hotspot_shift",
                            observation=observation)
        return self.plan(observation,now_ns)

    def plan(self, observation, now_ns):
        """Plan from the same measurement after a safe retraction completes.

        This avoids waiting for another request batch to replace a cold replica
        and does not feed the same observation into the EWMA twice.
        """
        hottest = Demand(observation['hot_layer'],observation['hot_expert'],
            self.owners[(observation['hot_layer'],observation['hot_expert'])],
            observation['forecast_pending_ms'],self.weight_bytes)
        free = [Helper(rank, memory, 0, self.weight_bytes/self.copy_cost_ms)
                for rank,memory in self.helpers.items() if rank not in self.bindings]
        # Target observed token hotspots. Padding/tile effects can make a cold
        # expert's body cost large; it must not replace the hotspot detector.
        decision = self.policy.choose([hottest], free, observation['rank_loads_body_ns'], now_ns)
        return dict(kind="replicate" if decision else "hold", decision=asdict(decision) if decision else None,
                    observation=observation)

    def reserve(self, action):
        from .moe_balance import Decision
        decision = Decision(**action["decision"])
        self.policy.reserve(decision)
        return decision

    def published(self, decision, now_ns, *, success):
        self.policy.finish(decision, now_ns, success=success)
        if success:
            self.bindings[decision.helper] = (decision.layer,decision.expert)

    def retracted(self, action, now_ns):
        self.policy.retract(action["layer"],action["expert"],action["helper"],now_ns)
        del self.bindings[action["helper"]]
