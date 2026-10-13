"""Real-device adapter for the committed TAPID HelpManager strategy.

The simulator decides; this adapter supplies real token observations and only
activates grants after the caller completes CUDA copies and route publication.
Every update occurs between fetched requests in a fixed, prestarted world.
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import sys


def original_simulation():
    directory = Path(__file__).resolve().parents[3] / "scripts/research/eplb_sim"
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    from tapid_sim import HelpManager
    from eplb import EPLBStrategy
    return HelpManager, EPLBStrategy


class SimulationHelpPolicy:
    def __init__(self, owners, total_ranks, pool_capacity, *, alpha_request=1.5,
                 alpha_retract=.8, request_ttl_ms=50.):
        HelpManager, Strategy = original_simulation()
        self.owners = [list(layer) for layer in owners]
        if not self.owners or len(pool_capacity) != total_ranks:
            raise ValueError("layers and one global pool capacity per rank required")
        n_experts = len(owners[0])
        if any(len(layer) != n_experts or any(not 0 <= r < total_ranks for r in layer)
               for layer in owners):
            raise ValueError("invalid primary assignment")
        if any(c < 0 for c in pool_capacity):
            raise ValueError("negative pool capacity")
        base_ranks = max(r for layer in owners for r in layer) + 1
        reverse = [[[] for _ in range(total_ranks)] for _ in owners]
        for layer, assignment in enumerate(owners):
            for expert, rank in enumerate(assignment):
                reverse[layer][rank].append(expert)
        self.strategy = Strategy([[[r] for r in layer] for layer in owners], reverse,
                                 len(owners), n_experts, base_ranks,
                                 total_ranks-base_ranks)
        self.manager = HelpManager(total_ranks, pool_capacity, 0., alpha_request,
                                   alpha_retract, request_ttl_ms)

    def update(self, counts, now_ms, publish):
        """publish(active, pending, retracted) must drain/copy/bind or raise.

        ``counts`` includes every routed expert's actual token count, indexed
        by original primary, as expected by HelpManager's effective-load logic.
        Simulated transfer delay and pending TTL are bypassed: this synchronous
        transaction waits for real copy/publication completion before activation.
        request_ttl_ms remains a simulator parameter, not a real copy deadline.
        """
        if len(counts) != len(self.owners) or any(len(c) != len(o) for c,o in zip(counts,self.owners)):
            raise ValueError("one complete expert histogram per layer required")
        if any(c < 0 for layer in counts for c in layer):
            raise ValueError("negative token count")
        raw = [{e: {self.owners[l][e]: int(n)} for e,n in enumerate(layer) if n}
               for l,layer in enumerate(counts)]
        previous = deepcopy(self.manager)
        try:
            activated, retracted = self.manager.step(now_ms, raw, self.strategy,
                                                     [sum(layer) for layer in counts])
            if activated:
                raise RuntimeError("pending grants must be completed in their publication transaction")
            pending = list(self.manager.pending)
            completion_ms = publish(list(self.manager.active), pending, retracted)
            for grant in pending:
                grant.grant_time_ms = completion_ms
                grant.active = True
                self.manager.active.append(grant)
            self.manager.pending.clear()
            return pending, retracted
        except BaseException:
            self.manager = previous
            raise

    def routes(self):
        routes = {(l,e): [r] for l,layer in enumerate(self.owners) for e,r in enumerate(layer)}
        routes.update(self.manager.exclusive_routing())
        return routes

    def assert_exclusive_layout(self, bindings, n_experts):
        observed = {}
        for rank, entries in bindings.items():
            for binding in entries:
                if binding.expert_id < n_experts:
                    observed.setdefault((binding.layer,binding.expert_id),[]).append(rank)
        if observed != self.routes():
            raise ValueError("native bindings do not implement the simulator's exclusive routing")
