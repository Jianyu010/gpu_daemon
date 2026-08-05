# Phase 5b Step 6 DESIGN - Coordination OPs and Hot-Expert Help

## Goal

Convert the existing MoE hot-expert help mechanism into public TAPID
coordination SDK registrations and prove it works while the Qwen MoE layer is
running. This step uses Phase 5a coordination substrate; it does not edit
coordination daemons for model policy.

## Scope

In scope:

- `ExpertShare` trigger, request, grant, protocol, and optional host signal;
- runtime enable/disable/update through `TapidRuntime`;
- router/expert-location-map publish and revoke discipline;
- swap-slot allocation and drain semantics;
- diagnostics through `dump_config` and per-layer dumps.

Out of scope:

- KV-cache migration policy;
- model-specific scheduler priority hacks;
- changing coordination daemon state machines from a Qwen client branch.

## Architecture

The developer writes leaves and metadata:

```text
REGISTER_COORD_TRIGGER(ExpertHotspot)
REGISTER_REQUEST_OP(ExpertShare)
REGISTER_GRANT_OP(ExpertShare)
REGISTER_COORD_PROTOCOL(ExpertShare)
optional REGISTER_HOST_SIGNAL(ExpertShareDma)
```

The runtime still owns trigger scans, request/grant state machines, segment
policy, host-signal execution, publish-before-reclaim ordering, and slot
reclamation. The Qwen client only declares when an expert is hot, who can help,
how transport is proposed, and when a helper can drain.

## Verification

Exit proof:

- `enable_coord` arms ExpertShare while the Qwen MoE layer is loaded;
- a synthetic or real hotspot posts a request;
- a provider claims a swap slot and publishes helper availability;
- router/expert-location map changes are visible to dispatch;
- disabling or draining revokes the helper only after in-flight work drains;
- no TAPID core daemon file is modified for Qwen-specific policy.

