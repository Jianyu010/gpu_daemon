"""Measured, quiescent expert replication through the real MoE binding API.

This uses the safe bind/drain/publication path. The timeline includes its wait;
it is not advertised as asynchronous migration or a live-rank join protocol.
"""
from .session import ExpertWeightBinding
from dataclasses import dataclass


@dataclass
class MigrationSlot:
    gate_up: object
    down: object
    stream: object
    start: object
    end: object


def reserve_migration_slot(template, target):
    """Reserve/warm one unbound helper slot before persistent kernels launch.

    Callers must unpublish and drain all old consumers before reusing it.
    Warming transport copies a template; the slot is not published until the
    selected expert's two matrices have subsequently been copied in full.
    """
    import torch
    with torch.cuda.device(target):
        slot = MigrationSlot(torch.empty_like(template.gate_up, device=target),
            torch.empty_like(template.down, device=target), torch.cuda.Stream(device=target),
            torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        with torch.cuda.stream(slot.stream):
            slot.start.record(slot.stream)
            slot.gate_up.copy_(template.gate_up, non_blocking=True)
            slot.down.copy_(template.down, non_blocking=True)
            slot.end.record(slot.stream)
        slot.end.synchronize()
        return slot


def replicate_expert(session, source, helper, previous_bindings, timeline,
                     operation_id, *, timeout_ms=120000, slot=None):
    import torch
    if not 0 <= helper < session.active_device_count:
        raise ValueError("helper rank is not part of this session")
    target = session.gpu_ids[helper]
    if source.gate_up.device.index == target:
        raise ValueError("replication needs a different GPU")
    if source.gate_up.dtype != source.down.dtype:
        raise ValueError("inconsistent expert storage dtypes")
    key = (source.layer, source.expert_id)
    if any((b.layer, b.expert_id) == key for b in previous_bindings):
        raise ValueError("helper already owns this layer/expert")
    fields = dict(layer=source.layer, expert=source.expert_id,
                  source_gpu=source.gate_up.device.index, helper_rank=helper,
                  target_gpu=target, mode="warm", transport="torch_cross_device_copy",
                  allocation_mode="preallocated_slot" if slot is not None else "on_demand")
    nbytes = sum(t.numel()*t.element_size() for t in (source.gate_up,source.down))
    allocation_begin = timeline.mark(operation_id,"weights_allocation_begin",bytes=nbytes,**fields)
    with torch.cuda.device(target):
        if slot is None:
            gate = torch.empty_like(source.gate_up,device=target)
            down = torch.empty_like(source.down,device=target)
            stream = torch.cuda.Stream(device=target)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        else:
            gate, down, stream, start, end = slot.gate_up, slot.down, slot.stream, slot.start, slot.end
            for destination, original in ((gate,source.gate_up),(down,source.down)):
                if (destination.device.index != target or destination.shape != original.shape
                        or destination.dtype != original.dtype):
                    raise ValueError("preallocated migration slot geometry/dtype/device mismatch")
        allocation_end = timeline.mark(operation_id,"weights_allocation_end",bytes=nbytes,**fields)
        copy_begin = timeline.mark(operation_id,"weights_copy_begin",bytes=nbytes,**fields)
        with torch.cuda.stream(stream):
            start.record(stream)
            gate.copy_(source.gate_up,non_blocking=True)
            down.copy_(source.down,non_blocking=True)
            end.record(stream)
        end.synchronize()
        elapsed = start.elapsed_time(end)
        copy_end = timeline.mark(operation_id,"weights_copy_end",bytes=nbytes,cuda_copy_ms=elapsed,**fields)
    binding = ExpertWeightBinding(source.layer,source.expert_id,gate,down)
    updated = [*previous_bindings,binding]
    publish_begin = timeline.mark(operation_id,"router_publish_begin",**fields)
    session.bind_expert_weights(helper,updated,timeout_ms=timeout_ms)
    publish_end = timeline.mark(operation_id,"router_publish_end",**fields)
    return updated, {"bytes":nbytes,"cuda_copy_ms":elapsed,"helper_rank":helper,
                     "layer":source.layer,"expert":source.expert_id,
                     "allocation_ms":(allocation_end["t_ns"]-allocation_begin["t_ns"])/1e6,
                     "host_copy_ms":(copy_end["t_ns"]-copy_begin["t_ns"])/1e6,
                     "router_publish_ms":(publish_end["t_ns"]-publish_begin["t_ns"])/1e6,
                     "service_ready_ms":(publish_end["t_ns"]-copy_begin["t_ns"])/1e6,
                     "allocation_mode":fields["allocation_mode"]}
