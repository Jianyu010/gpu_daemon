#!/usr/bin/env python3
"""Staged full48 AFD expert-rank HBM probe. Invoke ONLY inside queued gpu run.

Starts a four-device, 9-slab session; retains one 48x128 routed-expert BF16 shard
on an expert rank; captures cudaMemGetInfo before/after runtime and each layer.
Never calls bind_expert_weights or installs a program, so the old 4096-slot table
is not exercised. Exits early if the next layer would consume the reserve floor.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'python')]
import torch
from safetensors import safe_open
from tapid.bench.abi import Abi
from tapid.bench.session import Session
from models.model_assembly.qwen3_5_122b_moe import loader

MIB = 1 << 20
PER_LAYER_SHARD_MIB = 128 * 18


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def snapshot(label, gpu_ids, layer=None):
    record = {'label': label, 'monotonic_seconds': time.monotonic(),
              'gpu_free_total_mib': {}}
    if layer is not None:
        record['layer'] = layer
    for logical_id, gpu in enumerate(gpu_ids):
        free, total = torch.cuda.mem_get_info(gpu)
        record['gpu_free_total_mib'][str(logical_id)] = {
            'free': round(free/MIB, 3), 'total': round(total/MIB, 3)}
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--lib', type=Path, required=True)
    p.add_argument('--report-path', type=Path, required=True)
    p.add_argument('--gpus', type=int, nargs=4, default=[0, 1, 2, 3])
    p.add_argument('--expert-logical-id', type=int, choices=(2, 3), default=2)
    p.add_argument('--work-slabs', type=int, default=9)
    p.add_argument('--min-free-mib', type=int, default=8192)
    p.add_argument('--session-timeout-ms', type=int, default=600000)
    args = p.parse_args()
    if args.work_slabs < 1 or args.min_free_mib < 1:
        p.error('work slabs and reserve floor must be positive')
    index_path = args.checkpoint / loader.INDEX_FILENAME
    weight_map = json.loads(index_path.read_text())['weight_map']
    first = 0 if args.expert_logical_id == 2 else 128
    report = {
        'schema': 'ep188.afd2a2f.expert_rank_hbm_probe.v1',
        'checkpoint_index_sha256': sha256(index_path),
        'lib_sha256': sha256(args.lib),
        'gpus': args.gpus, 'expert_logical_id': args.expert_logical_id,
        'expert_range': [first, first + 128],
        'work_slabs': args.work_slabs, 'min_free_mib': args.min_free_mib,
        'snapshots': [], 'retained_binding_count': 0,
        'expert_table_bound': False, 'program_installed': False,
        'status': 'starting',
    }
    def record(label, layer=None):
        item = snapshot(label, args.gpus, layer)
        report['snapshots'].append(item)
        args.report_path.write_text(json.dumps(report, indent=2))
        print(label, item['gpu_free_total_mib'][str(args.expert_logical_id)], flush=True)
        return item['gpu_free_total_mib'][str(args.expert_logical_id)]['free']

    retained = []
    try:
        record('before_session')
        abi = Abi(args.lib)
        with Session(args.gpus, synthetic_experts=False, abi=abi,
                     work_slabs=args.work_slabs) as session:
            session.launch()
            free = record('after_session_launch')
            if free < args.min_free_mib + PER_LAYER_SHARD_MIB:
                report['status'] = 'insufficient_headroom_after_runtime'
                return 1
            for layer in range(48):
                if free < args.min_free_mib + PER_LAYER_SHARD_MIB:
                    report['status'] = 'stopped_before_next_layer'
                    report['stopped_before_layer'] = layer
                    return 1
                raw = {}
                for name in loader.tensor_names(layer).values():
                    with safe_open(str(args.checkpoint / weight_map[name]),
                                   framework='pt', device='cpu') as handle:
                        raw[name] = handle.get_tensor(name)
                chunk = loader.build_expert_bindings(
                    raw, device=f'cuda:{args.gpus[args.expert_logical_id]}',
                    expert_ids=range(first, first + 128), include_shared=False,
                    num_layers=48, layers=[layer])
                retained.extend(chunk)
                del raw, chunk
                report['retained_binding_count'] = len(retained)
                free = record('after_layer', layer)
                if free < args.min_free_mib:
                    report['status'] = 'reserve_floor_breached'
                    return 1
            report['status'] = 'weights_retained_with_reserve'
            return 0
    except Exception as exc:
        report['status'] = 'exception'
        report['exception'] = repr(exc)
        raise
    finally:
        args.report_path.write_text(json.dumps(report, indent=2))
        print('status', report['status'], 'bindings', len(retained), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
