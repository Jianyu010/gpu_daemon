#!/usr/bin/env python3
"""Trace EP4 full-prefix router decisions and mixer residuals through a layer.

Run ONLY inside `gpu run` with four cards. One Session and one model load;
each prefix terminates at the router, whose carrier contains x_norm and h1.
The caller supplies an isolated report path. This script does not edit a repo.
"""
from dataclasses import replace
from pathlib import Path
import argparse
import json
import sys


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--reference-dir', type=Path, required=True)
    p.add_argument('--lib', type=Path, required=True)
    p.add_argument('--report-path', type=Path, required=True)
    p.add_argument('--through-layer', type=int, default=34)
    return p.parse_args()


args = cli()
sys.path[:0] = [str(args.repo_root), str(args.repo_root / 'python'),
                str(args.repo_root / 'python/tapid/bench/qwen35')]
import torch
from safetensors import safe_open
from tapid.bench.abi import Abi, DTYPE_F32
from tapid.bench.session import Session, Deployment
from tapid.bench.pipeline import Node, Pipeline, Repeat
from models.model_assembly.qwen3_5_122b_moe import loader
import qwen35_122b_g2_multi as multi
import qwen35_122b_g2_1 as g21


def nodes(layer, delta=0):
    return (Node('qwen35_122b_fa_mixer' if layer % 4 == 3 else
                 'qwen35_122b_gdn_mixer', layer, delta=delta),
            Node('qwen35_122b_router_topk', layer, delta=delta,
                 marks=loader.EP_DISPATCH_MARK),
            Node('qwen35_122b_moe_expert', layer, delta=delta,
                 marks=loader.EP_RETURN_MARK))


def router_prefix(abi, layer):
    body = tuple(n for l in range(4) for n in nodes(l, delta=l))
    out = []
    if layer // 4:
        out.append(Repeat(body, count=layer // 4, stride=4, base=0))
    for l in range((layer // 4) * 4, layer):
        out.extend(nodes(l))
    out.extend(nodes(layer)[:2])
    out[-1] = replace(out[-1], marks=0)  # terminal router: no dispatch
    return Pipeline(out, abi)


def error_summary(actual, golden):
    metrics = g21.error_metrics(actual, golden)
    diff = actual - golden
    row_rms = diff.square().mean(dim=1).sqrt()
    vals, rows = row_rms.topk(min(10, row_rms.numel()))
    return {**metrics,
            'mismatched_elements_at_1pct': int((~torch.isclose(actual, golden,
                                                               atol=.01, rtol=.01)).sum()),
            'largest_row_rms': [[int(i), float(v)] for i, v in zip(rows, vals)]}


def probe():
    torch.set_num_threads(4)
    if not 0 <= args.through_layer < 48:
        raise ValueError('through-layer must be 0..47')
    manifest = json.loads((args.reference_dir / 'manifest.json').read_text())
    if manifest['layer_count'] != 48:
        raise ValueError('full48 reference required')
    entry = manifest['artifacts']['1024']
    artifact = args.reference_dir / entry['file']
    if multi._sha256(artifact) != entry['sha256']:
        raise ValueError('reference sha256 mismatch')
    abi = Abi(args.lib)
    report = {
        'library_sha256': multi._sha256(args.lib),
        'reference_manifest_sha256': multi._sha256(args.reference_dir / 'manifest.json'),
        'reference_artifact_sha256': entry['sha256'],
        'through_layer': args.through_layer,
        'cases': {},
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    print('loading weights', flush=True)
    model = loader.stream_loaded_model(args.checkpoint, [0, 1, 2, 3], num_layers=48)
    router_w = {w.layer_idx: w.data for w in model.dense[0]
                if w.role == loader.ROLE_ROUTER_WEIGHT}
    plan = Deployment(ep_group=15, mixer_group=1, inflight_quota=1)
    with safe_open(str(artifact), framework='pt', device='cpu') as ref, \
            Session([0, 1, 2, 3], synthetic_experts=False, abi=abi,
                    work_slabs=16) as s:
        s.load_model(Pipeline([nodes(0)[0]], abi), lambda _: model, plan, timeout_ms=120000)
        embed = ref.get_tensor('embed_out')
        for layer in range(args.through_layer + 1):
            s.load_program(router_prefix(abi, layer).payload(), plan,
                           timeout_ms=120000)
            rid = next(multi.REQUEST_IDS)
            s.submit(rid, embed, 1024, 3072, dtype=DTYPE_F32)
            values, rows, cols = s.fetch(rid, 1024 * 6174, timeout_ms=180000)
            if (rows, cols) != (1024, 6174):
                raise ValueError(f'layer {layer}: carrier {(rows, cols)}')
            carrier = torch.tensor(values).reshape(rows, cols)
            xnorm, actual_h1 = carrier[:, :3072], carrier[:, 3072:6144]
            ids = carrier[:, 6144:6174:3].contiguous().view(torch.int32)[:, :8]
            residual = embed if layer == 0 else ref.get_tensor(
                f'layer.{layer - 1}.residual_out')
            golden_h1 = residual + ref.get_tensor(f'layer.{layer}.mixer_out')
            golden_ids = ref.get_tensor(f'layer.{layer}.router_topk_ids').int()
            golden_logits = ref.get_tensor(f'layer.{layer}.router_logits')
            bad_set = torch.where((ids.sort(-1).values != golden_ids.sort(-1).values)
                                  .any(dim=1))[0].tolist()
            bad_order = torch.where((ids != golden_ids).any(dim=1))[0].tolist()
            details = []
            for row in (147, 890):
                hf_scores = golden_logits[row]
                hf_probs = hf_scores.softmax(-1)
                hf_top9 = hf_probs.topk(9).indices
                e8, e9 = int(hf_top9[7]), int(hf_top9[8])
                scores64 = xnorm[row].double() @ router_w[layer].double().T
                scores32 = xnorm[row] @ router_w[layer].float().T
                details.append({
                    'row': row,
                    'actual_ids': ids[row].tolist(),
                    'hf_ids': golden_ids[row].tolist(),
                    'hf_boundary_pair': [e8, e9],
                    'hf_boundary_gap': float(hf_scores[e8] - hf_scores[e9]),
                    'actual_boundary_gap_fp64': float(scores64[e8] - scores64[e9]),
                    'actual_boundary_gap_fp32': float(scores32[e8] - scores32[e9]),
                    'actual_minus_hf_logits_max_abs': float(
                        (scores64.float() - hf_scores).abs().max()),
                    'actual_minus_hf_logits_rms': float(
                        (scores64.float() - hf_scores).square().mean().sqrt()),
                    'h1_error': error_summary(actual_h1[row:row + 1],
                                              golden_h1[row:row + 1]),
                })
            case = {'route_mismatch_rows': bad_set,
                    'route_order_mismatch_count': len(bad_order),
                    'h1_error': error_summary(actual_h1, golden_h1),
                    'rows_147_890': details}
            report['cases'][str(layer)] = case
            args.report_path.write_text(json.dumps(report, indent=2) + '\n')
            print('layer', layer, 'route_mismatch_rows', bad_set,
                  'h1_rel_rms', case['h1_error']['rel_rms'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(probe())
