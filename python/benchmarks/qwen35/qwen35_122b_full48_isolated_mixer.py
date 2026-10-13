#!/usr/bin/env python3
"""Sweep Qwen3.5-122B mixers on exact HF layer inputs, layers 0..34.

Run only inside `gpu run` with four cards. Each one-node program receives the
exact HF residual entering that layer; no earlier TAPID layer is executed.
One Session/model bind is reused for all programs. No expert step is dispatched.
"""
from pathlib import Path
import argparse
import json
import sys
import time


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--reference-dir', type=Path, required=True)
    p.add_argument('--lib', type=Path, required=True)
    p.add_argument('--report-path', type=Path, required=True)
    p.add_argument('--through-layer', type=int, default=34)
    return p.parse_args()


args = parse_args()
sys.path[:0] = [str(args.repo_root), str(args.repo_root / 'python'),
                str(args.repo_root / 'python/tapid/bench/qwen35')]
import torch
from safetensors import safe_open
from tapid.bench.abi import Abi, DTYPE_F32
from tapid.bench.pipeline import Node, Pipeline
from tapid.bench.session import Deployment, Session
from models.model_assembly.qwen3_5_122b_moe import loader
import qwen35_122b_g2_multi as multi
import qwen35_122b_g2_1 as g21


def mixer_pipeline(abi, layer):
    kind = ('qwen35_122b_fa_mixer' if loader.layer_type(layer) ==
            'full_attention' else 'qwen35_122b_gdn_mixer')
    return Pipeline([Node(kind, layer)], abi)


def compare(actual, golden):
    close = torch.isclose(actual, golden, atol=.01, rtol=.01)
    return {**g21.error_metrics(actual, golden),
            'mismatched_elements_at_1pct': int((~close).sum()),
            'mismatched_rows_at_1pct': torch.where((~close).any(dim=1))[0].tolist()}


def main():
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
        'scope': 'single_session_EP4_isolated_mixer_1024',
        'through_layer': args.through_layer,
        'cases': {},
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    print('loading weights', flush=True)
    model = loader.stream_loaded_model(args.checkpoint, [0, 1, 2, 3], num_layers=48)
    plan = Deployment(ep_group=15, mixer_group=1, inflight_quota=1)
    with safe_open(str(artifact), framework='pt', device='cpu') as ref, \
            Session([0, 1, 2, 3], synthetic_experts=False, abi=abi,
                    work_slabs=16) as session:
        # Bind once. This same load_model -> repeated load_program workflow
        # already reached layer 34 in qwen35_122b_full48_diagnose.py.
        session.load_model(mixer_pipeline(abi, 0), lambda _: model, plan,
                           timeout_ms=120000)
        embedding = ref.get_tensor('embed_out')
        if tuple(embedding.shape) != (1024, 3072):
            raise ValueError(f'unexpected embedding shape {tuple(embedding.shape)}')
        for layer in range(args.through_layer + 1):
            program = mixer_pipeline(abi, layer)
            session.load_program(program.payload(), plan, timeout_ms=120000)
            residual = (embedding if layer == 0 else
                        ref.get_tensor(f'layer.{layer - 1}.residual_out'))
            golden_h1 = residual + ref.get_tensor(f'layer.{layer}.mixer_out')
            rid = next(multi.REQUEST_IDS)
            started = time.monotonic()
            session.submit(rid, residual, 1024, 3072, dtype=DTYPE_F32)
            actual_h1 = multi._fetch_tensor(session, rid, 1024, 180000)
            if not bool(torch.isfinite(actual_h1).all()):
                raise ValueError(f'nonfinite mixer output at layer {layer}')
            case = {
                'layer_type': loader.layer_type(layer),
                'request_seconds': time.monotonic() - started,
                'whole_matrix': compare(actual_h1, golden_h1),
                'row_147': compare(actual_h1[147:148], golden_h1[147:148]),
                'row_890': compare(actual_h1[890:891], golden_h1[890:891]),
            }
            report['cases'][str(layer)] = case
            args.report_path.write_text(json.dumps(report, indent=2) + '\n')
            print('layer', layer, case['layer_type'],
                  'matrix_rel_rms', case['whole_matrix']['rel_rms'],
                  'row147_rel_rms', case['row_147']['rel_rms'],
                  'row890_rel_rms', case['row_890']['rel_rms'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
