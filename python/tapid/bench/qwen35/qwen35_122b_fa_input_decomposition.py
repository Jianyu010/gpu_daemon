#!/usr/bin/env python3
"""Queued EP4 full-prefix vs isolated FA input decomposition (default layer 31).

Run the GPU path only under `gpu run --gpus 4`. One Session and one full48
model bind. Captures full-prefix residual/mixer and isolated FA outputs on
actual vs exact HF entering residual, then checks the vector decomposition.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--reference-dir', type=Path, required=True)
    p.add_argument('--lib', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--layers', type=int, nargs='+', default=[31])
    p.add_argument('--cpu-preflight', action='store_true')
    return p.parse_args()


args = cli()
sys.path[:0] = [str(args.repo_root), str(args.repo_root / 'python'),
                str(args.repo_root / 'python/tapid/bench/qwen35')]
import torch
from safetensors import safe_open


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def metrics(delta, scale):
    delta = delta.double()
    scale = scale.double()
    return {'rms': float(delta.square().mean().sqrt()),
            'max_abs': float(delta.abs().max()),
            'rel_rms_to_hf_h1': float((delta.square().mean() /
                                       scale.square().mean()).sqrt()),
            'bit_zero': bool(torch.count_nonzero(delta) == 0)}


def summarise(incoming, local, full, closure, golden):
    fields = {'incoming_input_effect': incoming,
              'local_same_input_error': local,
              'full_prefix_error': full,
              'decomposition_closure': closure}
    out = {'whole': {k: metrics(v, golden) for k, v in fields.items()},
           'rows': {str(row): {k: metrics(v[row], golden[row])
                               for k, v in fields.items()}
                    for row in (147, 890)}}
    return out


def make_prefix(abi, target_layer, stop, loader, Node, Pipeline, Repeat):
    def nodes(layer, delta=0):
        return (Node('qwen35_122b_fa_mixer' if layer % 4 == 3 else
                     'qwen35_122b_gdn_mixer', layer, delta=delta),
                Node('qwen35_122b_router_topk', layer, delta=delta,
                     marks=loader.EP_DISPATCH_MARK),
                Node('qwen35_122b_moe_expert', layer, delta=delta,
                     marks=loader.EP_RETURN_MARK))
    body = tuple(n for layer in range(4) for n in nodes(layer, delta=layer))
    result = []
    if target_layer // 4:
        result.append(Repeat(body, count=target_layer // 4, stride=4, base=0))
    for layer in range((target_layer // 4) * 4, target_layer):
        result.extend(nodes(layer))
    result.extend(nodes(target_layer)[:1 if stop == 'mixer' else 3])
    return Pipeline(result, abi)


def preflight(loader):
    if not args.layers or len(set(args.layers)) != len(args.layers):
        raise ValueError('layers must be nonempty and unique')
    for layer in args.layers:
        if not 0 < layer < 48 or loader.layer_type(layer) != 'full_attention':
            raise ValueError(f'layer {layer} is not a supported FA layer')
    manifest_path = args.reference_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['layer_count'] != 48:
        raise ValueError('full48 reference required')
    entry = manifest['artifacts']['1024']
    artifact = args.reference_dir / entry['file']
    with safe_open(str(artifact), framework='pt', device='cpu') as ref:
        if ref.get_slice('embed_out').get_shape() != [1024, 3072]:
            raise ValueError('embedding shape mismatch')
        for layer in args.layers:
            for key in (f'layer.{layer-1}.residual_out',
                        f'layer.{layer}.mixer_out'):
                if ref.get_slice(key).get_shape() != [1024, 3072]:
                    raise ValueError(f'{key} shape mismatch')
    if not args.lib.is_file():
        raise FileNotFoundError(args.lib)
    if not hasattr(loader, 'stream_loaded_model'):
        raise ValueError('loader lacks full48 streaming model')
    print(json.dumps({'cpu_preflight': 'passed', 'layers': args.layers,
                      'reference_artifact': str(artifact),
                      'reference_sha256_expected': entry['sha256'],
                      'library_sha256': sha256(args.lib)}, indent=2), flush=True)
    return manifest_path, artifact, entry


def main():
    torch.set_num_threads(4)
    from models.model_assembly.qwen3_5_122b_moe import loader
    manifest_path, artifact, entry = preflight(loader)
    if args.cpu_preflight:
        return 0
    # Import Session only after CPU-only preflight, so the preflight never
    # creates a GPU context. Caller must queue four cards through gpu run.
    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        raise RuntimeError('GPU path requires a queued four-card gpu run')
    from safetensors.torch import save_file
    from tapid.bench.abi import Abi, DTYPE_F32
    from tapid.bench.pipeline import Node, Pipeline, Repeat
    from tapid.bench.session import Session, Deployment
    import qwen35_122b_g2_multi as multi
    if sha256(artifact) != entry['sha256']:
        raise ValueError('reference artifact sha256 mismatch')
    abi = Abi(args.lib)
    model = loader.stream_loaded_model(args.checkpoint, [0, 1, 2, 3], num_layers=48)
    plan = Deployment(ep_group=15, mixer_group=1, inflight_quota=1)
    report = {'schema': 'ep188.full48.fa_input_decomposition.v1',
              'layers': args.layers,
              'source_sha256': {'script': sha256(Path(__file__)),
                                'lib': sha256(args.lib),
                                'reference_manifest': sha256(manifest_path),
                                'reference_artifact': entry['sha256'],
                                'checkpoint_index': sha256(
                                    args.checkpoint / loader.INDEX_FILENAME)},
              'cases': {}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with safe_open(str(artifact), framework='pt', device='cpu') as ref, \
            Session([0, 1, 2, 3], synthetic_experts=False, abi=abi,
                    work_slabs=16) as session:
        initial = Pipeline([Node('qwen35_122b_gdn_mixer', 0)], abi)
        session.load_model(initial, lambda _: model, plan, timeout_ms=120000)
        embedding = ref.get_tensor('embed_out')

        def invoke(pipeline, data):
            session.load_program(pipeline.payload(), plan, timeout_ms=120000)
            rid = next(multi.REQUEST_IDS)
            session.submit(rid, data, 1024, 3072, dtype=DTYPE_F32)
            return multi._fetch_tensor(session, rid, 1024, 180000)

        for layer in args.layers:
            hf_residual = ref.get_tensor(f'layer.{layer-1}.residual_out')
            hf_h1 = hf_residual + ref.get_tensor(f'layer.{layer}.mixer_out')
            actual_residual = invoke(make_prefix(abi, layer-1, 'moe', loader,
                                                 Node, Pipeline, Repeat), embedding)
            full_h1 = invoke(make_prefix(abi, layer, 'mixer', loader,
                                         Node, Pipeline, Repeat), embedding)
            isolated = Pipeline([Node('qwen35_122b_fa_mixer', layer)], abi)
            isolated_actual_h1 = invoke(isolated, actual_residual)
            isolated_hf_h1 = invoke(isolated, hf_residual)
            isolated_actual_repeat = invoke(isolated, actual_residual)

            incoming = isolated_actual_h1.double() - isolated_hf_h1.double()
            local = isolated_hf_h1.double() - hf_h1.double()
            full = full_h1.double() - hf_h1.double()
            closure = incoming + local - full
            # Identity is algebraic, so closure equals isolated_actual - full.
            expected_closure = isolated_actual_h1.double() - full_h1.double()
            identity_max_abs = float((closure - expected_closure).abs().max())
            if identity_max_abs > 1e-12:
                raise ValueError('decomposition arithmetic identity failed')
            raw_path = args.output_dir / f'layer-{layer}-inputs-and-outputs.safetensors'
            save_file({
                'actual_residual_in': actual_residual.contiguous(),
                'hf_residual_in': hf_residual.contiguous(),
                'full_prefix_h1': full_h1.contiguous(),
                'isolated_actual_h1': isolated_actual_h1.contiguous(),
                'isolated_hf_h1': isolated_hf_h1.contiguous(),
                'hf_golden_h1': hf_h1.contiguous(),
            }, str(raw_path))
            report['cases'][str(layer)] = {
                'raw_capture_path': str(raw_path),
                'raw_capture_sha256': sha256(raw_path),
                'same_session_isolated_actual_repeat_bit_identical': bool(
                    torch.equal(isolated_actual_h1, isolated_actual_repeat)),
                'decomposition_identity_max_abs_fp64': identity_max_abs,
                'full_prefix_vs_isolated_actual_bit_identical': bool(
                    torch.equal(full_h1, isolated_actual_h1)),
                'entering_residual_delta': {
                    'whole': metrics(actual_residual - hf_residual, hf_residual),
                    'rows': {str(row): metrics(actual_residual[row] - hf_residual[row],
                                               hf_residual[row])
                             for row in (147, 890)}},
                'decomposition': summarise(incoming, local, full, closure, hf_h1),
            }
            (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            print('layer', layer,
                  'full_rms', report['cases'][str(layer)]['decomposition']['whole']
                  ['full_prefix_error']['rms'],
                  'closure_rms', report['cases'][str(layer)]['decomposition']['whole']
                  ['decomposition_closure']['rms'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
