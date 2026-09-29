#!/usr/bin/env python3
"""Draft queued HF layer-34 b/a intervention using captured TAPID values.

Run GPU path only inside `gpu run`. No TAPID Session is used. Four full-sequence
HF mixer forwards (baseline, row147 only, row890 only, both) preserve causal
GDN scan state within each forward; an extra baseline repeat checks state reset.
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
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--stage1-capture', type=Path, required=True)
    p.add_argument('--isolated-capture', type=Path)
    p.add_argument('--report-path', type=Path, required=True)
    p.add_argument('--cpu-preflight', action='store_true')
    return p.parse_args()


args = cli()
import torch
from safetensors import safe_open

ROWS = (147, 890)
LAYER = 34
INDEX_FILENAME = 'model.safetensors.index.json'
PREFIX = 'model.language_model.layers.34.'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def diff_metrics(a, b):
    d = a.double() - b.double()
    return {'bit_identical': bool(torch.equal(a, b)),
            'changed_elements': int((a.view(torch.int32) != b.view(torch.int32)).sum()),
            'rms': float(d.square().mean().sqrt()),
            'max_abs': float(d.abs().max())}


def cpu_preflight():
    with safe_open(str(args.reference), framework='pt', device='cpu') as f:
        shapes = {k: f.get_slice(k).get_shape() for k in (
            'layer.33.residual_out', 'layer.34.pre_norm_out',
            'layer.34.mixer_out', 'layer.34.router_logits',
            'layer.34.router_topk_ids')}
    expected = {'layer.33.residual_out': [1024, 3072],
                'layer.34.pre_norm_out': [1024, 3072],
                'layer.34.mixer_out': [1024, 3072],
                'layer.34.router_logits': [1024, 256],
                'layer.34.router_topk_ids': [1024, 8]}
    assert shapes == expected, (shapes, expected)
    with safe_open(str(args.stage1_capture), framework='pt', device='cpu') as f:
        for field in ('b', 'a'):
            assert f.get_slice('tapid_' + field).get_shape() == [2, 64]
            assert f.get_slice('hf_' + field).get_shape() == [2, 64]
    if args.isolated_capture:
        with safe_open(str(args.isolated_capture), framework='pt', device='cpu') as f:
            assert f.get_slice('mixed').get_shape() == [1024, 3072]
    index = json.loads((args.checkpoint / INDEX_FILENAME).read_text())['weight_map']
    for name in (PREFIX + 'input_layernorm.weight',
                 PREFIX + 'post_attention_layernorm.weight',
                 PREFIX + 'mlp.gate.weight',
                 PREFIX + 'linear_attn.in_proj_b.weight',
                 PREFIX + 'linear_attn.in_proj_a.weight'):
        assert name in index
    print(json.dumps({'cpu_preflight': 'passed', 'rows': ROWS,
                      'reference': str(args.reference),
                      'stage1_capture': str(args.stage1_capture)}, indent=2))


def main():
    torch.set_num_threads(4)
    cpu_preflight()
    if args.cpu_preflight:
        return 0
    if not torch.cuda.is_available():
        raise RuntimeError('GPU path requires a queued gpu run allocation')
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as hfmod
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeGatedDeltaNet, Qwen3_5MoeRMSNorm, Qwen3_5MoeTopKRouter)
    if hfmod.chunk_gated_delta_rule is not None:
        raise RuntimeError('HF external chunk fast path differs from validated reference')

    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True,
                                       trust_remote_code=False).text_config
    index = json.loads((args.checkpoint / INDEX_FILENAME).read_text())['weight_map']
    prefix = PREFIX
    device = torch.device('cuda:0')

    def checkpoint_tensor(key):
        with safe_open(str(args.checkpoint / index[key]), framework='pt', device='cpu') as f:
            return f.get_tensor(key)

    with safe_open(str(args.reference), framework='pt', device='cpu') as f:
        x_cpu = f.get_tensor('layer.34.pre_norm_out')
        residual_cpu = f.get_tensor('layer.33.residual_out')
        golden_mix = f.get_tensor('layer.34.mixer_out')
        golden_logits = f.get_tensor('layer.34.router_logits')
        golden_ids = f.get_tensor('layer.34.router_topk_ids').int()
    with safe_open(str(args.stage1_capture), framework='pt', device='cpu') as f:
        replacements_cpu = {field: f.get_tensor('tapid_' + field)
                            for field in ('b', 'a')}
        hf_captured = {field: f.get_tensor('hf_' + field)
                       for field in ('b', 'a')}
    tapid_h1 = None
    if args.isolated_capture:
        with safe_open(str(args.isolated_capture), framework='pt', device='cpu') as f:
            tapid_h1 = f.get_tensor('mixed')

    with torch.device('meta'):
        mixer = Qwen3_5MoeGatedDeltaNet(config, LAYER)
    mixer.to_empty(device=device)
    with torch.no_grad():
        for name, parameter in mixer.state_dict(keep_vars=True).items():
            parameter.copy_(checkpoint_tensor(prefix + 'linear_attn.' + name)
                            .to(device=device, dtype=torch.float32))
    mixer.eval()
    norm = Qwen3_5MoeRMSNorm(3072, eps=config.rms_norm_eps).to(device)
    router = Qwen3_5MoeTopKRouter(config).to(device)
    with torch.no_grad():
        norm.weight.copy_(checkpoint_tensor(prefix + 'post_attention_layernorm.weight')
                          .to(device=device, dtype=torch.float32))
        router.weight.copy_(checkpoint_tensor(prefix + 'mlp.gate.weight')
                            .to(device=device, dtype=torch.float32))
    norm.eval(); router.eval()
    x = x_cpu.unsqueeze(0).to(device)
    residual = residual_cpu.to(device)
    replacements = {k: v.to(device) for k, v in replacements_cpu.items()}

    def run(rows):
        seen = {}
        handles = []
        for field in ('b', 'a'):
            layer = getattr(mixer, 'in_proj_' + field)
            def hook(_module, _inputs, output, *, field=field):
                if tuple(output.shape) != (1, 1024, 64):
                    raise ValueError(f'{field} output shape {tuple(output.shape)}')
                if not rows:  # baseline: capture without changing any value
                    seen[field] = output.detach()[0, list(ROWS)].cpu().clone()
                    return None
                changed = output.clone()
                for row in rows:
                    j = ROWS.index(row)
                    changed[0, row, :] = replacements[field][j]
                return changed
            handles.append(layer.register_forward_hook(hook))
        try:
            with torch.inference_mode():
                mix = mixer(x).detach().cpu()[0]
                h1 = (residual + mix.to(device)).detach()
                logits, _, ids = router(norm(h1))
                logits = logits.cpu(); ids = ids.cpu().int()
        finally:
            for handle in handles:
                handle.remove()
        return {'mix': mix, 'h1': h1.cpu(), 'logits': logits, 'ids': ids,
                'captured_ba': seen}

    baseline = run(())
    for field in ('b', 'a'):
        if not torch.equal(baseline['captured_ba'][field], hf_captured[field]):
            raise ValueError(f'HF baseline {field} projection differs from saved capture')
    if not torch.equal(baseline['mix'], golden_mix):
        raise ValueError('HF baseline mixer differs from saved reference')
    if not torch.equal(baseline['logits'], golden_logits):
        raise ValueError('HF baseline router logits differ from saved reference')
    if not torch.equal(baseline['ids'], golden_ids):
        raise ValueError('HF baseline router IDs differ from saved reference')

    scenarios = {'row147_only': run((147,)),
                 'row890_only': run((890,)),
                 'both_rows': run(ROWS)}
    repeat = run(())
    for key in ('mix', 'h1', 'logits', 'ids'):
        if not torch.equal(repeat[key], baseline[key]):
            raise ValueError(f'HF baseline repeat changed {key}; possible persistent state')
    for name, earliest in (('row147_only', 147), ('row890_only', 890),
                           ('both_rows', 147)):
        for key in ('mix', 'h1', 'logits', 'ids'):
            if not torch.equal(scenarios[name][key][:earliest],
                               baseline[key][:earliest]):
                raise ValueError(f'{name} changed earlier token in {key}')

    report = {
        'schema': 'ep188.layer34.ba_downstream_intervention.v1',
        'rows': ROWS,
        'scope': 'HF full 1024-token causal mixer; replace only in_proj_b/a outputs',
        'source_sha256': {
            'script': sha256(Path(__file__)),
            'reference': sha256(args.reference),
            'stage1_capture': sha256(args.stage1_capture),
            'checkpoint_index': sha256(args.checkpoint / INDEX_FILENAME),
            'hf_modeling': sha256(Path(hfmod.__file__)),
        },
        'exact_controls': {'baseline_equals_saved_mixer': True,
                           'baseline_equals_saved_router_logits_and_ids': True,
                           'baseline_repeat_bit_identical': True,
                           'unpatched_prefix_bit_identical': True,
                           'baseline_ba_equals_saved_hf': True},
        'scenarios': {},
    }
    if args.isolated_capture:
        report['source_sha256']['isolated_capture'] = sha256(args.isolated_capture)
    for name, result in scenarios.items():
        changed_rows = torch.where((result['mix'].view(torch.int32) !=
                                    baseline['mix'].view(torch.int32)).any(dim=1))[0]
        route_changed_rows = torch.where((result['ids'] != baseline['ids'])
                                         .any(dim=1))[0]
        case = {'mixer_changed_rows_count': int(changed_rows.numel()),
                'mixer_first_changed_row': int(changed_rows[0]) if changed_rows.numel() else None,
                'mixer_last_changed_row': int(changed_rows[-1]) if changed_rows.numel() else None,
                'route_changed_rows': route_changed_rows.tolist(),
                'whole_matrix': {
                    key: diff_metrics(result[key], baseline[key])
                    for key in ('mix', 'h1', 'logits')},
                'causal_windows': {
                    label: {key: diff_metrics(result[key][lo:hi],
                                              baseline[key][lo:hi])
                            for key in ('mix', 'h1', 'logits')}
                    for label, lo, hi in (('before_147', 0, 147),
                                          ('147_to_889', 147, 890),
                                          ('890_to_end', 890, 1024))},
                'rows': {}}
        for row in ROWS:
            hf_order = golden_logits[row].softmax(-1).topk(9).indices
            e8, e9 = int(hf_order[7]), int(hf_order[8])
            record = {
                'mixer_vs_baseline': diff_metrics(result['mix'][row], baseline['mix'][row]),
                'h1_vs_baseline': diff_metrics(result['h1'][row], baseline['h1'][row]),
                'router_logits_vs_baseline': diff_metrics(result['logits'][row], baseline['logits'][row]),
                'hf_boundary_pair': [e8, e9],
                'baseline_boundary_gap': float(baseline['logits'][row, e8] - baseline['logits'][row, e9]),
                'scenario_boundary_gap': float(result['logits'][row, e8] - result['logits'][row, e9]),
                'baseline_router_ids': baseline['ids'][row].tolist(),
                'scenario_router_ids': result['ids'][row].tolist(),
            }
            if tapid_h1 is not None:
                record['scenario_h1_vs_isolated_tapid'] = diff_metrics(
                    result['h1'][row], tapid_h1[row])
                record['baseline_h1_vs_isolated_tapid'] = diff_metrics(
                    baseline['h1'][row], tapid_h1[row])
            case['rows'][str(row)] = record
        report['scenarios'][name] = case
    # Row147 changes recurrence state before row890. This second-order term
    # quantifies the non-additivity of simultaneous interventions at row890.
    for key in ('mix', 'h1', 'logits'):
        interaction = (scenarios['both_rows'][key][890].double()
                       - scenarios['row147_only'][key][890].double()
                       - scenarios['row890_only'][key][890].double()
                       + baseline[key][890].double())
        report.setdefault('row890_interaction', {})[key] = {
            'rms': float(interaction.square().mean().sqrt()),
            'max_abs': float(interaction.abs().max())}
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
