#!/usr/bin/env python3
"""Draft queued HF layer-34 stage-1 intervention using captured TAPID values.

Run GPU path only inside `gpu run`. No TAPID Session is used. Full-sequence HF
mixer forwards preserve the causal GDN state within each scenario. Compare
b/a alone, q/k/v/z alone, and all six; isolate all-six row effects separately.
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
ALL_FIELDS = ('q', 'k', 'v', 'z', 'b', 'a')
FIELD_WIDTH = {'q': 2048, 'k': 2048, 'v': 8192, 'z': 8192,
               'b': 64, 'a': 64}
QKV_SLICES = {'q': slice(0, 2048), 'k': slice(2048, 4096),
              'v': slice(4096, 12288)}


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
    assert (QKV_SLICES['q'].start, QKV_SLICES['q'].stop) == (0, 2048)
    assert (QKV_SLICES['k'].start, QKV_SLICES['k'].stop) == (2048, 4096)
    assert (QKV_SLICES['v'].start, QKV_SLICES['v'].stop) == (4096, 12288)
    assert sum(FIELD_WIDTH[f] for f in ('q', 'k', 'v')) == 12288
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
        hf_qkv = []
        tapid_qkv = []
        for field in ALL_FIELDS:
            expected = [2, FIELD_WIDTH[field]]
            assert f.get_slice('tapid_' + field).get_shape() == expected
            assert f.get_slice('hf_' + field).get_shape() == expected
            if field in ('q', 'k', 'v'):
                hf_qkv.append(f.get_tensor('hf_' + field))
                tapid_qkv.append(f.get_tensor('tapid_' + field))
    # Exercise the same advanced indexing and offsets used by the hook.
    synthetic_qkv = torch.zeros((1, 1024, 12288), dtype=torch.float32)
    synthetic_qkv[0, list(ROWS)] = torch.cat(hf_qkv, dim=1)
    modified_qkv = synthetic_qkv.clone()
    for field, expected_hf, replacement in zip(('q', 'k', 'v'),
                                                hf_qkv, tapid_qkv):
        part = QKV_SLICES[field]
        assert torch.equal(synthetic_qkv[0, list(ROWS), part], expected_hf)
        for j, row in enumerate(ROWS):
            modified_qkv[0, row, part] = replacement[j]
        assert torch.equal(modified_qkv[0, list(ROWS), part], replacement)
    assert torch.equal(modified_qkv[0, :ROWS[0]], synthetic_qkv[0, :ROWS[0]])
    del synthetic_qkv, modified_qkv
    if args.isolated_capture:
        with safe_open(str(args.isolated_capture), framework='pt', device='cpu') as f:
            assert f.get_slice('mixed').get_shape() == [1024, 3072]
    index = json.loads((args.checkpoint / INDEX_FILENAME).read_text())['weight_map']
    for name in (PREFIX + 'input_layernorm.weight',
                 PREFIX + 'post_attention_layernorm.weight',
                 PREFIX + 'mlp.gate.weight',
                 PREFIX + 'linear_attn.in_proj_qkv.weight',
                 PREFIX + 'linear_attn.in_proj_z.weight',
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
                            for field in ALL_FIELDS}
        hf_captured = {field: f.get_tensor('hf_' + field)
                       for field in ALL_FIELDS}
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

    def run(rows, fields=()):
        fields = set(fields)
        seen = {}
        handles = []
        def qkv_hook(_module, _inputs, output):
            if tuple(output.shape) != (1, 1024, 12288):
                raise ValueError(f'qkv output shape {tuple(output.shape)}')
            for field in ('q', 'k', 'v'):
                seen[field] = output.detach()[0, list(ROWS), QKV_SLICES[field]].cpu().clone()
            if not rows or not fields.intersection(('q', 'k', 'v')):
                return None
            changed = output.clone()
            for row in rows:
                j = ROWS.index(row)
                for field in ('q', 'k', 'v'):
                    if field in fields:
                        changed[0, row, QKV_SLICES[field]] = replacements[field][j]
            return changed
        handles.append(mixer.in_proj_qkv.register_forward_hook(qkv_hook))
        for field in ('z', 'b', 'a'):
            layer = getattr(mixer, 'in_proj_' + field)
            def hook(_module, _inputs, output, *, field=field):
                if tuple(output.shape) != (1, 1024, FIELD_WIDTH[field]):
                    raise ValueError(f'{field} output shape {tuple(output.shape)}')
                seen[field] = output.detach()[0, list(ROWS)].cpu().clone()
                if not rows or field not in fields:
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
                'captured_projections': seen}

    baseline = run(())
    for field in ALL_FIELDS:
        if not torch.equal(baseline['captured_projections'][field], hf_captured[field]):
            raise ValueError(f'HF baseline {field} projection differs from saved capture')
    if not torch.equal(baseline['mix'], golden_mix):
        raise ValueError('HF baseline mixer differs from saved reference')
    if not torch.equal(baseline['logits'], golden_logits):
        raise ValueError('HF baseline router logits differ from saved reference')
    if not torch.equal(baseline['ids'], golden_ids):
        raise ValueError('HF baseline router IDs differ from saved reference')

    scenarios = {
        'ba_both': run(ROWS, ('b', 'a')),
        'qkvz_both': run(ROWS, ('q', 'k', 'v', 'z')),
        'all6_both': run(ROWS, ALL_FIELDS),
        'all6_row147': run((147,), ALL_FIELDS),
        'all6_row890': run((890,), ALL_FIELDS),
    }
    repeat = run(())
    for key in ('mix', 'h1', 'logits', 'ids'):
        if not torch.equal(repeat[key], baseline[key]):
            raise ValueError(f'HF baseline repeat changed {key}; possible persistent state')
    for name, earliest in (('ba_both', 147), ('qkvz_both', 147),
                           ('all6_both', 147), ('all6_row147', 147),
                           ('all6_row890', 890)):
        for key in ('mix', 'h1', 'logits', 'ids'):
            if not torch.equal(scenarios[name][key][:earliest],
                               baseline[key][:earliest]):
                raise ValueError(f'{name} changed earlier token in {key}')

    report = {
        'schema': 'ep188.layer34.all_stage1_downstream_intervention.v1',
        'rows': ROWS,
        'scope': 'HF full 1024-token causal mixer; replace selected q/k/v/z/b/a projections',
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
                           'baseline_all_stage1_projections_equal_saved_hf': True},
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
    # quantifies the non-additivity of simultaneous all-six interventions.
    for key in ('mix', 'h1', 'logits'):
        interaction = (scenarios['all6_both'][key][890].double()
                       - scenarios['all6_row147'][key][890].double()
                       - scenarios['all6_row890'][key][890].double()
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
