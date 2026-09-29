#!/usr/bin/env python3
"""CPU-only serial-FMA audit of layer-34 GDN b/a projections."""
import ctypes
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path('/data/ljy/issue188/primary-0927')
CHECKPOINT = Path('/data/models/Qwen3.5-122B-A10B')
STAGE0 = ROOT / 'gdn-stage0-direct-34/gdn-stage0-direct-rows.safetensors'
STAGE1 = ROOT / 'gdn-stage1-direct-34/gdn-stage1-direct-rows.safetensors'
LIB = Path('/tmp/libep188_ba_serial_fma.so')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def metrics(got, want):
    delta = got.double() - want.double()
    bad = torch.nonzero(got.view(torch.int32) != want.view(torch.int32))
    first = None
    if bad.numel():
        i, j = map(int, bad[0])
        first = {'row_index': i, 'column': j, 'got': float(got[i, j]),
                 'want': float(want[i, j]),
                 'got_bits': hex(int(got.view(torch.int32)[i, j]) & 0xffffffff),
                 'want_bits': hex(int(want.view(torch.int32)[i, j]) & 0xffffffff)}
    return {'bit_identical': not bool(bad.numel()),
            'differing_elements': int(bad.shape[0]),
            'max_abs': float(delta.abs().max()),
            'rms': float(delta.square().mean().sqrt()),
            'first_difference': first}


def main():
    torch.set_num_threads(4)
    index_path = CHECKPOINT / 'model.safetensors.index.json'
    index = json.loads(index_path.read_text())['weight_map']
    key_base = 'model.language_model.layers.34.linear_attn.'
    weights = {}
    weight_files = {}
    for field in ('b', 'a'):
        name = key_base + f'in_proj_{field}.weight'
        file = CHECKPOINT / index[name]
        with safe_open(str(file), framework='pt', device='cpu') as f:
            raw = f.get_tensor(name)
        assert raw.dtype == torch.bfloat16 and tuple(raw.shape) == (64, 3072)
        weights[field] = raw.float().contiguous()
        weight_files[field] = {'path': str(file), 'sha256': sha256(file),
                               'tensor_sha256': hashlib.sha256(
                                   raw.view(torch.uint8).numpy().tobytes()).hexdigest()}
    packed = torch.cat((weights['b'].T, weights['a'].T), dim=1).contiguous()
    assert tuple(packed.shape) == (3072, 128)
    assert torch.equal(packed[:, :64].T, weights['b'])
    assert torch.equal(packed[:, 64:].T, weights['a'])

    with safe_open(str(STAGE0), framework='pt', device='cpu') as f:
        inputs = {kind: f.get_tensor(f'{kind}_stage0').contiguous()
                  for kind in ('tapid', 'hf')}
    with safe_open(str(STAGE1), framework='pt', device='cpu') as f:
        captured = {kind: {field: f.get_tensor(f'{kind}_{field}').contiguous()
                           for field in ('b', 'a')}
                    for kind in ('tapid', 'hf')}
    assert all(tuple(v.shape) == (2, 3072) for v in inputs.values())
    assert all(tuple(v.shape) == (2, 64) for t in captured.values()
               for v in t.values())

    lib = ctypes.CDLL(str(LIB))
    lib.ep188_project_ba.argtypes = [ctypes.c_void_p] * 3
    lib.ep188_project_ba.restype = None
    replay = {}
    for input_kind, x in inputs.items():
        replay[input_kind] = {}
        for field, w in weights.items():
            xn = np.ascontiguousarray(x.numpy(), dtype=np.float32)
            wn = np.ascontiguousarray(w.numpy(), dtype=np.float32)
            out = np.empty((2, 64), dtype=np.float32)
            lib.ep188_project_ba(xn.ctypes.data, wn.ctypes.data, out.ctypes.data)
            replay[input_kind][field] = torch.from_numpy(out.copy())

    report = {
        'schema': 'ep188.gdn.layer34.ba_serial_fma_cpu_audit.v1',
        'rows': [147, 890],
        'source_sha256': {'stage0': sha256(STAGE0), 'stage1': sha256(STAGE1),
                          'checkpoint_index': sha256(index_path),
                          'c_source': sha256(Path('/tmp/ep188_ba_serial_fma.c')),
                          'python_script': sha256(Path(__file__)),
                          'compiled_helper': sha256(LIB)},
        'weight_files': weight_files,
        'loader_pack_verified': True,
        'fields': {},
    }
    for field in ('b', 'a'):
        report['fields'][field] = {
            'serial_tapid_input_vs_tapid_capture': metrics(replay['tapid'][field], captured['tapid'][field]),
            'serial_hf_input_vs_hf_capture': metrics(replay['hf'][field], captured['hf'][field]),
            'serial_tapid_input_vs_hf_capture': metrics(replay['tapid'][field], captured['hf'][field]),
            'tapid_capture_vs_hf_capture': metrics(captured['tapid'][field], captured['hf'][field]),
            'serial_input_effect_vs_observed': metrics(
                replay['tapid'][field] - replay['hf'][field],
                captured['tapid'][field] - captured['hf'][field]),
            'per_row': {str(row): {
                'serial_tapid_input_vs_tapid_capture': metrics(
                    replay['tapid'][field][i:i+1], captured['tapid'][field][i:i+1]),
                'serial_hf_input_vs_hf_capture': metrics(
                    replay['hf'][field][i:i+1], captured['hf'][field][i:i+1]),
                'input_effect': metrics(
                    replay['tapid'][field][i:i+1], replay['hf'][field][i:i+1]),
                'observed_tapid_vs_hf': metrics(
                    captured['tapid'][field][i:i+1], captured['hf'][field][i:i+1]),
            } for i, row in enumerate((147, 890))},
        }
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
