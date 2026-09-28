#!/usr/bin/env python3
"""Layer-34 GDN output-projection order experiment; queued gpu run ONLY.

Replays the exact HF layer input with the HF recurrent GDN path. Holding that
path's gate-normalized input fixed, changes only out_proj accumulation to a
CPU ascending-K FP32 FMA stream matching TAPID's source order. Compares the
resulting residual delta with TAPID's aligned isolated-mixer error. This is a
component test, not a complete TAPID stage trace or proof of root cause.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeGatedDeltaNet, torch_recurrent_gated_delta_rule,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def recurrent_adapter(query, key, value, g, beta, initial_state=None,
                      output_final_state=False, use_qk_l2norm_in_kernel=False,
                      **_kwargs):
    return torch_recurrent_gated_delta_rule(
        query, key, value, g, beta, initial_state, output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)


def metrics(a: torch.Tensor, b: torch.Tensor) -> dict:
    av, bv = a.double().flatten(), b.double().flatten()
    av_norm = torch.linalg.vector_norm(av)
    bv_norm = torch.linalg.vector_norm(bv)
    return {
        'first_rms': av.square().mean().sqrt().item(),
        'second_rms': bv.square().mean().sqrt().item(),
        'cosine': ((av @ bv) / (av_norm * bv_norm)).item() if av_norm and bv_norm else None,
        'difference_rms': (av - bv).square().mean().sqrt().item(),
        'difference_over_first_rms': ((av - bv).square().mean().sqrt() /
                                      av.square().mean().sqrt()).item() if av_norm else None,
    }


def serial_project(normed: np.ndarray, weight: np.ndarray, source: Path, cpu_threads: int) -> np.ndarray:
    if normed.dtype != np.float32 or weight.dtype != np.float32:
        raise ValueError('serial projection inputs must be FP32')
    if normed.ndim != 2 or weight.ndim != 2 or normed.shape[1] != weight.shape[1]:
        raise ValueError('serial projection input/weight shapes disagree')
    normed = np.ascontiguousarray(normed)
    weight = np.ascontiguousarray(weight)
    result = np.empty((normed.shape[0], weight.shape[0]), dtype=np.float32)
    with tempfile.TemporaryDirectory(prefix='ep188-gdn-proj-') as tmp:
        library = Path(tmp) / 'libserial_projection.so'
        subprocess.run(['g++', '-O2', '-std=c++17', '-fopenmp', '-fno-fast-math',
                        '-ffp-contract=off', '-shared', '-fPIC', str(source),
                        '-o', str(library)], check=True)
        fn = ctypes.CDLL(str(library)).serial_fma_projection
        ptr = ctypes.POINTER(ctypes.c_float)
        fn.argtypes = [ptr, ptr, ptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        fn.restype = None
        fn(normed.ctypes.data_as(ptr), weight.ctypes.data_as(ptr),
           result.ctypes.data_as(ptr), normed.shape[0], weight.shape[0], weight.shape[1], cpu_threads)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--tapid-capture', type=Path, required=True)
    p.add_argument('--serial-source', type=Path, required=True)
    p.add_argument('--layer', type=int, default=34)
    p.add_argument('--rows', type=int, nargs='+', default=[147, 890])
    p.add_argument('--cpu-threads', type=int, default=8)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.cpu_threads < 1 or args.cpu_threads > 32:
        p.error('--cpu-threads must be in 1..32')
    if not torch.cuda.is_available():
        raise RuntimeError('Run only inside a queued gpu run allocation')
    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True,
                                       trust_remote_code=False).text_config
    if config.layer_types[args.layer] != 'linear_attention':
        raise ValueError('Selected layer must be linear attention')
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as m
    if m.chunk_gated_delta_rule is not None:
        raise RuntimeError('Installed HF uses external fast path; reference semantics changed')
    with safe_open(str(args.reference), framework='pt', device='cpu') as f:
        inp = f.get_tensor(f'layer.{args.layer}.pre_norm_out').unsqueeze(0)
        golden = f.get_tensor(f'layer.{args.layer}.mixer_out').unsqueeze(0)
        residual = f.get_tensor(f'layer.{args.layer - 1}.residual_out')
    with safe_open(str(args.tapid_capture), framework='pt', device='cpu') as f:
        actual_mixed = f.get_tensor('mixed')
        golden_mixed = f.get_tensor('mixgold')
    if inp.dtype != torch.float32 or golden.dtype != torch.float32 or any(
        not 0 <= row < inp.shape[1] for row in args.rows):
        raise ValueError('FP32 reference and valid rows required')
    if not torch.equal(golden_mixed, residual + golden[0]):
        raise ValueError('TAPID golden residual differs from HF reference')
    if actual_mixed.shape != golden_mixed.shape:
        raise ValueError('TAPID capture shape mismatch')
    with torch.device('meta'):
        mixer = Qwen3_5MoeGatedDeltaNet(config, args.layer)
    mixer.to_empty(device='cuda:0')
    index_path = args.checkpoint / 'model.safetensors.index.json'
    weight_map = json.loads(index_path.read_text())['weight_map']
    prefix = f'model.language_model.layers.{args.layer}.linear_attn.'
    with torch.no_grad():
        for name, param in mixer.state_dict(keep_vars=True).items():
            key = prefix + name
            with safe_open(str(args.checkpoint / weight_map[key]),
                           framework='pt', device='cpu') as f:
                value = f.get_tensor(key)
            param.copy_(value.to('cuda:0', dtype=torch.float32))
    if mixer.out_proj.bias is not None:
        raise ValueError('Projection-order replay requires bias-free out_proj')
    mixer.eval()
    captured = {}
    def pre_out_proj(_module, inputs):
        captured['normed'] = inputs[0].detach().clone()
    def post_out_proj(_module, _inputs, output):
        captured['projected'] = output.detach().clone()
    inp = inp.to('cuda:0')
    residual = residual.to('cuda:0')
    golden = golden.to('cuda:0')
    with torch.inference_mode():
        chunk = mixer(inp)
        mixer.chunk_gated_delta_rule = recurrent_adapter
        handle = mixer.out_proj.register_forward_pre_hook(pre_out_proj)
        post_handle = mixer.out_proj.register_forward_hook(post_out_proj)
        recurrent = mixer(inp)
        handle.remove()
        post_handle.remove()
    if not torch.equal(chunk, golden):
        raise ValueError('HF chunk replay does not reproduce saved mixer output bitwise')
    if not torch.equal(captured['projected'], recurrent):
        raise ValueError('HF output after out_proj differs from captured projection')
    normed = captured['normed'][0, args.rows].cpu().float().numpy()
    weight = mixer.out_proj.weight.detach().cpu().float().numpy()
    serial = torch.from_numpy(serial_project(normed, weight, args.serial_source, args.cpu_threads)).to('cuda:0')
    report = {
        'schema': 'ep188.gdn.output_projection_order_probe.v1',
        'layer': args.layer, 'rows': args.rows,
        'reference_sha256': sha256(args.reference),
        'tapid_capture_sha256': sha256(args.tapid_capture),
        'serial_source_sha256': sha256(args.serial_source),
        'hf_chunk_reproduces_reference_bitwise': True,
        'comparison': {},
        'scope': 'Only out_proj reduction order changes on HF recurrent gated input; TAPID upstream intermediates are not captured.',
    }
    for i, row in enumerate(args.rows):
        # All residual adds are FP32 before widening for comparison.
        chunk_mixed = residual[row] + chunk[0, row]
        rec_mixed = residual[row] + recurrent[0, row]
        serial_mixed = residual[row] + serial[i]
        tapid_error = actual_mixed[row].to('cuda:0').double() - golden_mixed[row].to('cuda:0').double()
        recurrent_delta = rec_mixed.double() - chunk_mixed.double()
        projection_delta = serial_mixed.double() - rec_mixed.double()
        leftover = tapid_error - recurrent_delta
        after_projection = leftover - projection_delta
        report['comparison'][str(row)] = {
            'tapid_vs_recurrent_delta': metrics(tapid_error, recurrent_delta),
            'leftover_vs_projection_delta': metrics(leftover, projection_delta),
            'after_projection_over_tapid_rms': (
                after_projection.square().mean().sqrt() /
                tapid_error.square().mean().sqrt()).item(),
            'projection_delta_rms': projection_delta.square().mean().sqrt().item(),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
