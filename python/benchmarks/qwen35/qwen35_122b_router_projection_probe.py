#!/usr/bin/env python3
"""Screen explicit generic FP32 dot orders on real saved HF residuals.

This diagnostic does not claim an end-to-end fix. Its output identifies a
candidate to validate with actual native inputs and the original full-model
numerical gate. HF normalization/projection must reproduce saved logits first.
"""
from __future__ import annotations
import argparse
import ctypes
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'python'),str(Path(__file__).parent)]
from tapid.bench.moe_acceptance import atomic_json,sha256_file

NAMES=['fma_serial','fma_interleaved2','fma_interleaved4','fma_interleaved8',
       'fma_interleaved16','fma_interleaved32','fma_contiguous2','fma_contiguous4',
       'fma_contiguous8','fma_contiguous16','fma_contiguous32','muladd_serial',
       'muladd_interleaved4','muladd_interleaved8','muladd_interleaved16','muladd_interleaved32']
NAMES += [f'fma_tile_permutation_{order}' for order in range(42)]
NAMES += [f'fma_slices_{slices}_align_{alignment}' for slices in range(3,8) for alignment in (8,16,32,64)]
NAMES += ['fma_slices_5_align_1']

def run(a,report):
    import torch
    from safetensors import safe_open
    from models.model_assembly.qwen3_5_122b_moe import loader
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNorm
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    manifest=json.loads((a.reference_dir/'manifest.json').read_text())
    entry=manifest['artifacts'][str(a.tokens)]
    reference=a.reference_dir/entry['file']
    if sha256_file(reference)!=entry['sha256']:raise ValueError('reference checksum mismatch')
    config=json.loads((a.checkpoint/'config.json').read_text())
    eps=config.get('text_config',config)['rms_norm_eps']
    index=json.loads((a.checkpoint/loader.INDEX_FILENAME).read_text())['weight_map']
    lib=ctypes.CDLL(str(a.probe_lib.resolve()))
    func=lib.router_project
    func.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*4+[ctypes.c_void_p]
    func.restype=ctypes.c_int
    normalize=lib.router_normalize_warp if a.norm_kind=='warp' else lib.router_normalize
    normalize.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*2+[ctypes.c_float,ctypes.c_void_p]
    normalize.restype=ctypes.c_int
    report.update(reference_sha256=entry['sha256'],probe_sha256=sha256_file(a.probe_lib),
                  checkpoint_revision=manifest.get('checkpoint_revision'),torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(0),cases={},semantics='HF residual inputs; standalone projection, not persistent or full-model acceptance')
    carrier=None
    if a.carrier is not None:
        if len(a.layers)!=1:
            raise ValueError('a captured carrier belongs to exactly one layer')
        width=2*loader.HIDDEN+30
        if a.carrier.stat().st_size!=a.tokens*width*4:
            raise ValueError('captured carrier shape/byte count mismatch')
        carrier=torch.frombuffer(bytearray(a.carrier.read_bytes()),dtype=torch.float32).reshape(a.tokens,width)
        if not torch.isfinite(carrier[:,:2*loader.HIDDEN]).all():
            raise ValueError('non-finite captured payload')
        report.update(carrier_sha256=sha256_file(a.carrier),
                      semantics='Captured native residual/normalization; standalone arithmetic diagnosis, not full-model acceptance')
    with safe_open(str(reference),framework='pt',device='cpu') as ref:
        for layer in a.layers:
            names=loader.tensor_names(layer)
            weights={}
            for key in ('post_norm','router'):
                with safe_open(str(a.checkpoint/index[names[key]]),framework='pt',device='cpu') as f:
                    weights[key]=f.get_tensor(names[key])
            h1=(ref.get_tensor('embed_out' if layer==0 else f'layer.{layer-1}.residual_out')+
                ref.get_tensor(f'layer.{layer}.mixer_out')).to('cuda:0')
            golden_logits=ref.get_tensor(f'layer.{layer}.router_logits')
            golden_ids=ref.get_tensor(f'layer.{layer}.router_topk_ids').int().sort(-1).values
            norm=Qwen3_5MoeRMSNorm(loader.HIDDEN,eps=eps).to('cuda:0',dtype=torch.float32)
            with torch.no_grad():
                norm.weight.copy_(weights['post_norm'].to('cuda:0',dtype=torch.float32))
                x=norm(h1).contiguous()
                w=weights['router'].to('cuda:0',dtype=torch.float32).contiguous()
                hf_logits=torch.nn.functional.linear(x,w).cpu()
                if a.launch_probe_lib is not None and layer==a.layers[0]:
                    launch=ctypes.CDLL(str(a.launch_probe_lib.resolve()))
                    code=launch.router_launch_begin()
                    if code:raise RuntimeError(f'CUPTI callback initialization code {code}')
                    try:
                        torch.nn.functional.linear(x,w);torch.cuda.synchronize()
                        code=launch.router_launch_metadata()
                        if code:raise RuntimeError(f'launch metadata query code {code}')
                        torch.nn.functional.linear(x,w);torch.cuda.synchronize()
                    finally:launch.router_launch_end()
                    report['launch_probe_sha256']=sha256_file(a.launch_probe_lib)
                if a.profile_hf and layer==a.layers[0]:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA]) as profile:
                        norm(h1)
                        torch.nn.functional.linear(x,w)
                        torch.cuda.synchronize()
                    profile.export_chrome_trace(str(a.output_dir/'hf_projection_trace.json'))
                    report['hf_projection_kernels']=[event.name for event in profile.events()
                        if event.device_type==torch.autograd.DeviceType.CUDA]
                if not torch.equal(hf_logits,golden_logits):
                    raise RuntimeError(f'layer {layer}: HF logits not reproduced bitwise')
                if carrier is not None:
                    native_h1=carrier[:,loader.HIDDEN:2*loader.HIDDEN].contiguous().to('cuda:0')
                    captured_x=carrier[:,:loader.HIDDEN].contiguous().to('cuda:0')
                    normalized_native=norm(native_h1).contiguous()
                    diagnostic={}
                    for name,tensor in (('hf_norm_native_h1',normalized_native),('captured_native_norm',captured_x)):
                        projected=torch.nn.functional.linear(tensor,w).cpu()
                        chosen=projected.softmax(-1).topk(loader.TOPK,-1).indices.int().sort(-1).values
                        bad=torch.where((chosen!=golden_ids).any(-1))[0].tolist()
                        diagnostic[name]=dict(mismatch_rows=bad,
                            logits_max_abs=float((projected-golden_logits).abs().max()),
                            norm_max_abs_hf=float((tensor-x).abs().max()),
                            rows=[dict(row=row,ids=chosen[row].tolist(),hf_ids=golden_ids[row].tolist(),
                                       top9_ids=projected[row].topk(loader.TOPK+1).indices.tolist(),
                                       top9_logits=projected[row].topk(loader.TOPK+1).values.tolist()) for row in bad[:12]])
                    report['captured_diagnosis']=diagnostic
                    report['captured_norm_bitwise_hf_for_native_h1']=torch.equal(captured_x,normalized_native)
                    report['captured_norm_max_abs_hf_for_native_h1']=float((captured_x-normalized_native).abs().max())
                    report['native_h1_max_abs_hf']=float((native_h1-h1).abs().max())
                    h1=native_h1
                    x=captured_x
                if a.native_norm:
                    actual=torch.empty_like(x)
                    scale=(weights['post_norm'].float()+1).to('cuda:0')
                    code=normalize(h1.data_ptr(),scale.data_ptr(),actual.data_ptr(),a.tokens,loader.HIDDEN,
                        eps,torch.cuda.current_stream().cuda_stream)
                    if code:raise RuntimeError(f'normalization CUDA code {code}')
                    report.setdefault('normalization',{})[str(layer)]=dict(
                        bitwise_hf=torch.equal(actual,x),max_abs=float((actual-x).abs().max()),kind=a.norm_kind)
                    x=actual
                output=torch.empty((a.tokens,loader.NUM_EXPERTS),device='cuda:0',dtype=torch.float32)
                cases={}
                for variant in a.variants:
                    name=NAMES[variant]
                    code=func(x.data_ptr(),w.data_ptr(),output.data_ptr(),a.tokens,loader.HIDDEN,
                              loader.NUM_EXPERTS,variant,torch.cuda.current_stream().cuda_stream)
                    if code:raise RuntimeError(f'projection CUDA code {code}')
                    logits=output.cpu()
                    ids=logits.softmax(-1).topk(loader.TOPK,-1).indices.int().sort(-1).values
                    bad=torch.where((ids!=golden_ids).any(-1))[0].tolist()
                    error=(logits-golden_logits).abs()
                    cases[name]=dict(mismatch_rows=bad,logits_max_abs=float(error.max()),
                                     bitwise_logits=torch.equal(logits,golden_logits),
                                     bitwise_full_shape_linear=torch.equal(logits,torch.nn.functional.linear(x,w).cpu()))
                report['cases'][str(layer)]=cases
                report['totals']={NAMES[i]:sum(len(v[NAMES[i]]['mismatch_rows']) for v in report['cases'].values()) for i in a.variants}
                atomic_json(a.output_dir/'report.json',report)
                print('layer',layer,'zero-flip orders', [name for name,value in cases.items() if not value['mismatch_rows']],flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','reference-dir','probe-lib','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--tokens',type=int,default=1024)
    p.add_argument('--layers',type=int,nargs='+',default=list(range(48)))
    p.add_argument('--profile-hf',action='store_true')
    p.add_argument('--native-norm',action='store_true')
    p.add_argument('--norm-kind',choices=('serial','warp'),default='serial')
    p.add_argument('--carrier',type=Path,help='Optional captured native carrier for a single layer; HF reference is still independently reproduced first')
    p.add_argument('--launch-probe-lib',type=Path,help='Optional standalone CUPTI argument diagnostic; never attach it to persistent runtime')
    p.add_argument('--variants',type=int,nargs='+',default=list(range(len(NAMES))))
    a=p.parse_args()
    if a.output_dir.exists():raise FileExistsError('use a fresh output directory')
    a.output_dir.mkdir(parents=True)
    report=dict(schema='tapid.router_projection_probe.v1',status='running',precision_fixed=False)
    try:run(a,report)
    except BaseException as error:
        report.update(status='failed',error=dict(type=type(error).__name__,message=str(error)))
        raise
    else:report['status']='completed'
    finally:atomic_json(a.output_dir/'report.json',report)

if __name__=='__main__':main()
