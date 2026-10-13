#!/usr/bin/env python3
"""EP2/EP4/EP8 full-model acceptance against a streamed HF FP32 reference."""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'python'), str(Path(__file__).parent)]
import torch
from safetensors.torch import load_file
from tapid.bench.abi import Abi, DTYPE_F32, MAX_DEVICES, N_ROWS_BUFFER
from tapid.bench.session import Session, Deployment
from models.model_assembly.qwen3_5_122b_moe import loader
import qwen35_122b_g2_multi as multi


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--reference-dir', type=Path, required=True)
    p.add_argument('--lib', type=Path, required=True)
    p.add_argument('--report-path', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--gpus', type=int, nargs='+', default=[0,1,2,3])
    p.add_argument('--token-lengths', type=multi.parse_token_lengths, default=(4,32,64,1024))
    p.add_argument('--work-slabs', type=int, default=16)
    p.add_argument('--recv-ring-depth', type=int, default=1)
    args = p.parse_args()
    if args.repeats < 2:
        p.error('at least two repeats are required')
    if len(args.gpus) not in (2,4,8) or len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        p.error('--gpus must specify two, four or eight distinct non-negative GPU ids')
    if args.work_slabs < 9:
        p.error('--work-slabs must be at least nine for quota=1')
    manifest = json.loads((args.reference_dir / 'manifest.json').read_text())
    if manifest.get('layer_count') != 48:
        raise ValueError('48-layer reference required')
    abi = Abi(args.lib)
    if (len(args.gpus) > abi[MAX_DEVICES] or
            max(args.token_lengths)*(loader.TOPK+2) > abi[N_ROWS_BUFFER]):
        raise ValueError('GPU/token count exceeds this library ABI; rebuild with matching capacities')
    missing = [n for n in args.token_lengths if str(n) not in manifest['artifacts']]
    if missing:
        raise ValueError(f'reference lacks token lengths: {missing}')
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    model = loader.stream_loaded_model(args.checkpoint, args.gpus, num_layers=48)
    report = {'layers':48, 'ep_degree':len(args.gpus), 'gpu_ids':args.gpus,
              'work_slabs':args.work_slabs, 'recv_ring_depth':args.recv_ring_depth,
              'repeats_per_origin':args.repeats,
              'library_sha256':multi._sha256(args.lib), 'source_sha':multi._git_sha(),
              'reference_manifest_sha256':multi._sha256(args.reference_dir/'manifest.json'),
              'results':{}, 'passed':False}
    compare_args = argparse.Namespace(atol=.01, rtol=.01)
    with Session(args.gpus, synthetic_experts=False, abi=abi, work_slabs=args.work_slabs,
                 recv_ring_depth=args.recv_ring_depth) as s:
        s.load_model(loader.ep_pipeline(abi,num_layers=48), lambda _: model,
                     Deployment(ep_group=(1<<len(args.gpus))-1,
                                mixer_group=(1<<len(args.gpus))-1,inflight_quota=1),timeout_ms=120000)
        for n in args.token_lengths:
            entry = manifest['artifacts'][str(n)]
            path = args.reference_dir / entry['file']
            if multi._sha256(path) != entry['sha256']:
                raise ValueError(f'corrupted reference: {path}')
            ref = load_file(str(path))
            outputs, elapsed, paths = [], [], []
            for repeat in range(args.repeats):
                for origin in range(len(args.gpus)):
                    rid = next(multi.REQUEST_IDS)
                    start = time.monotonic()
                    s.submit(rid,ref['embed_out'],n,3072,dtype=DTYPE_F32)
                    out = multi._fetch_tensor(s,rid,n,180000)
                    outputs.append(out); elapsed.append(time.monotonic()-start)
                    paths.append(multi._persist_raw(args.report_path,'full48',n,origin,repeat,out))
            report['results'][str(n)] = multi._outputs_result(
                outputs,ref['final_norm_out'],n,compare_args,'full48',range(len(args.gpus)),elapsed,paths,[])
            args.report_path.write_text(json.dumps(report,indent=2))
            print(n,report['results'][str(n)]['passed'],flush=True)
    report['passed'] = all(r['passed'] for r in report['results'].values())
    args.report_path.write_text(json.dumps(report,indent=2))
    return 0 if report['passed'] else 1

if __name__ == '__main__':
    raise SystemExit(main())
