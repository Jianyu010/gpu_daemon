#!/usr/bin/env python3
"""Production router/FFN arithmetic on saved actual native mixer output."""
import argparse,ctypes,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/"python"),str(Path(__file__).parent)]
def main():
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from qwen35_122b_native_common import loader,load_layer,compare
    from tapid.bench.moe_acceptance import atomic_json
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","reference-dir","stage-results","probe-lib","output-dir"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--gpu",type=int,default=0);p.add_argument("--tokens",type=int,default=1024)
    p.add_argument("--layer",type=int,default=0)
    p.add_argument("--experts",type=int,default=8)
    p.add_argument("--hf-ffn",action="store_true")
    p.add_argument("--integrated-output",type=Path)
    p.add_argument("--router-topk-order",choices=("expert","probability"),default="expert")
    p.add_argument("--profile-hf",action="store_true")
    p.add_argument("--launch-probe-lib",type=Path)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.cuda.set_device(a.gpu);torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision("highest")
    h1=torch.frombuffer(bytearray((a.stage_results/"native-stage-7.f32").read_bytes()),dtype=torch.float32).reshape(a.tokens,3072).to(a.gpu)
    raw=load_layer(a.checkpoint,a.layer);names=loader.tensor_names(a.layer)
    scale=(raw[names["post_norm"]].float()+1).to(a.gpu)
    rw=raw[names["router"]].contiguous().to(a.gpu)
    sw=raw[names["shared_gate"]].contiguous().to(a.gpu)
    carrier=torch.empty((a.tokens,6174),device=a.gpu,dtype=torch.float32)
    lib=ctypes.CDLL(str(a.probe_lib))
    router=lib.tapid_moe_router_probe;router.argtypes=[ctypes.c_int,*([ctypes.c_void_p]*5),ctypes.c_uint32];router.restype=ctypes.c_int
    code=router(a.gpu,h1.data_ptr(),scale.data_ptr(),rw.data_ptr(),sw.data_ptr(),carrier.data_ptr(),a.tokens)
    if code:raise RuntimeError(f"router CUDA {code}")
    x=carrier[:,:3072].contiguous()
    (a.output_dir/"native-router-carrier.f32").write_bytes(carrier.cpu().numpy().tobytes())
    normalized=h1*torch.rsqrt((h1*h1).mean(-1,keepdim=True)+1e-6)*scale
    logits=F.linear(x,rw.float());prob=logits.softmax(-1);values,ids=prob.topk(8,-1);values/=values.sum(-1,keepdim=True)
    original_ids=ids.clone()
    if a.router_topk_order=="expert":
        order=ids.argsort(-1);ids=ids.gather(-1,order);values=values.gather(-1,order)
    actual_ids=carrier[:,6144::3].contiguous().view(torch.int32)[:,:8]
    actual_weights=carrier[:,6145::3][:,:8]
    shared=F.linear(x,sw.float()).sigmoid()
    report=dict(schema="tapid.moe.actual_operand_arithmetic.v1",normalized=compare(x.cpu(),normalized.cpu()),
        router_ids_equal=bool(torch.equal(actual_ids.long(),ids)),router_weights=compare(actual_weights.cpu(),values.cpu()),
        router_weights_bitwise_mismatched=int((actual_weights.contiguous().view(torch.int32)!=values.contiguous().view(torch.int32)).sum()),
        shared_gate=compare(carrier[:,6169:6170].cpu(),shared.cpu()),experts={})
    counts=torch.bincount(ids.flatten(),minlength=256)
    selected=[eid for eid in counts.topk(min(a.experts,256)).indices.tolist() if counts[eid]>0]
    bindings=loader.build_expert_bindings(raw,device=f"cuda:{a.gpu}",num_layers=48,layers=[a.layer],expert_ids=selected,include_shared=True)
    ffn=lib.tapid_moe_hf_ffn_probe if a.hf_ffn else lib.tapid_moe_ffn_probe
    ffn.argtypes=[ctypes.c_int,*([ctypes.c_void_p]*5),ctypes.c_uint32]+([ctypes.c_uint32] if a.hf_ffn else []);ffn.restype=ctypes.c_int
    combined=torch.zeros((a.tokens,3072),device=a.gpu,dtype=torch.float32)
    native_combined=torch.zeros_like(combined)
    grouped_slots=torch.zeros((a.tokens,8,3072),device=a.gpu,dtype=torch.float32)
    for binding in sorted(bindings,key=lambda b:b.expert_id):
        eid=binding.expert_id
        if eid==256:token_ids=torch.arange(a.tokens,device=a.gpu)
        else:_,token_ids=torch.where(ids.T==eid)
        xx=x[token_ids].contiguous();rows=len(xx)
        intermediate=torch.empty((rows,1024),device=a.gpu,dtype=torch.float32);output=torch.empty((rows,3072),device=a.gpu,dtype=torch.float32)
        code=ffn(a.gpu,xx.data_ptr(),binding.gate_up.data_ptr(),binding.down.data_ptr(),intermediate.data_ptr(),output.data_ptr(),rows,*([int(eid==256)] if a.hf_ffn else []))
        if code:raise RuntimeError(f"FFN CUDA {code}")
        if eid==256:
            gate=F.linear(xx,raw[names["shared_gate_proj"]].to(a.gpu).float());up=F.linear(xx,raw[names["shared_up_proj"]].to(a.gpu).float())
        else:
            gate,up=F.linear(xx,raw[names["experts_gate_up"]][eid].to(a.gpu).float()).chunk(2,-1)
        if a.profile_hf and (eid==selected[0] or eid==256):
            ww=(raw[names["shared_gate_proj"]] if eid==256 else raw[names["experts_gate_up"]][eid]).to(a.gpu).float()
            if a.launch_probe_lib and eid==selected[0]:
                launch=ctypes.CDLL(str(a.launch_probe_lib))
                if launch.router_launch_begin():raise RuntimeError("CUPTI subscribe failed")
                try:
                    F.linear(xx,ww);torch.cuda.synchronize()
                    report["launch_query_code"]=launch.router_launch_metadata()
                    F.linear(xx,ww);torch.cuda.synchronize()
                finally:launch.router_launch_end()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                F.linear(xx,ww);torch.cuda.synchronize()
            report.setdefault("hf_projection_kernels",{})[str(eid)]=[e.name for e in prof.events() if e.device_type==torch.autograd.DeviceType.CUDA]
        expected_intermediate=F.silu(gate)*up
        down_weight=(raw[names["shared_down_proj"]] if eid==256 else raw[names["experts_down"]][eid]).to(a.gpu).float()
        expected_output=F.linear(expected_intermediate,down_weight)
        same_operand=F.linear(intermediate,down_weight)
        if eid==256:
            if a.integrated_output:
                grouped=grouped_slots.sum(1)
                p0=grouped_slots[:,0]+grouped_slots[:,4];p1=grouped_slots[:,1]+grouped_slots[:,5]
                p2=grouped_slots[:,2]+grouped_slots[:,6];p3=grouped_slots[:,3]+grouped_slots[:,7]
                explicit=((p0+p1)+p2)+p3
                report['grouped_sum']=compare(explicit.cpu(),grouped.cpu())
                (a.output_dir/'hf-grouped-routed.f32').write_bytes(grouped.cpu().numpy().tobytes())
                (a.output_dir/'hf-routed.f32').write_bytes(combined.cpu().numpy().tobytes())
                (a.output_dir/'hf-shared.f32').write_bytes((expected_output*shared).cpu().numpy().tobytes())
            combined=combined+expected_output*shared
            native_combined=native_combined+output*shared
        else:
            slots,_=torch.where(ids.T==eid)
            factor=values[token_ids,slots,None]
            original_slots=(original_ids[token_ids]==eid).int().argmax(-1)
            grouped_slots[token_ids,original_slots]=expected_output*factor
            combined.index_add_(0,token_ids,expected_output*factor)
            native_combined.index_add_(0,token_ids,output*factor)
        report["experts"][str(eid)]=dict(rows=rows,gate_up=compare(intermediate.cpu(),expected_intermediate.cpu()),
            gate_up_bitwise_mismatches=int((intermediate.view(torch.int32)!=expected_intermediate.view(torch.int32)).sum()),
            down_same_operand=compare(output.cpu(),same_operand.cpu()),propagated=compare(output.cpu(),expected_output.cpu()))
        print(eid,report["experts"][str(eid)],flush=True)
    if a.integrated_output:
        (a.output_dir/'hf-moe.f32').write_bytes(combined.cpu().numpy().tobytes())
        combined=combined+h1;native_combined=native_combined+h1
        manifest=json.loads((a.reference_dir/"manifest.json").read_text())
        with safe_open(str(a.reference_dir/manifest['artifacts'][str(a.tokens)]['file']),framework='pt',device='cpu') as handle:
            golden=handle.get_tensor(f'layer.{a.layer}.residual_out')
        integrated=torch.frombuffer(bytearray(a.integrated_output.read_bytes()),dtype=torch.float32).reshape(a.tokens,3072)
        report['assembled']=dict(hf_vs_saved=compare(combined.cpu(),golden),native_components_vs_integrated=compare(native_combined.cpu(),integrated),
            native_components_vs_saved=compare(native_combined.cpu(),golden))
        (a.output_dir/'hf-assembled.f32').write_bytes(combined.cpu().numpy().tobytes())
        (a.output_dir/'native-components-assembled.f32').write_bytes(native_combined.cpu().numpy().tobytes())
    atomic_json(a.output_dir/"report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="experts"},indent=2))
if __name__=="__main__":main()
