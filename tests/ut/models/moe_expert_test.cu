// Focused GPU tests for Qwen3.5-122B routed moe_expert.
//
// Issuer-fidelity contract (issue #188 G2.1 regression): the SOP declares
// FetchRule::Single, so the scoreboard carries exactly ONE source block —
// input_blocks[0], the post-dispatch routed carrier — and BuildTileCtx fills
// route_in[0]/contrib_in_[0]/token_in_[0] from it. route_in[1] and
// contrib_in_[1] are always null on this path; only the carrier BYTES reach
// stage 1 twice: in_[0] is the stage-0 gate/up intermediate, while in_[1] is
// the retained SOP source (residual operand). The down-stage contexts below
// mirror that exact shape: route metadata is read from slot 0, carrier bytes
// (route-weight tail, SELF residual payload) from in_[1].
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include "core/shared/buffer_types.cuh"
#include "core/shared/config.cuh"
#include "core/shared/routed_carrier.cuh"
#include "models/workerop/common/expert_ffn.cuh"
#include "models/model_assembly/qwen3_5_122b_moe/model_spec.cuh"
#include "core/shared/sop_registry.cuh"
#include "tapid/registry.cuh"
#include "tapid/worker_op.cuh"
__constant__ DeviceConfig d_config;
namespace {
constexpr FuncType GateOp=qwen35_122b::op::MoeGateUp, DownOp=qwen35_122b::op::MoeDown;
constexpr uint32_t Rows=2, kRowStride=6208, Probe=16;
constexpr uint32_t OutWidth=qwen35_122b::kHidden+1;
int pass=0, fail=0;
void Check(const char* n,bool ok){std::printf("  %s %s\n",ok?"[PASS]":"[FAIL]",n);ok?++pass:++fail;}
#define CK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));std::exit(2);}}while(0)
__device__ ThreadLayout TL(){return ThreadLayout{threadIdx.x,blockDim.x};}
__global__ void Exercise(const float* carrier,const float* wg,const float* wu,const float* wd,
 float* mid,float* out,const DestRoute* route,DestRoute* route_out,
 const __nv_bfloat16* bc,const __nv_bfloat16* bi,__nv_bfloat16* bo,
 const DestRoute* br,DestRoute* bro,const ContribCount* contrib_in,ContribCount* contrib_out,uint32_t* r){
 auto gate=WorkerBodyFor(GateOp);auto down=WorkerBodyFor(DownOp);
 if(!gate||!down){if(!threadIdx.x)r[0]=0;return;}
 tapid::TileCtx c{};
 c.row_beg=0;c.row_end=1;c.col_beg=0;c.col_end=Probe;c.K=qwen35_122b::kHidden;
 c.N=qwen35_122b::kMoeIntermediate;c.in_stride=kRowStride;c.out_stride=kRowStride;
 c.in_[0]=carrier;c.out_=out;c.in_dtype=DType::F32;c.out_dtype=DType::F32;
 c.route_in[0]=route;c.n_in=1;c.n_wt=0;c.tl=TL();bool sg=gate(c);
 bool sg_untouched=true;const float sentinel=__uint_as_float(0x5a5a5a5au);
 for(uint32_t col=0;col<Probe;col++)sg_untouched&=out[col]==sentinel;
 c=tapid::TileCtx{};c.row_beg=1;c.row_end=2;c.col_beg=0;c.col_end=Probe;
 c.K=qwen35_122b::kHidden;c.N=qwen35_122b::kMoeIntermediate;
 c.in_stride=kRowStride;c.out_stride=kRowStride;c.weight_stride=qwen35_122b::kHidden*qwen35_122b::kMoeIntermediate;
 c.in_[0]=carrier;c.wt_[0]=wg;c.wt_[1]=wu;c.out_=mid;c.in_dtype=DType::F32;
 c.wt_dtype[0]=DType::F32;c.wt_dtype[1]=DType::F32;c.out_dtype=DType::F32;
 c.route_in[0]=route;c.n_in=1;c.n_wt=2;c.tl=TL();bool rg=gate(c);
 c=tapid::TileCtx{};c.row_beg=1;c.row_end=2;c.col_beg=0;c.col_end=Probe;
 c.K=qwen35_122b::kMoeIntermediate;c.N=OutWidth;c.in_stride=kRowStride;c.out_stride=kRowStride;
 c.weight_stride=qwen35_122b::kMoeIntermediate*qwen35_122b::kHidden;
 c.in_[0]=mid;c.in_[1]=carrier;c.wt_[0]=wd;c.out_=out;c.in_dtype=DType::F32;
 c.wt_dtype[0]=DType::F32;c.out_dtype=DType::F32;c.route_in[0]=route;
 c.route_out=route_out;c.contrib_in_[0]=contrib_in;c.contrib_out_=contrib_out;
 c.n_in=2;c.n_wt=1;c.tl=TL();bool rd=down(c);
 c.col_beg=qwen35_122b::kHidden;c.col_end=OutWidth;bool rw=down(c);
 c=tapid::TileCtx{};c.row_beg=1;c.row_end=2;c.col_beg=0;c.col_end=Probe;
 c.K=qwen35_122b::kMoeIntermediate;c.N=OutWidth;c.in_stride=kRowStride;c.out_stride=kRowStride;
 c.in_[0]=bi;c.in_[1]=bc;c.out_=bo;c.in_dtype=DType::BF16;c.out_dtype=DType::BF16;
 c.route_in[0]=br;c.route_out=bro;c.contrib_in_[0]=contrib_in;c.contrib_out_=contrib_out;
 c.n_in=2;c.n_wt=0;c.tl=TL();bool sd=down(c);
 c.col_beg=qwen35_122b::kHidden;c.col_end=OutWidth;bool sw=down(c);
 c=tapid::TileCtx{};c.row_beg=0;c.row_end=1;c.col_beg=0;c.col_end=Probe;
 c.K=qwen35_122b::kMoeIntermediate;c.N=OutWidth;c.in_stride=kRowStride;c.out_stride=kRowStride;
 c.in_[0]=mid;c.in_[1]=carrier;c.out_=out;c.in_dtype=DType::F32;c.out_dtype=DType::F32;
 c.route_in[0]=route;c.route_out=route_out;c.contrib_in_[0]=contrib_in;c.contrib_out_=contrib_out;
 c.n_in=2;c.n_wt=0;c.tl=TL();bool sfd=down(c);
 c.col_beg=qwen35_122b::kHidden;c.col_end=OutWidth;bool sfw=down(c);
 if(!threadIdx.x){r[0]=1;r[1]=sg;r[2]=rg;r[3]=rd;r[4]=rw;r[5]=sd;r[6]=sw;r[7]=sfd;r[8]=sfw;r[9]=sg_untouched;}
}
}
int main(){
 int ndev=0;cudaGetDeviceCount(&ndev);if(!ndev){puts("NO GPU");return 0;}cudaSetDevice(0);
 if(!tapid::InitRegistries()){puts("InitRegistries failed");return 1;}
 auto gd=tapid::HostWorkerDescriptorFor(GateOp);auto dd=tapid::HostWorkerDescriptorFor(DownOp);
 auto sop=tapid::HostSopFor((uint16_t)qwen35_122b::node::MoeExpert);
 auto til=tapid::HostSopTilingFor((uint16_t)qwen35_122b::node::MoeExpert);
 Check("GateUp WorkerOP registered",gd!=nullptr);
 Check("Down declares two inputs and packed matrix base 2",dd&&dd->n_inputs==2&&dd->n_weights==1&&dd->expert_matrix_base==2);
 Check("SOP dims 3072->1024->3073 and FullBarrier",
  sop&&sop->n_stages==2&&sop->stage[0].params.gemm.tile_k==qwen35_122b::kHidden&&
  sop->stage[0].params.gemm.tile_n==qwen35_122b::kMoeIntermediate&&
  sop->stage[1].params.gemm.tile_k==qwen35_122b::kMoeIntermediate&&
  sop->stage[1].params.gemm.tile_n==OutWidth&&sop->stage[1].dep==StageDependency::FullBarrier);
 Check("SOP segment tiling registered",til&&til->n_stages==2);
 if(!gd||!dd||!sop||!til){std::printf("%d passed, %d failed\n",pass,fail);return 1;}
 tapid::TileChoice a{},b{};tapid::TileQuery q{};q.shape=StageShape::Uniform;q.rows=10240;
 q.cols=qwen35_122b::kMoeIntermediate;q.inner_k=qwen35_122b::kHidden;
 bool ta=til->stage[0](q,&a);q.cols=OutWidth;q.inner_k=qwen35_122b::kMoeIntermediate;
 bool tb=til->stage[1](q,&b);
 Check("segment tiling fits worker caps",ta&&tb&&a.segment_rows&&b.segment_rows&&
  a.tile_rows==32&&b.tile_rows==32&&a.tile_cols==256&&b.tile_cols==256&&
  tapid::TileChoiceFitsWorker(*gd,a,q.rows,qwen35_122b::kMoeIntermediate)&&
  tapid::TileChoiceFitsWorker(*dd,b,q.rows,OutWidth));
 constexpr uint64_t row_tile_bound=(10240u+31u*258u)/32u;
 constexpr uint64_t col_tile_count=(OutWidth+255u)/256u;
 Check("worst-case 258-segment contribution is 569x13=7397 jobs",
  row_tile_bound==569u&&col_tile_count==13u&&row_tile_bound*col_tile_count==7397u&&
  row_tile_bound*col_tile_count<tapid::capacity::kMaxJobsPerStage);
 const size_t n=(size_t)Rows*kRowStride,ng=(size_t)qwen35_122b::kHidden*qwen35_122b::kMoeIntermediate;
 const size_t nw=(size_t)qwen35_122b::kMoeIntermediate*qwen35_122b::kHidden;
 std::vector<float> hc(n),hwg(ng),hwu(ng),hwd(nw),hmid(n),hout(n);
 hc[kRowStride]=2;hc[kRowStride+1]=1;hwg[0]=1;hwu[qwen35_122b::kMoeIntermediate]=3;hwd[0]=2;
 uint32_t eid=7;std::memcpy(&hc[kRowStride+6144],&eid,4);hc[kRowStride+6145]=0.25f;
 for(unsigned c=0;c<Probe;c++){
  hc[kRowStride+qwen35_122b::kHidden+c]=10.0f+c;
  hc[qwen35_122b::kHidden+c]=50.0f+c;
 }
 uint32_t sent=0x5a5a5a5a;float sentinel;std::memcpy(&sentinel,&sent,4);std::fill(hout.begin(),hout.end(),sentinel);
 std::vector<DestRoute> hr(Rows),hor(Rows);hr[0].expert_id=EXPERT_SELF;hr[1].expert_id=7;
 std::vector<__nv_bfloat16> hbc(n,__float2bfloat16(0)),hbi(n,__float2bfloat16(0)),hbo(n,__float2bfloat16(-9));
 std::vector<DestRoute> hbr(Rows),hbor(Rows);hbr[1].expert_id=EXPERT_SELF;
 std::vector<ContribCount> hcc(Rows,ContribCount{10u,3u}),hco(Rows,ContribCount{0u,0u});
 for(unsigned c=0;c<Probe;c++)hbc[kRowStride+qwen35_122b::kHidden+c]=__float2bfloat16(20.0f+c);
 float *dc=nullptr,*dwg=nullptr,*dwu=nullptr,*dwd=nullptr,*dmid=nullptr,*dout=nullptr;
 __nv_bfloat16 *dbc=nullptr,*dbi=nullptr,*dbo=nullptr;DestRoute *dr=nullptr,*dor=nullptr,*dbr=nullptr,*dbor=nullptr;ContribCount *dcc=nullptr,*dco=nullptr;uint32_t* res=nullptr;
 CK(cudaMalloc(&dc,n*4));CK(cudaMalloc(&dwg,ng*4));CK(cudaMalloc(&dwu,ng*4));CK(cudaMalloc(&dwd,nw*4));
 CK(cudaMalloc(&dmid,n*4));CK(cudaMalloc(&dout,n*4));CK(cudaMalloc(&dr,Rows*sizeof(DestRoute)));CK(cudaMalloc(&dor,Rows*sizeof(DestRoute)));
 CK(cudaMalloc(&dbc,n*sizeof(__nv_bfloat16)));CK(cudaMalloc(&dbi,n*sizeof(__nv_bfloat16)));CK(cudaMalloc(&dbo,n*sizeof(__nv_bfloat16)));
 CK(cudaMalloc(&dbr,Rows*sizeof(DestRoute)));CK(cudaMalloc(&dbor,Rows*sizeof(DestRoute)));
 CK(cudaMalloc(&dcc,Rows*sizeof(ContribCount)));CK(cudaMalloc(&dco,Rows*sizeof(ContribCount)));CK(cudaMalloc(&res,10*4));
 CK(cudaMemcpy(dc,hc.data(),n*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(dwg,hwg.data(),ng*4,cudaMemcpyHostToDevice));
 CK(cudaMemcpy(dwu,hwu.data(),ng*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(dwd,hwd.data(),nw*4,cudaMemcpyHostToDevice));
 CK(cudaMemcpy(dr,hr.data(),Rows*sizeof(DestRoute),cudaMemcpyHostToDevice));CK(cudaMemcpy(dbc,hbc.data(),n*sizeof(__nv_bfloat16),cudaMemcpyHostToDevice));
 CK(cudaMemcpy(dbr,hbr.data(),Rows*sizeof(DestRoute),cudaMemcpyHostToDevice));
 CK(cudaMemcpy(dcc,hcc.data(),Rows*sizeof(ContribCount),cudaMemcpyHostToDevice));CK(cudaMemcpy(dco,hco.data(),Rows*sizeof(ContribCount),cudaMemcpyHostToDevice));
 CK(cudaMemcpy(dout,hout.data(),n*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(dbo,hbo.data(),n*sizeof(__nv_bfloat16),cudaMemcpyHostToDevice));
 CK(cudaMemset(dmid,0,n*4));CK(cudaMemset(dbi,0,n*sizeof(__nv_bfloat16)));CK(cudaMemset(res,0,10*4));
 CK(cudaFuncSetAttribute(Exercise,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)EXPERT_FFN_MAX_SMEM_BYTES));
 Exercise<<<1,256,EXPERT_FFN_MAX_SMEM_BYTES>>>(dc,dwg,dwu,dwd,dmid,dout,dr,dor,dbc,dbi,dbo,dbr,dbor,dcc,dco,res);
 CK(cudaGetLastError());CK(cudaDeviceSynchronize());uint32_t r[10]{};CK(cudaMemcpy(r,res,sizeof(r),cudaMemcpyDeviceToHost));
 Check("registered GPU bodies resolve",r[0]);Check("SELF GateUp succeeds",r[1]);Check("routed GateUp succeeds",r[2]);
 Check("routed Down runs",r[3]);Check("routed route weight tail writes",r[4]);Check("BF16 SELF residual copy",r[5]);Check("SELF weight tail writes",r[6]);
 Check("F32 SELF Down runs",r[7]);Check("F32 SELF weight tail writes",r[8]);
 std::vector<float> goti(n),goto_(n);std::vector<DestRoute> gotr(Rows);std::vector<__nv_bfloat16> gotbo(n);std::vector<DestRoute> gotbr(Rows);std::vector<ContribCount> gotcc(Rows);
 CK(cudaMemcpy(goti.data(),dmid,n*4,cudaMemcpyDeviceToHost));CK(cudaMemcpy(goto_.data(),dout,n*4,cudaMemcpyDeviceToHost));
 CK(cudaMemcpy(gotr.data(),dor,Rows*sizeof(DestRoute),cudaMemcpyDeviceToHost));CK(cudaMemcpy(gotbo.data(),dbo,n*sizeof(__nv_bfloat16),cudaMemcpyDeviceToHost));
 CK(cudaMemcpy(gotbr.data(),dbor,Rows*sizeof(DestRoute),cudaMemcpyDeviceToHost));CK(cudaMemcpy(gotcc.data(),dco,Rows*sizeof(ContribCount),cudaMemcpyDeviceToHost));
 bool copy=true,self_copy=true;
 for(unsigned c=0;c<Probe;c++){
  copy&=__bfloat162float(gotbo[kRowStride+c])==20.0f+c;
  self_copy&=goto_[c]==50.0f+c;
 }
 float swiglu=(2.0f/(1.0f+std::exp(-2.0f)))*3.0f;
 Check("SELF GateUp output untouched",r[9]);Check("routed GateUp SwiGLU value",std::fabs(goti[kRowStride]-swiglu)<1e-3f);
 Check("routed Down value",std::fabs(goto_[kRowStride]-2*swiglu)<1e-3f);Check("route weight survives in row tail",goto_[kRowStride+qwen35_122b::kHidden]==0.25f);
 Check("DestRoute copied from carrier sidecar slot 0",gotr[1].expert_id==7);Check("BF16 copy honors row stride",copy);
 Check("SELF route weight is one",__bfloat162float(gotbo[kRowStride+qwen35_122b::kHidden])==1);
 Check("SELF DestRoute copied from carrier sidecar slot 0",gotbr[1].expert_id==EXPERT_SELF);
 Check("expected contribution count survives Down",gotcc[1].expected==10u&&gotcc[1].arrived==0u);
 Check("F32 SELF residual copy",self_copy);
 Check("F32 SELF route weight is one",goto_[qwen35_122b::kHidden]==1.0f);
 Check("F32 SELF DestRoute copied from carrier sidecar slot 0",gotr[0].expert_id==EXPERT_SELF);
 Check("F32 SELF expected count survives Down",gotcc[0].expected==10u&&gotcc[0].arrived==0u);
 cudaFree(dc);cudaFree(dwg);cudaFree(dwu);cudaFree(dwd);cudaFree(dmid);cudaFree(dout);cudaFree(dr);cudaFree(dor);
 cudaFree(dbc);cudaFree(dbi);cudaFree(dbo);cudaFree(dbr);cudaFree(dbor);cudaFree(dcc);cudaFree(dco);cudaFree(res);
 std::printf("moe_expert_test: %d passed, %d failed\n",pass,fail);return fail?1:0;
}