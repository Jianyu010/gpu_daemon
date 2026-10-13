#!/usr/bin/env python3
"""Reproduce frozen precision measurements, or regenerate tables from archived reports."""
from __future__ import annotations
import argparse,contextlib,hashlib,io,json,os,shutil,subprocess,sys,tarfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[3]
CONTROL='7cb27b743abe75ab74adb41277d2276c0af60ce3'
REVISION='dc4d348443bc740c68e2d77492492c11606384d5'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)

def extract_reports(archive,destination):
    destination=Path(destination).resolve()
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar.getmembers():
            target=(destination/member.name).resolve()
            if (member.name.startswith('/') or not target.is_relative_to(destination)
                    or member.issym() or member.islnk()):
                raise ValueError('invalid report archive path: '+member.name)
        tar.extractall(destination)

def command(script,*args,env,log=None):
    argv=[env.get('TAPID_PRECISION_PYTHON',sys.executable),'-u',str(script),*map(str,args)]
    if log:
        with Path(log).open('w') as f:subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    else:subprocess.run(argv,env=env,check=True)

def configured(path):
    path=Path(path).resolve();config=json.loads(path.read_text())
    env=dict(os.environ,TAPID_PRECISION_CONFIG=str(path),TAPID_PRECISION_PYTHON=config['python'],PYTHONDONTWRITEBYTECODE='1')
    env['PATH']=str(Path(config['cuda_home'])/'bin')+os.pathsep+env['PATH']
    env['CUDA_HOME']=config['cuda_home']
    if config.get('gpu_uuid'):env['CUDA_VISIBLE_DEVICES']=config['gpu_uuid']
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_MODULE_LOADING='EAGER',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    env.pop('PYTORCH_CUDA_ALLOC_CONF',None)
    if config.get('ld_preload'):env['LD_PRELOAD']=config['ld_preload']
    return config,env

def prepare(a):
    work=a.work_dir.resolve()
    if work.exists():raise FileExistsError('prepare requires a fresh --work-dir')
    repo=a.repo_root.resolve()
    subprocess.run(['git','-C',str(repo),'cat-file','-e',CONTROL+'^{commit}'],check=True)
    config=dict(schema='tapid.precision.reproduction.v1',source_commit=CONTROL,work_dir=str(work),
        repo_root=str(repo),python=str(a.python.absolute()),checkpoint=str(a.checkpoint.resolve()),
        reference=str(a.reference_dir.resolve()),cuda_home=str(a.cuda_home.resolve()),cccl_include=str(a.cccl_include.resolve()),
        arch=a.arch,gpu_uuid=a.gpu_uuid or '',gpu_label=a.gpu_label,
        gpu_lock=str(a.gpu_lock.resolve() if a.gpu_lock else work.parent/'precision_gpu.lock'),
        checkpoint_revision=REVISION,ld_preload=a.ld_preload)
    work.mkdir(parents=True);(work/'sources').mkdir();(work/'results').mkdir()
    save(work/'config.json',config)
    for name in ('control','variants'):
        source=work/'sources'/name
        subprocess.run(['git','clone','--quiet','--shared','--no-checkout',str(repo),str(source)],check=True)
        subprocess.run(['git','-C',str(source),'checkout','--quiet','--detach',CONTROL],check=True)
    _,env=configured(work/'config.json')
    command(HERE/'ablate.py','prepare',env=env)
    print('Prepared config:',work/'config.json')

def preflight(config,env,gpu=False):
    reference=Path(config['reference']);manifest=json.loads((reference/'manifest.json').read_text())
    if manifest.get('layer_count')!=48 or manifest.get('checkpoint_revision')!=REVISION:
        raise ValueError('full48 reference with pinned checkpoint revision required')
    if not (Path(config['checkpoint'])/'model.safetensors.index.json').is_file():
        raise FileNotFoundError('checkpoint index missing')
    for tokens in ('4','32','64','1024'):
        entry=manifest['artifacts'][tokens]
        if sha(reference/entry['file'])!=entry['sha256']:raise ValueError('reference checksum mismatch: T'+tokens)
    if gpu:
        if not config.get('gpu_uuid'):raise ValueError('configure one authorized --gpu-uuid before GPU runs')
        code='import torch,transformers; assert torch.__version__.split("+")[0]=="2.6.0"; assert transformers.__version__=="5.14.1"; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0),torch.__version__,transformers.__version__)'
        subprocess.run([config['python'],'-c',code],env=env,check=True)

@contextlib.contextmanager
def gpu_lock(config):
    import fcntl
    path=Path(config['gpu_lock']);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);yield

def control(config,env):
    work=Path(config['work_dir']);source=work/'sources/control';out=work/'results'
    preflight(config,env,gpu=True)
    builder=source/'scripts/research/moe_1010/build_profile_library.py'
    # The frozen builder predates --arch. Its calibrated source is sm80-only.
    if config['arch']!='sm_80':raise ValueError('the published frozen reduction experiment requires sm_80')
    command(builder,'--build-dir',out/'builds/control','--workers','80','--max-devices','8',
        '--max-tokens','10240','--token-buffers','15','--gdn-hf-operands','--gdn-hf-chunk',
        '--fa-hf-operands','--moe-hf-ffn','--cccl-include',config['cccl_include'],env=env)
    lib=out/'builds/control/libtapid_profile_py.so'
    with gpu_lock(config):
        command(source/'tests/st/real_weights/qwen35_122b_streamed.py',
            '--checkpoint',config['checkpoint'],'--reference-dir',config['reference'],'--lib',lib,
            '--layers','48','--gpu','0','--candidate','hf-moe-ffn','--require-build-provenance',
            '--token-lengths','4,32,64,1024','--repeats','2','--work-slabs','9','--timeout-ms','180000',
            '--output-dir',out/'full_control',env=env,log=out/'full_control.log')
        command(source/'tests/st/real_weights/qwen35_122b_streamed_identity.py',
            '--report',out/'full_control/report.json','--reference-dir',config['reference'],
            '--output',out/'full_control/identity-audit.json',env=env)
    # Preserve the unmodified historical report and assess new strict gates separately.
    sys.path.insert(0,str(REPO/'python'))
    from tapid.bench.precision_gate import assess_streamed
    result=assess_streamed(json.loads((out/'full_control/report.json').read_text()),[4,32,64,1024],2)
    save(out/'full_control/strict-gates.json',result)
    if not result['passed']:raise RuntimeError('control strict numerical/router/repeat gate failed')

def render(work,env):
    out=Path(work)/'results'
    supporting=REPO/'docs/research/moe_1010/precision_pr_validation_20261013'
    for name in ('PR_IMPLEMENTATION_GUIDE.md','pr_source_index.json','implementation_diffs.tar.gz'):
        source=supporting/name
        if source.is_file():shutil.copy2(source,out/name)
    command(HERE/'summarize.py',env=env)
    command(HERE/'collect_details.py',env=env)
    command(HERE/'render_report.py','--summary',out/'summary.json','--output',out,env=env)
    command(HERE/'render_details.py','--input',out/'details_summary.json','--output',out,env=env)
    print('Reports:',out/'PRECISION_PR_DETAILS.md')

def from_evidence(a):
    work=a.work_dir.resolve();evidence=a.evidence_dir.resolve()
    if work.exists():raise FileExistsError('from-evidence requires a fresh work directory')
    # Check both archives before extracting or running any report computation.
    for name in ('reports.tar.gz','supplement_reports.tar.gz'):
        expected=(evidence/(name+'.sha256')).read_text().split()[0]
        if sha(evidence/name)!=expected:raise ValueError('archive checksum mismatch: '+name)
    out=work/'results';out.mkdir(parents=True)
    for name in ('reports.tar.gz','supplement_reports.tar.gz'):extract_reports(evidence/name,out)
    cfg=dict(work_dir=str(work),python=sys.executable,cuda_home='/usr/local/cuda',gpu_label='3')
    save(work/'config.json',cfg);_,env=configured(work/'config.json')
    render(work,env)
    # Compare regenerated numbers, not machine paths, timestamps or report prose.
    expected=json.loads((evidence/'details_summary.json').read_text());actual=json.loads((out/'details_summary.json').read_text())
    for key in ('performance','prefix_performance','accuracy','default_on_patch_control_matches_original'):
        if expected[key]!=actual[key]:raise ValueError('regenerated numerical evidence differs: '+key)
    for name in ('accuracy_by_layer.csv','native_performance_cases.csv'):
        if (out/name).read_bytes()!=(evidence/name).read_bytes():raise ValueError('regenerated CSV differs: '+name)
    save(work/'verification.json',dict(passed=True,phase='report-regeneration',gpu_execution=False,
        accuracy_variants=len(actual['accuracy']),endpoint_rows=sum(1 for _ in (out/'accuracy_by_layer.csv').open())-1,
        timing_cases=sum(1 for _ in (out/'native_performance_cases.csv').open())-1,
        archives={name:sha(evidence/name) for name in ('reports.tar.gz','supplement_reports.tar.gz')}))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    prep=sub.add_parser('prepare',help='create source-pinned isolated trees; no CUDA execution')
    for name in ('work-dir','checkpoint','reference-dir','cccl-include'):prep.add_argument('--'+name,type=Path,required=True)
    prep.add_argument('--repo-root',type=Path,default=REPO);prep.add_argument('--python',type=Path,default=Path(sys.executable))
    prep.add_argument('--cuda-home',type=Path,default=Path(os.environ.get('CUDA_HOME','/usr/local/cuda')))
    prep.add_argument('--arch',default='sm_80');prep.add_argument('--gpu-uuid');prep.add_argument('--gpu-label',default='selected GPU')
    prep.add_argument('--gpu-lock',type=Path);prep.add_argument('--ld-preload')
    for action in ('preflight','build','control','run','report'):
        child=sub.add_parser(action);child.add_argument('--config',type=Path,required=True)
        if action=='build':child.add_argument('--variants',nargs='*',default=[])
    archived=sub.add_parser('from-evidence',help='checksum archives and regenerate every reported table/figure without CUDA')
    archived.add_argument('--work-dir',type=Path,required=True);archived.add_argument('--evidence-dir',type=Path,default=REPO/'docs/research/moe_1010/precision_pr_validation_20261013')
    a=p.parse_args()
    if a.action=='prepare':prepare(a);return 0
    if a.action=='from-evidence':from_evidence(a);return 0
    config,env=configured(a.config);work=Path(config['work_dir']);out=work/'results'
    if a.action=='report':render(work,env);return 0
    preflight(config,env,gpu=a.action in ('control','run','preflight'))
    if a.action=='preflight':print('PASS: checkpoint/reference hashes and pinned CUDA Python stack');return 0
    if a.action=='build':command(HERE/'ablate.py','build',*a.variants,env=env);return 0
    if a.action=='control':control(config,env);return 0
    # Build all arms before any measured timing; do not overlap compilation and profiling.
    command(HERE/'ablate.py','build',env=env);control(config,env)
    command(HERE/'run_suite.py',env=env,log=out/'suite.log')
    command(HERE/'run_native_suite.py',env=env,log=out/'native-suite.log')
    command(HERE/'supplement.py','prepare-build',env=env,log=out/'supplement-build.log')
    command(HERE/'supplement.py','run',env=env,log=out/'supplement_all.log')
    command(HERE/'prefix_supplement.py','run',env=env,log=out/'prefix_supplement.log')
    render(work,env)
    return 0
if __name__=='__main__':raise SystemExit(main())
