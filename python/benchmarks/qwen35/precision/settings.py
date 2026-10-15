"""Machine configuration shared by CLI children; no server-specific defaults."""
import json,os,sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[4]
config_path=os.environ.get('TAPID_PRECISION_CONFIG')
CONFIG=json.loads(Path(config_path).read_text()) if config_path else {}
BASE=Path(CONFIG.get('work_dir',REPO/'data/results/precision_reproduction')).resolve()
SRC=BASE/'sources/variants'
CONTROL_SRC=BASE/'sources/control'
OUT=BASE/'results'
PY=Path(CONFIG.get('python',sys.executable))
CUDA_HOME=Path(CONFIG.get('cuda_home',os.environ.get('CUDA_HOME','/usr/local/cuda')))
CCCL=Path(CONFIG.get('cccl_include',CUDA_HOME/'include'))
CHECKPOINT=Path(CONFIG.get('checkpoint',BASE/'checkpoint'))
REFERENCE=Path(CONFIG.get('reference',BASE/'reference48'))
ARCH=CONFIG.get('arch','sm_80')
GPU=CONFIG.get('gpu_uuid',os.environ.get('CUDA_VISIBLE_DEVICES',''))
GPU_LABEL=CONFIG.get('gpu_label','selected GPU')
LOCK=Path(CONFIG.get('gpu_lock',BASE.parent/'precision_gpu.lock'))
CONTROL='7cb27b743abe75ab74adb41277d2276c0af60ce3'
NATIVE_SHA='3dd4f0bb8cb30e97b41a02a0e2a8712ee7adff80348d6a5fd3a7ccc44d18f766'
REVISION='dc4d348443bc740c68e2d77492492c11606384d5'

def gpu_environment():
    env=dict(os.environ)
    if GPU:env['CUDA_VISIBLE_DEVICES']=GPU
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_MODULE_LOADING='EAGER',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTORCH_CUDA_ALLOC_CONF',None)
    return env
