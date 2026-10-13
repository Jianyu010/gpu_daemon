"""Archive/CLI checks for the executable published-results reproduction contract."""
import importlib.util,io,json,subprocess,sys,tarfile
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[3]
PATH=ROOT/'python/benchmarks/qwen35/precision/reproduce.py'
spec=importlib.util.spec_from_file_location('precision_reproduction',PATH)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

def test_cli_exposes_measurement_and_no_gpu_reproduction_modes():
    result=subprocess.run([sys.executable,str(PATH),'--help'],capture_output=True,text=True,check=True)
    assert 'from-evidence' in result.stdout and 'control' in result.stdout
    assert mod.REPO==ROOT

@pytest.mark.parametrize('name',['../../outside.json','/absolute.json'])
def test_report_archive_cannot_write_outside_selected_output(tmp_path,name):
    archive=tmp_path/'bad.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        info=tarfile.TarInfo(name);info.size=2;tar.addfile(info,io.BytesIO(b'{}'))
    with pytest.raises(ValueError,match='invalid report archive'):mod.extract_reports(archive,tmp_path/'out')

def test_checksum_failure_is_detected_before_any_reproduction_output(tmp_path):
    evidence=tmp_path/'evidence';evidence.mkdir()
    for name in ['reports.tar.gz','supplement_reports.tar.gz']:
        (evidence/name).write_bytes(b'wrong')
        (evidence/(name+'.sha256')).write_text('0'*64+'  '+name+'\n')
    args=type('Args',(),dict(work_dir=tmp_path/'out',evidence_dir=evidence))()
    with pytest.raises(ValueError,match='checksum'):mod.from_evidence(args)
    assert not args.work_dir.exists()


def test_prepare_preserves_virtual_environment_python_symlink(tmp_path,monkeypatch):
    import argparse
    executable=tmp_path/'venv/bin/python';executable.parent.mkdir(parents=True)
    executable.symlink_to(sys.executable)
    monkeypatch.setattr(mod.subprocess,'run',lambda *args,**kwargs:None)
    monkeypatch.setattr(mod,'command',lambda *args,**kwargs:None)
    a=argparse.Namespace(work_dir=tmp_path/'work',repo_root=ROOT,python=executable,
        checkpoint=tmp_path/'weights',reference_dir=tmp_path/'refs',cuda_home=tmp_path/'cuda',
        cccl_include=tmp_path/'cccl',arch='sm_80',gpu_uuid='GPU-test',gpu_label='test',gpu_lock=None,ld_preload=None)
    mod.prepare(a)
    config=json.loads((a.work_dir/'config.json').read_text())
    assert config['python']==str(executable.absolute())
    assert config['python']!=str(executable.resolve())
