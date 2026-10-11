from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[3]


def test_pr_cannot_add_or_replace_executable_contracts(tmp_path):
    trusted = tmp_path / "trusted"
    target = tmp_path / "fork"
    marker = tmp_path / "untrusted-executed"
    script = trusted / "scripts/ci/run_architecture_lints.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/ci/run_architecture_lints.sh", script)
    contracts = trusted / "tests/ut/source_contracts"
    contracts.mkdir(parents=True)
    (contracts / "trusted.sh").write_text('test "$(cat source.txt)" = fork-source\n')
    fork_contracts = target / "tests/ut/source_contracts"
    fork_contracts.mkdir(parents=True)
    payload = f'touch "{marker}"\n'
    (fork_contracts / "trusted.sh").write_text(payload)
    (fork_contracts / "injected.sh").write_text(payload)
    (target / "source.txt").write_text("fork-source")
    subprocess.run(["git", "init", "-q", str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "add", "."], check=True)
    result = subprocess.run(["bash", str(script), str(target)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert not marker.exists(), "An untrusted fork script was executed"
