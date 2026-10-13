#!/usr/bin/env bash
# Run the trusted base branch's source-contract lints against a PR snapshot.
set -euo pipefail

# Never let source-tree Python modules participate in the trusted parser's
# startup/import path, even if a caller supplied PYTHONPATH.
unset PYTHONPATH
export PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <checked-out-pr-root>" >&2
  exit 2
fi

TARGET=$(cd "$1" && pwd)
TRUSTED_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TRUSTED_CONTRACTS="$TRUSTED_ROOT/tests/ut/source_contracts"
SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/tapid-architecture-lint.XXXXXX")
trap 'rm -rf "$SCRATCH"' EXIT

# Copy tracked regular files only. This ignores PR-controlled .gitattributes
# export-ignore rules and refuses symlinks, so hostile paths cannot redirect
# extraction outside the temporary inspection tree.
python3 - "$TARGET" "$SCRATCH" <<'PY'
import os
import subprocess
import sys

source_root, destination_root = (os.path.realpath(path) for path in sys.argv[1:])
tracked = subprocess.check_output(
    ["git", "-C", source_root, "ls-files", "-z"]
).split(b"\0")
for raw_path in tracked:
    if not raw_path:
        continue
    relative = os.fsdecode(raw_path)
    source = os.path.join(source_root, relative)
    parts = relative.split(os.sep)
    current = source_root
    if any(os.path.islink(current := os.path.join(current, part)) for part in parts):
        continue
    if not os.path.isfile(source):
        continue
    destination = os.path.join(destination_root, relative)
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    with open(source, "rb") as src, open(destination, "wb") as dst:
        dst.write(src.read())
PY
# Replace the lint implementation with the trusted version checked out from
# the PR's base branch. The PR contributes only source to inspect; it cannot
# change the tests used to inspect it.
rm -rf "$SCRATCH/tests/ut/source_contracts"
mkdir -p "$SCRATCH/tests/ut/source_contracts"
cp -a "$TRUSTED_CONTRACTS/." "$SCRATCH/tests/ut/source_contracts/"

cd "$SCRATCH"
for contract in tests/ut/source_contracts/*.sh; do
  case "$contract" in
    tests/ut/source_contracts/sdk_boundary_lint.sh)
      bash "$contract" \
        --extra-dropin-dir models/sop/qwen3_6_27b_dense \
        --extra-dropin-dir models/workerop/qwen3_6_27b_dense
      ;;
    *) bash "$contract" ;;
  esac
done
