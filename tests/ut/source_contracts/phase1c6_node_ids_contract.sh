#!/usr/bin/env bash
set -euo pipefail

root="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd))"
core="$root/include/core/shared/buffer_types.cuh"
builtin="$root/models/sop/common/builtin_sops.cu"
fixture="$root/tests/st/core/sop_test_ids.cuh"

fail() {
    echo "phase1c6_node_ids_contract: FAIL: $*" >&2
    exit 1
}

test ! -e "$root/include/kernels/node_ids.cuh" ||
    fail "shared production node-id vocabulary still exists"

grep -qE 'enum class BlockClass[[:space:]]*:[[:space:]]*uint16_t[[:space:]]*\{[[:space:]]*\};' "$core" ||
    fail "core BlockClass is not opaque"
grep -q 'inline constexpr BlockClass Legacy{0}' "$builtin" ||
    fail "builtin registrar does not locally name node id 0"
grep -q 'inline constexpr BlockClass TestA{1}' "$builtin" ||
    fail "builtin registrar does not locally name node id 1"
grep -q 'inline constexpr BlockClass TestB{2}' "$builtin" ||
    fail "builtin registrar does not locally name node id 2"
grep -q 'namespace sop_test_node' "$fixture" ||
    fail "test fixture has no private node-id namespace"
grep -q 'inline constexpr BlockClass Legacy{0}' "$fixture" ||
    fail "test fixture does not preserve node id 0"
grep -q 'inline constexpr BlockClass TestA{1}' "$fixture" ||
    fail "test fixture does not preserve node id 1"
grep -q 'inline constexpr BlockClass TestB{2}' "$fixture" ||
    fail "test fixture does not preserve node id 2"

if grep -R -nE 'common_node|kernels/node_ids\.cuh' \
        "$root/include" "$root/src" "$root/tests" "$root/models" "$root/docs/examples" "$root/scripts" \
        --exclude=phase1c6_node_ids_contract.sh >/dev/null; then
    fail "shared node-id vocabulary still has active references"
fi

# RED-injection: a developer TU that tries to revive kernels/node_ids.cuh must
# be rejected by the same SDK boundary gate used for model-side drop-ins.
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
printf '#include "kernels/node_ids.cuh"\n' > "$tmp/bad_node_ids.cu"
if (cd "$root" && bash tests/ut/source_contracts/sdk_boundary_lint.sh --extra-dropin-dir "$tmp") >/dev/null 2>&1; then
    fail "SDK lint accepted the removed shared node-id vocabulary"
fi

echo "phase1c6_node_ids_contract: OK"
