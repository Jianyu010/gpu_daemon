#include "core/shared/ep_replica.cuh"
#include <cassert>
#include <cstdio>

int main() {
    uint32_t d = 99;
    assert(!tapid::ep::SelectReplica(0, 0, 0, 7, 0, &d));
    assert(tapid::ep::SelectReplica(1u << 7, 15, 2, 7, 0, &d) && d == 7);
    unsigned counts[8] = {};
    for (unsigned row = 0; row < 8192; ++row) {
        uint32_t again;
        assert(tapid::ep::SelectReplica(0xff, row, row % 8, 123, 0, &d));
        assert(tapid::ep::SelectReplica(0xff, row, row % 8, 123, 0, &again));
        assert(d == again && d < 8);
        ++counts[d];
    }
    for (unsigned i = 0; i < 8; ++i) {
        assert(counts[i] > 850 && counts[i] < 1200);
        std::printf("owner %u: %u rows\n", i, counts[i]);
    }
    std::puts("PASS: deterministic single owner, high-id helper, all eight ranks");
}
