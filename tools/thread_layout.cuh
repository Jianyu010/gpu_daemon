#ifndef TAPID_TOOLS_THREAD_LAYOUT_CUH
#define TAPID_TOOLS_THREAD_LAYOUT_CUH

#include <cstdint>

struct ThreadLayout {
    uint32_t linear_id;
    uint32_t stride;
};

#endif
