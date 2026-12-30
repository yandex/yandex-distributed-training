#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>

namespace yccl {

// 1-warp blocks so that we can potentially share the SM with register-hungry GEMMs.
constexpr size_t kThreads = 32;

constexpr size_t kPackAlignment = 16;

constexpr size_t kWarpSize = 32;

constexpr int kNumWarpsPerCTA = kThreads / kWarpSize;

// Suitable for a 16-byte load.
union BFloat16Pack {
    uint64_t u64_[2];
    __nv_bfloat16 bf16_[8];
};
static_assert(sizeof(BFloat16Pack) == kPackAlignment);

// 16-byte loads/stores are inspired by NCCL.
__device__ __forceinline__ BFloat16Pack LoadPack(const BFloat16Pack* ptr) {
    BFloat16Pack res;
    asm("ld.relaxed.sys.global.v2.b64 {%0, %1}, [%2];" : "=l"(res.u64_[0]), "=l"(res.u64_[1]) : "l"(ptr));
    return res;
}

__device__ __forceinline__ void StorePack(BFloat16Pack* ptr, BFloat16Pack val) {
    asm("st.relaxed.sys.global.v2.b64 [%0], {%1, %2};" :: "l"(ptr), "l"(val.u64_[0]), "l"(val.u64_[1]) : "memory");
}

}
