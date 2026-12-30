#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>

constexpr unsigned FINAL_MASK = 0xffffffff;
constexpr auto FLOAT_INF = std::numeric_limits<float>::infinity();
constexpr size_t WARP_SIZE = 32;

// For kernels performing block reductions, we want *all* threads of each warp to call WarpReduce()
// (probably with a dummy identity value). Otherwise we risk fetching an undefined value.
inline size_t AlignToWarpSize(size_t value) {
    if (value % WARP_SIZE != 0) {
        value += WARP_SIZE - value % WARP_SIZE;
    }
    return value;
}

template <typename T, unsigned MaskSize, typename TReducer>
__device__ __forceinline__ T WarpReduce(T value, TReducer reducer) {
    assert(FINAL_MASK == __activemask());
#pragma unroll
    for (unsigned mask = MaskSize; mask > 0; mask >>= 1) {
        value = reducer(__shfl_xor_sync(FINAL_MASK, value, mask), value);
    }
    return value;
}

// If you can determine the number of threads in the block at compile time, set NumElements to this number
// to enable (potentially) slightly more efficient processing.
// If you just want the reduce to work for an arbitrary number of threads, set it to zero.
template <typename T, size_t NumElements, typename TReducer>
__device__ __forceinline__ T BlockReduce(T value, TReducer reducer, float identity) {
    if (NumElements == 8) {
        return WarpReduce<T, 4, TReducer>(value, reducer);
    }
    if (NumElements == 16) {
        return WarpReduce<T, 8, TReducer>(value, reducer);
    }
    if (NumElements == 32) {
        return WarpReduce<T, 16, TReducer>(value, reducer);
    }
    if (WARP_SIZE == 64 && NumElements == 64) {
        return WarpReduce<T, WARP_SIZE / 2, TReducer>(value, reducer);
    }
    __shared__ T firstLaneVals[WARP_SIZE];

    const auto laneId = threadIdx.x % WARP_SIZE;
    const auto warpId = threadIdx.x / WARP_SIZE;

    const auto firstLaneVal = WarpReduce<T, WARP_SIZE / 2, TReducer>(value, reducer);

    if (laneId == 0) {
        firstLaneVals[warpId] = firstLaneVal;
    }
    __syncthreads();

    if (NumElements == 64) {
        return reducer(firstLaneVals[0], firstLaneVals[1]);
    }
    if (NumElements == 96 && WARP_SIZE == 32) {
        return reducer(reducer(firstLaneVals[0], firstLaneVals[1]), firstLaneVals[2]);
    }
    if (NumElements == 128 && WARP_SIZE == 32) {
        return reducer(reducer(firstLaneVals[0], firstLaneVals[1]), reducer(firstLaneVals[2], firstLaneVals[3]));
    }
    if (WARP_SIZE == 64 && (NumElements == 96 || NumElements == 128)) {
        return reducer(firstLaneVals[0], firstLaneVals[1]);
    }
    const auto warpCount = blockDim.x / WARP_SIZE;
    const auto warpVal = laneId < warpCount ? firstLaneVals[laneId] : identity;
    const auto finalVal = WarpReduce<T, WARP_SIZE / 2, TReducer>(warpVal, reducer);

    // `firstLaneVals` is shared across all calls to `BlockReduce()` in a single kernel.
    //
    // For kernels with multiple calls to `BlockReduce()`, we need to sync the threads here to ensure the warps
    // from the later calls don't stomp over the shared memory of the warps from the earlier calls.
    //
    // For kernels with a single call to `BlockReduce()`, we technically don't need to sync the threads,
    // but we do it anyway to avoid subtle race conditions if another `BlockReduce()` call is added later.
    __syncthreads();

    return finalVal;
}

template <typename T, size_t NumElements = 0>
__device__ __forceinline__ float BlockReduceSum(T value) {
    auto functor = [](T a, T b) { return a + b; };
    return BlockReduce<T, NumElements>(value, functor, 0.0f);
}

template <typename T, size_t NumElements = 0>
__device__ __forceinline__ float BlockReduceMax(T value) {
    auto functor = [](T a, T b) { return std::max(a, b); };
    return BlockReduce<T, NumElements>(value, functor, -FLOAT_INF);
}
