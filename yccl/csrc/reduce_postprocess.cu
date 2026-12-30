#include "reduce_postprocess.cuh"

#include "kernel_helpers.h"

#include <c10/cuda/CUDAException.h>

namespace yccl {

__global__ void RunReducePostprocessingImpl(size_t packs_per_chunk, const void* inp_buffer, void* out_buffer, int local_input_rank, size_t inter_size) {
    const size_t pack_idx = blockIdx.x * kThreads + threadIdx.x;
    if (pack_idx >= packs_per_chunk) {
        return;
    }

    const auto* inp = reinterpret_cast<const BFloat16Pack*>(inp_buffer) + pack_idx;
    BFloat16Pack pack;
    float acc[8]{};

    for (int ii = 0; ii < inter_size; ++ii) {
        const auto* src = ii == local_input_rank
            ? static_cast<const BFloat16Pack*>(out_buffer) + pack_idx : inp;
        pack = LoadPack(src);
        #pragma unroll
        for (size_t jj = 0; jj < 8; ++jj) {
            acc[jj] += __bfloat162float(pack.bf16_[jj]);
        }
        inp += packs_per_chunk;
    }
    #pragma unroll
    for (int ii = 0; ii < 8; ++ii) {
        pack.bf16_[ii] = __float2bfloat16(acc[ii]);
    }
    StorePack(reinterpret_cast<BFloat16Pack*>(out_buffer) + pack_idx, pack);
}

void RunReducePostprocessing(size_t chunk_bytes, const void* peer_shards, void* output_shard, int local_input_rank, size_t inter_size, cudaStream_t stream) {
    const size_t packs_per_chunk = chunk_bytes / sizeof(BFloat16Pack);
    const size_t n_blocks = packs_per_chunk / kThreads + (packs_per_chunk % kThreads == 0 ? 0 : 1);
    RunReducePostprocessingImpl<<<n_blocks, kThreads, 0, stream>>>(
        packs_per_chunk, peer_shards, output_shard, local_input_rank, inter_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}
