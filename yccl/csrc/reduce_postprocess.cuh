#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace yccl {

void RunReducePostprocessing(size_t chunk_bytes, const void* peer_shards, void* output_shard, int local_input_rank, size_t inter_size, cudaStream_t stream);

}
