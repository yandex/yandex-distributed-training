#pragma once

#include "buffer_descriptor.h"
#include "schema.h"

#include <cuda_runtime.h>

#include <functional>

namespace yccl {

class LightHandle;

void RunInterAllToAll(
    size_t chunk_bytes, size_t input_buffer_offset,
    size_t input_buffer_stride, size_t output_chunk_stride,
    bool use_full_rank_for_output,
    size_t num_stages_hint,
    LightHandle* handle, const MemoryRegion& input_buffer, BufferDescriptor* buf_desc, AllToAllType type,
    std::function<void()> on_stage_finished,
    std::function<void(size_t, size_t)> on_chunks_ready,
    cudaStream_t stream
);

void RunMuonAllToAll(
    LightHandle* handle,
    const MemoryRegion& input_buffer,
    BufferDescriptor* buf_desc,
    Schema schema,
    cudaStream_t stream
);

}
