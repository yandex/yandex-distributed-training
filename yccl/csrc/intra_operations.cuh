#pragma once

#include "buffer_descriptor.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace yccl {
    void RunIntraFanoutUnsafe(
        size_t chunk_bytes, const BufferDescriptor& output,
        size_t begin_idx, size_t end_idx, int intra_size, int intra_rank
    );

    void RunWaitSeqNum(
        uint64_t* intra_seq_num_host, uint64_t* intra_seq_num,
        std::array<uint64_t*, kMaxIntraPeers> intra_peer_seq_nums,
        int intra_size,
        cudaStream_t stream
    );

    void RunIntraReduce(
        size_t chunk_bytes, void* data_buffer, void* output_buffer,
        uint64_t* intra_seq_num_host, uint64_t* intra_seq_num,
        std::array<void*, kMaxIntraPeers> intra_peer_buffers,
        std::array<uint64_t*, kMaxIntraPeers> intra_peer_seq_nums,
        int inter_size, int intra_size, int intra_rank,
        cudaStream_t stream
    );

    void RunLowContentionIntraReduce(
        size_t chunk_bytes,
        const void* data_buffer, void* output_buffer, void* tmp_buffer,
        uint64_t* intra_seq_num_host, uint64_t* intra_seq_num,
        std::array<void*, kMaxIntraPeers> intra_peer_buffers,
        std::array<uint64_t*, kMaxIntraPeers> intra_peer_seq_nums,
        int inter_size, int intra_size, int intra_rank,
        cudaStream_t stream
    );
}
