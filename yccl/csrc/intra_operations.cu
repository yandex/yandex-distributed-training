#include "intra_operations.cuh"
#include "reduce_postprocess.cuh"
#include "kernel_helpers.h"
#include "safe_wrappers.h"

#include <ATen/cuda/CUDAContextLight.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace yccl {

size_t GetPacksPerChunk(size_t chunk_bytes) {
    // Should be checked elsewhere, but an additional assert doesn't hurt
    assert(chunk_bytes % sizeof(BFloat16Pack) == 0);
    return chunk_bytes / sizeof(BFloat16Pack);
}

size_t GetBlocksPerChunk(size_t packs_per_chunk) {
    return packs_per_chunk / kThreads + (packs_per_chunk % kThreads != 0);
}

__device__ __forceinline__ BFloat16Pack LoadPackByIndex(const void* pack_start, size_t pack_idx) {
    return LoadPack(reinterpret_cast<const BFloat16Pack*>(pack_start) + pack_idx);
}

__device__ __forceinline__ void StorePackByIndex(void* pack_start, size_t pack_idx, BFloat16Pack pack) {
    StorePack(reinterpret_cast<BFloat16Pack*>(pack_start) + pack_idx, pack);
}

template <size_t intra_size>
__global__ void __launch_bounds__(kThreads)
RunIntraReduceKernel(
    void* data_buffer, void* output_buffer,
    std::array<void*, kMaxIntraPeers> intra_peer_buffers,
    size_t base_offset, size_t inter_delta, size_t packs_per_chunk
) {
    std::array<BFloat16Pack, intra_size> packs;
    // Intentionally perform the intra-reduction using float32 precsion.
    std::array<float, 8>                 acc{};

    const size_t chunk_idx_in_pack = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t inter_idx         = blockIdx.y;

    if (chunk_idx_in_pack >= packs_per_chunk) {
        return;
    }

    const size_t inp_pack_idx = base_offset + inter_idx * inter_delta     + chunk_idx_in_pack;
    const size_t out_pack_idx =               inter_idx * inter_delta     + chunk_idx_in_pack;

    packs[0] = LoadPackByIndex(data_buffer, inp_pack_idx);
    #pragma unroll
    for (size_t ii = 1; ii < intra_size; ++ii) {
        packs[ii] = LoadPackByIndex(intra_peer_buffers[ii - 1], inp_pack_idx);
    }
    #pragma unroll
    for (size_t ii = 0; ii < intra_size; ++ii) {
        #pragma unroll
        for (size_t jj = 0; jj < 8; ++jj) {
            acc[jj] += __bfloat162float(packs[ii].bf16_[jj]);
        }
    }
    #pragma unroll
    for (size_t ii = 0; ii < 8; ++ii) {
        packs[0].bf16_[ii] = __float2bfloat16(acc[ii]);
    }
    StorePackByIndex(output_buffer, out_pack_idx, packs[0]);
}

void RunIntraFanoutUnsafe(
    size_t chunk_bytes, const BufferDescriptor& output,
    size_t begin_idx, size_t end_idx, int intra_size, int intra_rank
) {
    // The caller is responsible for intra-node synchronization.
    assert(intra_size > 0 && intra_size <= kMaxIntraPeers && (intra_size & (intra_size - 1)) == 0);
    assert(begin_idx < end_idx);

    // Each output row holds one chunk per intra-node rank. Copy our column of the ready rows.
    const size_t row_stride = chunk_bytes * intra_size;
    const size_t first_chunk = begin_idx * row_stride + intra_rank * chunk_bytes;
    const size_t rows = end_idx - begin_idx;
    const auto* src = static_cast<const uint8_t*>(output.registered_output_.Data()) + first_chunk;
    const auto stream = output.intra_copy_stream_;
    const size_t max_pitch = at::cuda::getCurrentDeviceProperties()->memPitch;

    auto copy_rows_to = [&](void* base) {
        auto* dst = static_cast<uint8_t*>(base) + first_chunk;
        if (row_stride <= max_pitch) {
            CUDA_OR_DIE(cudaMemcpy2DAsync(dst, row_stride, src, row_stride, chunk_bytes, rows,
                                          cudaMemcpyDeviceToDevice, stream));
        } else {
            for (size_t row = 0; row < rows; ++row) {
                CUDA_OR_DIE(cudaMemcpyAsync(dst + row * row_stride, src + row * row_stride,
                                            chunk_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        }
    };

    if (const auto& mc = output.intra_multicast_output_) {
        if (!mc->HasPeerPrefix()) {
            copy_rows_to(mc->Data());
        } else if (row_stride <= max_pitch) {
            const size_t pitch = rows == 1 ? chunk_bytes : row_stride;
            mc->CopyWithPeerPrefix(src, first_chunk, chunk_bytes, pitch, rows, stream);
        } else {
            // Keep the peer prefix even when CUDA cannot represent the full row stride.
            const size_t pitch = std::min(chunk_bytes, max_pitch);
            for (size_t row = 0; row < rows; ++row) {
                for (size_t col = 0; col < chunk_bytes;) {
                    const size_t delta = row * row_stride + col;
                    const size_t offset = first_chunk + delta;
                    const size_t width = std::min(chunk_bytes - col, pitch - offset % pitch);
                    mc->CopyWithPeerPrefix(src + delta, offset, width, pitch, 1, stream);
                    col += width;
                }
            }
        }
        return;
    }

    // Visit peers in ring order. The peer buffer array omits our own rank.
    const auto& peers = output.intra_peer_outputs_.AsPtrArray();
    for (int step = 1; step < intra_size; ++step) {
        const int peer_rank = (intra_rank + step) % intra_size;
        copy_rows_to(peers[peer_rank < intra_rank ? peer_rank : peer_rank - 1]);
    }
}

void RunWaitSeqNum(
    uint64_t* intra_seq_num_host, uint64_t* intra_seq_num,
    std::array<uint64_t*, kMaxIntraPeers> intra_peer_seq_nums,
    int intra_size,
    cudaStream_t stream
) {
    ++(*intra_seq_num_host);
    CUstreamBatchMemOpParams mem_op_params[kMaxIntraPeers];
    mem_op_params[0] = CUstreamBatchMemOpParams{
        .writeValue = {
            .operation = CU_STREAM_MEM_OP_WRITE_VALUE_64,
            .address = reinterpret_cast<CUdeviceptr>(intra_seq_num),
            .value64 = *intra_seq_num_host,
            .flags = CU_STREAM_WRITE_VALUE_DEFAULT
        }
    };

    const size_t peer_count = intra_size - 1;
    for (size_t peer_idx = 0; peer_idx < peer_count; ++peer_idx) {
        mem_op_params[peer_idx + 1] = CUstreamBatchMemOpParams{
            .waitValue = {
                .operation = CU_STREAM_MEM_OP_WAIT_VALUE_64,
                .address = reinterpret_cast<CUdeviceptr>(intra_peer_seq_nums[peer_idx]),
                .value64 = *intra_seq_num_host,
                .flags = CU_STREAM_WAIT_VALUE_GEQ
            }
        };        
    }

    CUDA_DRIVER_OR_DIE(cuStreamBatchMemOp(stream, intra_size, mem_op_params, 0));
}


__global__ void __launch_bounds__(kThreads) IntraReducePostprocessKernel(
    size_t packs_per_chunk,
    const void* inp_buffer,
    void* out_buffer,
    size_t intra_size,
    size_t inter_size
) {
    const size_t pack_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ( pack_idx >= packs_per_chunk) {
        return;
    }
    for (size_t inter_idx = 0; inter_idx < inter_size; ++inter_idx) {
        const size_t input_pack_offset = inter_idx * packs_per_chunk * intra_size;

        const auto* inp = reinterpret_cast<const BFloat16Pack*>(inp_buffer) + pack_idx + input_pack_offset;
        BFloat16Pack pack;
        float acc[8]{};

        for (int ii = 0; ii < intra_size; ++ii) {
            pack = LoadPack(inp);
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
        StorePack(reinterpret_cast<BFloat16Pack*>(out_buffer) + input_pack_offset + pack_idx, pack);
    }
}


void RunLowContentionIntraReduce(
    size_t chunk_bytes,
    const void* data_buffer, void* output_buffer, void* tmp_buffer,
    uint64_t* intra_seq_num_host, uint64_t* intra_seq_num,
    std::array<void*, kMaxIntraPeers> intra_peer_buffers,
    std::array<uint64_t*, kMaxIntraPeers> intra_peer_seq_nums,
    int inter_size, int intra_size, int intra_rank,
    cudaStream_t stream
) {
    const size_t src_offset = intra_rank * chunk_bytes;
    {
        const size_t dst_offset = intra_rank * chunk_bytes;
        CUDA_OR_DIE(
            cudaMemcpy2DAsync(
                reinterpret_cast<uint8_t*>(tmp_buffer) + dst_offset,
                chunk_bytes * intra_size,
                reinterpret_cast<const uint8_t*>(data_buffer) + src_offset,
                chunk_bytes * intra_size,
                chunk_bytes,
                inter_size,
                cudaMemcpyDeviceToDevice,
                stream
            )
        );
    }

    RunWaitSeqNum(intra_seq_num_host, intra_seq_num, intra_peer_seq_nums, intra_size, stream);

    // Step 1: allgather into tmp_buffer
    for (int ii = (intra_rank + 1) % intra_size; ii != intra_rank; ii = (ii + 1) % intra_size) {
        const void* src_buffer;
        if (ii < intra_rank) {
            src_buffer = intra_peer_buffers[ii];
        } else /*ii > intra_rank*/ {
            src_buffer = intra_peer_buffers[ii - 1];
        }

        const size_t dst_offset = ii * chunk_bytes;
        CUDA_OR_DIE(
            cudaMemcpy2DAsync(
                reinterpret_cast<uint8_t*>(tmp_buffer) + dst_offset,
                chunk_bytes * intra_size,
                reinterpret_cast<const uint8_t*>(src_buffer) + src_offset,
                chunk_bytes * intra_size,
                chunk_bytes,
                inter_size,
                cudaMemcpyDeviceToDevice,
                stream
            )
        );
    }

    // Step 2: Reduce tmp_buffer -> output_buffer
    {
        const size_t packs_per_chunk = chunk_bytes / sizeof(BFloat16Pack);
        const size_t n_blocks = packs_per_chunk / kThreads + (packs_per_chunk % kThreads == 0 ? 0 : 1);
        IntraReducePostprocessKernel<<<
            n_blocks,
            kThreads,
            0,
            stream
        >>>(packs_per_chunk, tmp_buffer, output_buffer, intra_size, inter_size);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    RunWaitSeqNum(intra_seq_num_host, intra_seq_num, intra_peer_seq_nums, intra_size, stream);
}


void RunIntraReduce(
    size_t chunk_bytes, void* data_buffer, void* output_buffer,
    uint64_t* intra_seq_num_host, uint64_t* intra_seq_num,
    std::array<void*, kMaxIntraPeers> intra_peer_buffers,
    std::array<uint64_t*, kMaxIntraPeers> intra_peer_seq_nums,
    int inter_size, int intra_size, int intra_rank,
    cudaStream_t stream
) {
    // Wait until our intra-peers are ready.
    // We want to relate any reads from the peer buffers in `RunIntraReduceKernel` with the "correct" writes via causality order
    // Roughly, we do this via the following sequence:
    //   * the peer's write to its buffer happens in a separate kernel scheduled before this `WaitNextSeqNum`
    //   * this implies that the peer's write to the sequence number happens after its write to the peer buffer
    //   * reading the expected (or greater) sequence number from a peer establishes a release/acquire pattern
    //     with the peer's write to its sequence number
    //   * any reads from the peer buffer are related to the expected sequence number read via program order
    // See https://docs.nvidia.com/cuda/parallel-thread-execution/#memory-consistency-model for more details
    RunWaitSeqNum(intra_seq_num_host, intra_seq_num, intra_peer_seq_nums, intra_size, stream);

    const size_t packs_per_chunk  = GetPacksPerChunk(chunk_bytes);
    const size_t blocks_per_chunk = GetBlocksPerChunk(packs_per_chunk);
    const size_t base_offset      = intra_rank * packs_per_chunk;
    const size_t inter_delta      = intra_size * packs_per_chunk;
    dim3 grid(blocks_per_chunk, inter_size);
    // This is properly checked elsewhere.
    assert(intra_size > 0 && intra_size <= kMaxIntraPeers && (intra_size & (intra_size - 1)) == 0);
    switch (intra_size) {
    case 1:
        RunIntraReduceKernel<1><<<grid, kThreads, 0, stream>>>(
            data_buffer, output_buffer, intra_peer_buffers, base_offset, inter_delta, packs_per_chunk
        );
        break;
    case 2:
        RunIntraReduceKernel<2><<<grid, kThreads, 0, stream>>>(
            data_buffer, output_buffer, intra_peer_buffers, base_offset, inter_delta, packs_per_chunk
        );
        break;
    case 4:
        RunIntraReduceKernel<4><<<grid, kThreads, 0, stream>>>(
            data_buffer, output_buffer, intra_peer_buffers, base_offset, inter_delta, packs_per_chunk
        );
        break;
    case 8:
        RunIntraReduceKernel<8><<<grid, kThreads, 0, stream>>>(
            data_buffer, output_buffer, intra_peer_buffers, base_offset, inter_delta, packs_per_chunk
        );
        break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // All peers must finish reading this input before the caller can reuse it.
    RunWaitSeqNum(intra_seq_num_host, intra_seq_num, intra_peer_seq_nums, intra_size, stream);
}

}
