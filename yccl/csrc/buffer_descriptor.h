#pragma once

#include "allocator.h"
#include "multicast_buffer.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <memory>
#include <utility>
#include <vector>

namespace yccl {

using Timestamp = std::chrono::time_point<std::chrono::system_clock>;
using TimeSpan = std::pair<Timestamp, Timestamp>;

enum class AllToAllType {
    kAllGather,
    kReduceScatter,
    kMuon,
};

struct BufferInterProfilingData {
    AllToAllType all_to_all_type_{};
    size_t chunk_bytes_{};
    size_t inter_size_{};
    uint64_t input_addr_{};
    uint64_t output_addr_{};

    // The start and the end of the full inter-all-to-all communication.
    TimeSpan all_to_all_;
    TimeSpan all_to_all_wait_;
    TimeSpan all_to_all_send_;

    size_t last_peer_to_wait_;

    // All of these vectors contains the start and the end of a particular
    // stage of the inter-all-to-all communication for each inter-peer.
    std::vector<TimeSpan> recv_;
    std::vector<TimeSpan> signal_peer_;
    std::vector<TimeSpan> send_;

    uint64_t iteration_;
    std::vector<uint64_t> send_iteration_;
    std::vector<uint64_t> recv_iteration_;
};

struct BufferInterAuxData {
    BufferInterProfilingData profiling_data_;

    // The IB completions for all events occuring during the inter-all-to-all.
    std::vector<ibv_wc> completions_;

    // For each inter-peer, whether we have initiated a corresponding send.
    std::vector<bool> sent_to_peer_;
};

struct BufferDescriptor {
    explicit BufferDescriptor(MemoryRegion output) : registered_output_(output) {}

    // User memory is owned and registered by Allocator. The descriptor only
    // stores the output region and communication-specific auxiliary state.
    MemoryRegion registered_output_;

    // intra_seq_num_ value should be kept in sync with intra_seq_num_host_
    // i.e.
    //  - the only possible change should be an overwrite with intra_seq_num_host_
    //  - every time intra_seq_num_host_ changes there should be an intra_seq_num_ overwrite
    uint64_t intra_seq_num_host_{};
    std::unique_ptr<GpuBuffer> intra_seq_num_{};
    std::unique_ptr<CpuIbBuffer> inter_seq_num_recv_{};
    std::unique_ptr<CpuIbBuffer> inter_seq_num_local_{};

    // The intra-arrays don't include ourselves as a peer
    // (i.e., they have exactly `intra_size - 1` valid pointers).
    NvlinkPeerBuffers<void> intra_peer_outputs_{};
    NvlinkPeerBuffers<uint64_t> intra_peer_seq_nums_{};
    std::unique_ptr<MulticastBuffer> intra_multicast_output_;

    // The inter-arrays have a dummy buffer at the position corresponding to ourselves
    // (i.e., they have `inter_size` elements, but the buffer at position `inter_rank` is never used).
    std::vector<IbPeerMemoryRegion> inter_peer_outputs_{};
    std::vector<IbPeerMemoryRegion> inter_peer_seq_nums_{};

    BufferInterAuxData aux_data_{};

    cudaStream_t intra_copy_stream_{};
    cudaEvent_t intra_copy_event_{};
};

}
