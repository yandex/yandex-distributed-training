#pragma once

#include <cuda.h>
#include <cstddef>
#include <memory>

namespace yccl {

struct MemoryRegion;
class IFrontendComm;
template<typename T> class NvlinkPeerBuffers;

// A shared multicast address backed by the local ranks' existing output allocations.
class MulticastBuffer {
public:
    struct Config {
        size_t local_granularity;
        bool any_group_enabled;
        bool use_peer_prefix;
    };

    // Validate all ranks before exchanging peer buffers. Create uses those peers to map the prefix.
    static Config Validate(IFrontendComm& intra_comm, IFrontendComm& world_comm, const MemoryRegion& region);
    static std::unique_ptr<MulticastBuffer> Create(IFrontendComm& intra_comm, IFrontendComm& world_comm,
                                                   const MemoryRegion& region, const NvlinkPeerBuffers<void>& peers,
                                                   Config config);
    ~MulticastBuffer();
    MulticastBuffer(const MulticastBuffer&) = delete;
    MulticastBuffer& operator=(const MulticastBuffer&) = delete;

    bool HasPeerPrefix() const { return peer_mapped_; }
    void CopyWithPeerPrefix(const void* src, size_t offset, size_t width, size_t pitch,
                            size_t rows, CUstream stream) const;

    void* Data() const { return reinterpret_cast<void*>(data_); }

private:
    MulticastBuffer() = default;

    CUmemGenericAllocationHandle handle_{};
    CUdeviceptr data_{};
    size_t size_{};
    CUdevice device_{};
    size_t prefix_ = 0;
    bool peer_mapped_ = false;
    bool bound_ = false;
};

}  // namespace yccl
