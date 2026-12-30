#pragma once

#include <cuda.h>
#include <infiniband/verbs.h>
#include <sys/types.h>

#include <array>
#include <memory>
#include <vector>
#include <utility>

namespace yccl {

class IFrontendComm;

constexpr static size_t kMaxIntraPeers = 8;
inline constexpr CUmemAllocationHandleType kShareableHandleType = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

// Metadata exchanged between processes. Only the exporting process owns fd.
struct ShareableGpuHandle {
    pid_t pid{};
    int fd = -1;

    CUresult Export(CUmemGenericAllocationHandle handle);
    CUresult Import(CUmemGenericAllocationHandle* handle) const;
};

// Round up to an alignment.
size_t AlignTo(size_t size, size_t alignment);

// Leave prefix bytes reserved before the mapping, preserving the requested alignment.
CUresult ReserveAndMapGpuMemory(CUdeviceptr* address, CUmemGenericAllocationHandle handle,
                                size_t size, size_t alignment, CUdevice device, size_t prefix = 0);

class BufferView {
public:
    void* Data() const {
        return data_;
    }

    size_t Size() const {
        return size_;
    }

protected:
    void* data_;
    size_t size_;
};


class CpuBuffer : public BufferView {
public:
    explicit CpuBuffer(size_t size);

    ~CpuBuffer();
    CpuBuffer(CpuBuffer&&);
    CpuBuffer& operator=(CpuBuffer&&);
    CpuBuffer(const CpuBuffer&) = delete;
    CpuBuffer& operator=(const CpuBuffer&) = delete;
private:
    void Clear();
};

class NvlinkPeerBuffer {
public:
    struct PeerBufferHandle {
        ShareableGpuHandle allocation;
        size_t size;
        size_t view_offset;
        size_t view_size;
    };

    NvlinkPeerBuffer(const PeerBufferHandle& handle, int device);
    ~NvlinkPeerBuffer();
    NvlinkPeerBuffer(NvlinkPeerBuffer&&);
    NvlinkPeerBuffer& operator=(NvlinkPeerBuffer&&);
    NvlinkPeerBuffer(const NvlinkPeerBuffer&) = delete;
    NvlinkPeerBuffer& operator=(const NvlinkPeerBuffer&) = delete;

    CUresult MapAlias(CUdeviceptr address, CUdevice device) const;
    CUdeviceptr Data() const;
    size_t Size() const;
    size_t AllocationSize() const { return size_; }

private:
    void Clear();

    CUdeviceptr data_{};
    CUmemGenericAllocationHandle handle_{};
    size_t size_{};
    size_t view_offset_{};
    size_t view_size_{};
};

template<typename T>
class NvlinkPeerBuffers {
public:
    NvlinkPeerBuffers() = default;
    NvlinkPeerBuffers(std::vector<NvlinkPeerBuffer>&& buffers, size_t check_alignment);

    const NvlinkPeerBuffer& First() const { return storage_.front(); }
    const std::array<T*, kMaxIntraPeers>& AsPtrArray() const;

private:
    std::vector<NvlinkPeerBuffer> storage_;
    std::array<T*, kMaxIntraPeers> ptr_array_ = {};
};


// CUDA VMM allocation. RegisteredAllocation combines it with an IB MR.
class GpuBuffer : public BufferView {
public:
    explicit GpuBuffer(size_t size);

    ~GpuBuffer();
    GpuBuffer(GpuBuffer&&);
    GpuBuffer& operator=(GpuBuffer&&);
    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;

    void Suspend();
    void Resume();

    template<typename T>
    NvlinkPeerBuffers<T> ExchangeNvlinkBuffers(
        IFrontendComm& comm,
        size_t check_alignment,
        size_t view_offset,
        size_t view_size
    ) const;

private:
    friend class MulticastBuffer;
    void Clear();

    bool suspended_;
    int device_;
    CUmemAllocationProp prop_;
    CUmemGenericAllocationHandle handle_;

};

template <typename Buffer>
concept Suspendable = requires(Buffer& buffer) {
    buffer.Suspend();
    buffer.Resume();
};


template<typename Buffer>
class IbBuffer {
public:
    IbBuffer(ibv_pd* pd, Buffer&& buffer);
    ~IbBuffer();
    IbBuffer(const IbBuffer&) = delete;
    IbBuffer& operator=(const IbBuffer&) = delete;

    const ibv_mr& Mr() const;

    const Buffer& GetBuffer() const;

    void Resume() requires Suspendable<Buffer>;

    void Suspend() requires Suspendable<Buffer>;

private:
    void RegMr();

    void DeregMr();

    ibv_pd* pd_;
    ibv_mr* mr_ = nullptr;
    Buffer buffer_;
};

using GpuIbBuffer = IbBuffer<GpuBuffer>;
using CpuIbBuffer = IbBuffer<CpuBuffer>;


struct IbPeerMemoryRegion {
    uint64_t addr{};
    uint32_t rkey{};
    size_t size{};
};


std::unique_ptr<GpuIbBuffer> AllocateGpuIbBuffer(ibv_pd* pd, size_t size);
std::unique_ptr<CpuIbBuffer> AllocateCpuIbBuffer(ibv_pd* pd, size_t size);

std::unique_ptr<GpuBuffer> AllocateZeroGpuBuffer(size_t size);

}
