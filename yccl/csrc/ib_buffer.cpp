#include "ib_buffer.h"


#include "frontend/frontend_comm.h"
#include "safe_wrappers.h"

#include <c10/util/Exception.h>
#include <c10/util/Logging.h>
#include <c10/util/ScopeExit.h>

#include <cstdlib>
#include <cstring>
#include <limits>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace yccl;

size_t AlignToPageSize(size_t size) {
    const auto page_size = sysconf(_SC_PAGESIZE);
    return AlignTo(size, page_size);
}


CUresult MapGpuMemory(CUdeviceptr data, CUmemGenericAllocationHandle handle, size_t size, CUdevice device) {
    auto status = cuMemMap(data, size, /*offset=*/0, handle, /*flags=*/0);
    if (status != CUDA_SUCCESS) {
        return status;
    }

    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = device;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    status = cuMemSetAccess(data, size, &accessDesc, 1);
    if (status != CUDA_SUCCESS) {
        cuMemUnmap(data, size);
    }
    return status;
}

}


namespace yccl {

size_t AlignTo(size_t size, size_t alignment) {
    const size_t remainder = size % alignment;
    const size_t aligned = remainder ? size + (alignment - remainder) : size;
    TORCH_CHECK(aligned >= size, "Buffer size overflow while rounding ", size, " up to alignment ", alignment);
    return aligned;
}

CUresult ShareableGpuHandle::Export(CUmemGenericAllocationHandle handle) {
    pid = getpid();
    return cuMemExportToShareableHandle(&fd, handle, kShareableHandleType, 0);
}

CUresult ShareableGpuHandle::Import(CUmemGenericAllocationHandle* handle) const {
    const int pidfd = static_cast<int>(syscall(SYS_pidfd_open, pid, 0));
    if (pidfd < 0) {
        LOG(WARNING) << "pidfd_open failed for PID " << pid << ": " << strerror(errno);
        return CUDA_ERROR_NOT_PERMITTED;
    }
    auto close_pidfd = c10::make_scope_exit([&] { close(pidfd); });
    const int local_fd = static_cast<int>(syscall(SYS_pidfd_getfd, pidfd, fd, 0));
    if (local_fd < 0) {
        LOG(WARNING) << "pidfd_getfd failed for PID " << pid << ", FD " << fd << ": " << strerror(errno);
        return CUDA_ERROR_NOT_PERMITTED;
    }
    auto close_local_fd = c10::make_scope_exit([&] { close(local_fd); });
    return cuMemImportFromShareableHandle(handle, reinterpret_cast<void*>(static_cast<uintptr_t>(local_fd)),
                                          kShareableHandleType);
}

CUresult ReserveAndMapGpuMemory(CUdeviceptr* address, CUmemGenericAllocationHandle handle,
                                size_t size, size_t alignment, CUdevice device, size_t prefix) {
    if (prefix > std::numeric_limits<size_t>::max() - size || (alignment && prefix % alignment != 0)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUdeviceptr data;
    auto status = cuMemAddressReserve(&data, prefix + size, alignment, 0, 0);
    if (status != CUDA_SUCCESS) {
        return status;
    }
    status = MapGpuMemory(data + prefix, handle, size, device);
    if (status == CUDA_SUCCESS) {
        *address = data + prefix;
    } else {
        cuMemAddressFree(data, prefix + size);
    }
    return status;
}

/////////////////////////////////////////////////////
// CpuBuffer

CpuBuffer::CpuBuffer(size_t size) {
    size_ = AlignToPageSize(size);

    TORCH_CHECK(
        posix_memalign(&data_, sysconf(_SC_PAGESIZE), size_) == 0,
        "Failed to allocate ", size_, " bytes of memory: ", strerror(errno)
    );
    memset(data_, 0, size_);
}

void CpuBuffer::Clear() {
    free(data_);
    data_ = nullptr;
    size_ = 0;
}

CpuBuffer::~CpuBuffer() {
    Clear();
}

CpuBuffer& CpuBuffer::operator=(CpuBuffer&& other) {
    if (this == &other) {
        return *this;
    }
    Clear();
    std::swap(this->data_, other.data_);
    std::swap(this->size_, other.size_);
    return *this;
}

CpuBuffer::CpuBuffer(CpuBuffer&& other) {
    data_ = nullptr;
    size_ = 0;
    *this = std::move(other);
}


/////////////////////////////////////////////////////
// NvlinkPeerBuffer

NvlinkPeerBuffer::NvlinkPeerBuffer(const PeerBufferHandle& handle, int device) {
    size_ = handle.size;
    view_offset_ = handle.view_offset;
    view_size_ = handle.view_size;
    TORCH_CHECK(view_offset_ <= size_ && view_size_ <= size_ - view_offset_);
    CUDA_DRIVER_OR_DIE(handle.allocation.Import(&handle_));
    const auto status = ReserveAndMapGpuMemory(&data_, handle_, size_, 0, device);
    if (status != CUDA_SUCCESS) {
        cuMemRelease(handle_);
        CUDA_DRIVER_OR_DIE(status);
    }
}

void NvlinkPeerBuffer::Clear() {
    if (reinterpret_cast<void*>(data_) == nullptr) {
        return;
    }
    CUDA_DRIVER_OR_DIE(cuMemUnmap(data_, size_));
    CUDA_DRIVER_OR_DIE(cuMemRelease(handle_));
    CUDA_DRIVER_OR_DIE(cuMemAddressFree(data_, size_));
    data_ = reinterpret_cast<CUdeviceptr>(nullptr);
    size_ = 0;
}

NvlinkPeerBuffer::~NvlinkPeerBuffer() {
    HandleDestructorException(
        [this]() {
            Clear();
        },
        "destroying NvlinkPeerBuffer"
    );
}

NvlinkPeerBuffer& NvlinkPeerBuffer::operator=(NvlinkPeerBuffer&& other) {
    if (this == &other) {
        return *this;
    }
    Clear();
    std::swap(data_, other.data_);
    std::swap(handle_, other.handle_);
    std::swap(size_, other.size_);
    std::swap(view_offset_, other.view_offset_);
    std::swap(view_size_, other.view_size_);
    return *this;
}

NvlinkPeerBuffer::NvlinkPeerBuffer(NvlinkPeerBuffer&& other) {
    data_ = reinterpret_cast<CUdeviceptr>(nullptr);
    size_ = 0;
    *this = std::move(other);
}

CUresult NvlinkPeerBuffer::MapAlias(CUdeviceptr address, CUdevice device) const {
    return MapGpuMemory(address, handle_, size_, device);
}

CUdeviceptr NvlinkPeerBuffer::Data() const {
    return data_ + view_offset_;
}

size_t NvlinkPeerBuffer::Size() const {
    return view_size_;
}


/////////////////////////////////////////////////////
// NvlinkPeerBuffers

template<typename T>
NvlinkPeerBuffers<T>::NvlinkPeerBuffers(
    std::vector<NvlinkPeerBuffer>&& buffers,
    size_t check_alignment
)
    : storage_(std::move(buffers))
{
    TORCH_CHECK(storage_.size() <= kMaxIntraPeers);
    for (size_t idx = 0; idx < storage_.size(); ++idx) {
        void* ptr = reinterpret_cast<void*>(storage_.at(idx).Data());
        TORCH_CHECK(reinterpret_cast<uintptr_t>(ptr) % check_alignment == 0);
        ptr_array_[idx] = static_cast<T*>(ptr);
    }
}

template<typename T>
const std::array<T*, kMaxIntraPeers>& NvlinkPeerBuffers<T>::AsPtrArray() const {
    return ptr_array_;
}

template class NvlinkPeerBuffers<void>;
template class NvlinkPeerBuffers<uint64_t>;


/////////////////////////////////////////////////////
// GpuBuffer

GpuBuffer::GpuBuffer(size_t size) {
    suspended_ = true;
    CUDA_OR_DIE(cudaGetDevice(&device_));

    prop_ = [this] () {
        // Check GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED
        [this](){
            int gpu_direct_rdma_supported = 0;
            CUDA_DRIVER_OR_DIE(
                cuDeviceGetAttribute(
                    &gpu_direct_rdma_supported,
                    CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED,
                    device_
                )
            );
            TORCH_CHECK(
                gpu_direct_rdma_supported != 0,
                "gpu direct rdma is not supported with vmm on this device"
            );
        }();

        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;
        prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_NONE;
        prop.allocFlags.gpuDirectRDMACapable = 1;
        prop.requestedHandleTypes = kShareableHandleType;


        return prop;
    }();

    size_ = AlignToPageSize(size);
    size_ = AlignTo(size_, [this] () {
        size_t granularity;
        CUDA_DRIVER_OR_DIE(cuMemGetAllocationGranularity(&granularity, &prop_, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        return granularity;
    }());

    CUdeviceptr data;
    CUDA_DRIVER_OR_DIE(cuMemAddressReserve(&data, size_, 0, 0, 0));
    data_ = reinterpret_cast<void*>(data);

    Resume();
}

GpuBuffer::~GpuBuffer() {
    HandleDestructorException(
        [this]() {
            Clear();
        },
        "destroying OffloadableGpuBuffer"
    );
}

GpuBuffer& GpuBuffer::operator=(GpuBuffer&& other) {
    if (this == &other) {
        return *this;
    }
    this->Clear();

    std::swap(data_, other.data_);
    std::swap(size_, other.size_);

    std::swap(suspended_, other.suspended_);
    std::swap(device_, other.device_);
    std::swap(prop_, other.prop_);
    std::swap(handle_, other.handle_);

    return *this;
}

GpuBuffer::GpuBuffer(GpuBuffer&& other) {
    data_ = nullptr;
    size_ = 0;
    *this = std::move(other);
}

void GpuBuffer::Suspend() {
    TORCH_CHECK(!suspended_);
    suspended_ = true;
    CUDA_DRIVER_OR_DIE(cuMemUnmap(reinterpret_cast<CUdeviceptr>(data_), size_));
    CUDA_DRIVER_OR_DIE(cuMemRelease(handle_));
}

void GpuBuffer::Resume() {
    TORCH_CHECK(suspended_);
    suspended_ = false;
    CUdeviceptr data = reinterpret_cast<CUdeviceptr>(data_);
    CUDA_DRIVER_OR_DIE(cuMemCreate(&handle_, size_, &prop_, 0));
    CUDA_DRIVER_OR_DIE(MapGpuMemory(data, handle_, size_, device_));
}

template<typename T>
NvlinkPeerBuffers<T> GpuBuffer::ExchangeNvlinkBuffers(
    IFrontendComm& comm,
    size_t check_alignment,
    size_t view_offset,
    size_t view_size
) const {
    if (comm.GetSize() == 1) {
        return {};
    }
    using Handle = NvlinkPeerBuffer::PeerBufferHandle;
    Handle handle{
        .allocation = {},
        .size = size_,
        .view_offset = view_offset,
        .view_size = view_size,
    };

    TORCH_CHECK(view_offset <= size_ && view_size <= size_ - view_offset);

    CUDA_DRIVER_OR_DIE(handle.allocation.Export(handle_));
    auto close_export = c10::make_scope_exit([&] { close(handle.allocation.fd); });
    auto all_handles = comm.AllgatherValue(handle);

    std::vector<NvlinkPeerBuffer> result;
    result.reserve(all_handles.size() - 1);
    for (size_t ii = 0; ii < all_handles.size(); ++ii) {
        if (ii == static_cast<size_t>(comm.GetRank())) {
            // do not load self
            continue;
        }
        result.emplace_back(all_handles[ii], device_);
    }
    TORCH_CHECK(result.size() + 1 == all_handles.size());
    comm.Barrier();
    return NvlinkPeerBuffers<T>(std::move(result), check_alignment);
}

void GpuBuffer::Clear() {
    if (data_ == nullptr) {
        return;
    }
    if (!suspended_) {
        Suspend();
    }
    CUdeviceptr data = reinterpret_cast<CUdeviceptr>(data_);
    CUDA_DRIVER_OR_DIE(cuMemAddressFree(data, size_));
    data_ = nullptr;
    size_ = 0;
}

template NvlinkPeerBuffers<void> GpuBuffer::ExchangeNvlinkBuffers(
    IFrontendComm&, size_t, size_t, size_t) const;
template NvlinkPeerBuffers<uint64_t> GpuBuffer::ExchangeNvlinkBuffers(
    IFrontendComm&, size_t, size_t, size_t) const;


/////////////////////////////////////////////////////
// IbBuffer
template<typename Buffer>
IbBuffer<Buffer>::IbBuffer(ibv_pd* pd, Buffer&& buffer)
    : pd_(pd)
    , buffer_(std::move(buffer))
{
    RegMr();
}

template<typename Buffer>
IbBuffer<Buffer>::~IbBuffer() {
    HandleDestructorException([this] () {
        DeregMr();
    }, "deregistering an IB buffer");
}

template<typename Buffer>
const ibv_mr& IbBuffer<Buffer>::Mr() const {
    return *mr_;
}

template<typename Buffer>
const Buffer& IbBuffer<Buffer>::GetBuffer() const {
    return buffer_;
}

template<typename Buffer>
void IbBuffer<Buffer>::Resume() requires Suspendable<Buffer> {
    buffer_.Resume();
    RegMr();
}

template<typename Buffer>
void IbBuffer<Buffer>::Suspend() requires Suspendable<Buffer> {
    DeregMr();
    buffer_.Suspend();
}


template<typename Buffer>
void IbBuffer<Buffer>::RegMr() {
    TORCH_CHECK(mr_ == nullptr);
    mr_ = ibv_reg_mr(
        pd_,
        buffer_.Data(),
        buffer_.Size(),
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE
    );
    TORCH_CHECK(mr_ != nullptr, "Failed to register ", buffer_.Size(), "-sized buffer");
}

template<typename Buffer>
void IbBuffer<Buffer>::DeregMr() {
    if (mr_ != nullptr) {
        IB_OR_DIE(ibv_dereg_mr(mr_));
        mr_ = nullptr;
    }
}


template class IbBuffer<CpuBuffer>;
template class IbBuffer<GpuBuffer>;


/////////////////////////////////////////////////////
// Constructor functions

std::unique_ptr<GpuIbBuffer> AllocateGpuIbBuffer(ibv_pd* pd, size_t size) {
    return std::unique_ptr<GpuIbBuffer>(new GpuIbBuffer(pd, GpuBuffer(size)));
}

std::unique_ptr<CpuIbBuffer> AllocateCpuIbBuffer(ibv_pd* pd, size_t size) {
    return std::unique_ptr<CpuIbBuffer>(new CpuIbBuffer(pd, CpuBuffer(size)));
}


std::unique_ptr<GpuBuffer> AllocateZeroGpuBuffer(size_t size) {
    std::unique_ptr<GpuBuffer> buffer(new GpuBuffer(size));

    cudaStream_t stream;
    CUDA_OR_DIE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_OR_DIE(cudaMemsetAsync(buffer->Data(), 0, buffer->Size(), stream));
    CUDA_OR_DIE(cudaStreamSynchronize(stream));
    CUDA_OR_DIE(cudaStreamDestroy(stream));
    return buffer;
}

}
