#include "multicast_buffer.h"

#include "allocator.h"
#include "frontend/frontend_comm.h"
#include "safe_wrappers.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ScopeExit.h>
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

// The extension can also load on a minor-compatible CUDA driver that predates
// multicast. Linux resolves an absent weak driver entry point to nullptr.
#if CUDA_VERSION >= 12010
#pragma weak cuMulticastGetGranularity
#pragma weak cuMulticastCreate
#pragma weak cuMulticastAddDevice
#pragma weak cuMulticastBindMem
#pragma weak cuMulticastUnbind
#endif

namespace yccl {

namespace {

#if CUDA_VERSION >= 12010
CUmulticastObjectProp MulticastProperties(unsigned devices, size_t size) {
    return {.numDevices = devices, .size = size, .handleTypes = kShareableHandleType, .flags = 0};
}

CUresult QueryMulticastGranularity(CUdevice device, unsigned num_devices, size_t size, size_t* granularity) {
    const char* setting = std::getenv("YCCL_EXPERIMENTAL_USE_MULTICAST_ALL_GATHER");
    const bool requested = setting && std::strcmp(setting, "1") == 0;
    const bool has_driver_api = cuMulticastCreate && cuMulticastAddDevice && cuMulticastBindMem &&
                                cuMulticastUnbind && cuMulticastGetGranularity;
    if (!requested || !has_driver_api || num_devices == 1) {
        return CUDA_SUCCESS;
    }
    int supported = 0;
    CUresult status = cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, device);
    if (status == CUDA_SUCCESS && supported) {
        const auto prop = MulticastProperties(num_devices, size);
        status = cuMulticastGetGranularity(granularity, &prop, CU_MULTICAST_GRANULARITY_MINIMUM);
        if (status == CUDA_SUCCESS && *granularity == 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    return status;
}

// A failed group must stop the whole registration before peers enter the next collective.
void CheckMulticastStep(IFrontendComm& world_comm, CUresult local, const char* step) {
    const auto statuses = world_comm.AllgatherValue(local);
    for (size_t rank = 0; rank < statuses.size(); ++rank) {
        if (statuses[rank] != CUDA_SUCCESS) {
            const char* error = nullptr;
            cuGetErrorString(statuses[rank], &error);
            TORCH_CHECK(false, "Multicast ", step, " failed on rank ", rank, ": ",
                        error ? error : "unknown CUDA error", " (", static_cast<int>(statuses[rank]), ")");
        }
    }
}

#endif

}  // namespace

// Compare views within their intra group. Every world rank must see any failure
// before other groups can proceed into the inter-node registration collective.
MulticastBuffer::Config MulticastBuffer::Validate(IFrontendComm& intra_comm, IFrontendComm& world_comm,
                                                   const MemoryRegion& region) {
    const auto& buffer = region.allocation.Buffer().GetBuffer();
    const char* setting = std::getenv("YCCL_EXPERIMENTAL_MULTICAST_PEER_PREFIX");
    const bool prefix_requested = intra_comm.GetSize() > 1 && setting && std::strcmp(setting, "1") == 0;
    struct Layout {
        size_t output_size;
        size_t allocation_size;
        size_t granularity;
    } local{region.size, buffer.Size(), 0};
    CUresult status = CUDA_SUCCESS;
#if CUDA_VERSION >= 12010
    status = QueryMulticastGranularity(buffer.device_, intra_comm.GetSize(), buffer.Size(), &local.granularity);
#endif
    const auto peers = intra_comm.AllgatherValue(local);
    const bool enabled = std::ranges::all_of(peers, &Layout::granularity);

    struct View {
        CUresult status;
        Layout local;
        Layout expected;
        size_t offset;
        bool prefix_requested;
    };
    const auto views = world_comm.AllgatherValue(
        View{status, local, enabled ? peers.front() : Layout{}, region.offset, prefix_requested});
    bool any_group_enabled = false;
    for (size_t rank = 0; rank < views.size(); ++rank) {
        const auto& [query_status, layout, expected, offset, require_multicast] = views[rank];
        CUDA_DRIVER_OR_DIE(query_status);
        TORCH_CHECK(!require_multicast || expected.granularity,
                    "YCCL_EXPERIMENTAL_MULTICAST_PEER_PREFIX requires multicast AllGather to be enabled and ",
                    "supported by the intra group of rank ", rank);
        if (!expected.granularity) {
            continue;
        }
        any_group_enabled = true;
        TORCH_CHECK(layout.granularity == expected.granularity,
                    "Multicast granularity at rank ", rank, " is ", layout.granularity,
                    " bytes; group requires ", expected.granularity);
        TORCH_CHECK(offset == 0, "Multicast output on rank ", rank,
                    " must start at its allocation base (got byte offset ", offset, ")");
        TORCH_CHECK(layout.output_size == expected.output_size, "Multicast output on rank ", rank, " has ",
                    layout.output_size, " bytes; group expects ", expected.output_size);
        TORCH_CHECK(layout.allocation_size == expected.allocation_size, "Multicast allocation on rank ", rank, " has ",
                    layout.allocation_size, " bytes; group expects ", expected.allocation_size);
        TORCH_CHECK(layout.allocation_size % layout.granularity == 0, "Multicast allocation on rank ", rank, " has ",
                    layout.allocation_size, " bytes; required granularity is ", layout.granularity);
    }
    return {enabled ? local.granularity : 0, any_group_enabled, prefix_requested && buffer.device_ == 0};
}

#if CUDA_VERSION >= 12010
std::unique_ptr<MulticastBuffer> MulticastBuffer::Create(IFrontendComm& intra_comm, IFrontendComm& world_comm,
                                                         const MemoryRegion& region, const NvlinkPeerBuffers<void>& peers,
                                                         Config config) {
    if (!config.any_group_enabled) {
        return nullptr;
    }
    const auto& buffer = region.allocation.Buffer().GetBuffer();
    std::unique_ptr<MulticastBuffer> result;
    CUresult status = CUDA_SUCCESS;

    struct Export {
        CUresult status = CUDA_SUCCESS;
        ShareableGpuHandle allocation;
    } shared;
    auto close_export = c10::make_scope_exit([&] {
        if (shared.allocation.fd >= 0) {
            close(shared.allocation.fd);
        }
    });
    if (config.local_granularity) {
        result.reset(new MulticastBuffer);
        result->device_ = buffer.device_;
        result->size_ = buffer.Size();

        if (intra_comm.GetRank() == 0) {
            const auto prop = MulticastProperties(intra_comm.GetSize(), result->size_);
            shared.status = cuMulticastCreate(&result->handle_, &prop);
            if (shared.status == CUDA_SUCCESS) {
                shared.status = shared.allocation.Export(result->handle_);
            }
        }
        const auto root = intra_comm.AllgatherValue(shared).front();
        if (intra_comm.GetRank() == 0) {
            status = shared.status;
        } else if (root.status == CUDA_SUCCESS) {
            status = root.allocation.Import(&result->handle_);
        }
    }
    CheckMulticastStep(world_comm, status, "handle exchange");

    // BindMem can block until every rank in the local group has added its device.
    CheckMulticastStep(world_comm, result ? cuMulticastAddDevice(result->handle_, buffer.device_) : CUDA_SUCCESS,
                       "device registration");
    if (result) {
        status = cuMulticastBindMem(result->handle_, /*mcOffset=*/0, buffer.handle_, /*memOffset=*/0, result->size_, /*flags=*/0);
        result->bound_ = status == CUDA_SUCCESS;
    }
    CheckMulticastStep(world_comm, status, "memory binding");
    if (result) {
        result->prefix_ = config.use_peer_prefix ? buffer.Size() : 0;
        status = ReserveAndMapGpuMemory(&result->data_, result->handle_, result->size_, config.local_granularity,
                                        buffer.device_, result->prefix_);
        if (status == CUDA_SUCCESS && config.use_peer_prefix) {
            // The alias covers the whole allocation, even for a shorter registered view.
            const auto& peer = peers.First();
            assert(peer.AllocationSize() == result->prefix_);
            status = peer.MapAlias(result->data_ - result->prefix_, buffer.device_);
            result->peer_mapped_ = status == CUDA_SUCCESS;
        }
    }
    CheckMulticastStep(world_comm, status, "mapping");
    if (result && intra_comm.GetRank() == 0) {
        LOG(INFO) << "YCCL AG multicast enabled for " << intra_comm.GetSize() << " GPUs, " << region.size << " output bytes";
    }
    return result;
}

MulticastBuffer::~MulticastBuffer() {
    HandleDestructorException([this] {
        c10::cuda::CUDAGuard guard(device_);
        if (data_) {
            CUDA_DRIVER_OR_DIE(cuMemUnmap(data_, size_));
            if (peer_mapped_) {
                CUDA_DRIVER_OR_DIE(cuMemUnmap(data_ - prefix_, prefix_));
            }
            CUDA_DRIVER_OR_DIE(cuMemAddressFree(data_ - prefix_, prefix_ + size_));
        }
        if (bound_) {
            CUDA_DRIVER_OR_DIE(cuMulticastUnbind(handle_, device_, 0, size_));
        }
        if (handle_) {
            CUDA_DRIVER_OR_DIE(cuMemRelease(handle_));
        }
    }, "destroying multicast mapping");
}

#else

std::unique_ptr<MulticastBuffer> MulticastBuffer::Create(IFrontendComm&, IFrontendComm&, const MemoryRegion&,
                                                         const NvlinkPeerBuffers<void>&, Config) {
    return nullptr;
}
MulticastBuffer::~MulticastBuffer() = default;

#endif

void MulticastBuffer::CopyWithPeerPrefix(const void* src, size_t offset, size_t width, size_t pitch,
                                          size_t rows, CUstream stream) const {
    assert(peer_mapped_ && pitch > 0 && pitch <= prefix_);
    assert(width <= pitch && offset % pitch <= pitch - width);

    // On H100, driver 595 selects the peer copy engine from dstDevice before
    // applying the offsets. Skip the peer row entirely: the first byte written
    // is data_ + offset, exactly as in the ordinary multicast path.
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcDevice = reinterpret_cast<CUdeviceptr>(src);
    copy.dstDevice = data_ - pitch;
    copy.dstY = 1 + offset / pitch;
    copy.dstXInBytes = offset % pitch;
    copy.srcPitch = copy.dstPitch = pitch;
    copy.WidthInBytes = width;
    copy.Height = rows;
    CUDA_DRIVER_OR_DIE(cuMemcpy2DAsync(&copy, stream));
}

}  // namespace yccl
