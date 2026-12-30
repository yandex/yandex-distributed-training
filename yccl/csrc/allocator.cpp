#include "allocator.h"

#include "safe_wrappers.h"
#include "yccl.h"

#include <algorithm>

#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>

namespace yccl {

RegisteredAllocation::RegisteredAllocation(
    int gpu_id,
    std::unique_ptr<GpuIbBuffer> buffer,
    size_t logical_size
)
    : gpu_id_(gpu_id)
    , buffer_(std::move(buffer))
    , logical_size_(logical_size)
{
}

RegisteredAllocation::~RegisteredAllocation() {
    try {
        c10::cuda::CUDAGuard guard(gpu_id_);
        buffer_.reset();
    } catch (...) {
        buffer_.reset();
    }
}

GpuIbBuffer& RegisteredAllocation::Buffer() {
    return *buffer_;
}

const GpuIbBuffer& RegisteredAllocation::Buffer() const {
    return *buffer_;
}

size_t RegisteredAllocation::LogicalSize() const {
    return logical_size_;
}

void* MemoryRegion::Data() const {
    return static_cast<uint8_t*>(allocation.Buffer().GetBuffer().Data()) + offset;
}

const ibv_mr& MemoryRegion::Mr() const {
    return allocation.Buffer().Mr();
}

Allocator::Allocator(std::optional<int> device) {
    if (device.has_value()) {
        device_ = *device;
    } else {
        CUDA_OR_DIE(cudaGetDevice(&device_));
    }

    c10::cuda::CUDAGuard guard(device_);
    ib_ctx_ = GetIbContext();
}

Allocator::~Allocator() {
    HandleDestructorException(
        [this]() {
            c10::cuda::CUDAGuard guard(device_);
            // Tensor ownership does not track queued CUDA accesses. Drain all
            // local streams before allocations_ unmaps their VMM backing memory.
            CUDA_OR_DIE(cudaDeviceSynchronize());
        },
        "synchronizing a YCCL allocator before destruction"
    );
}

MemoryRegion Allocator::AllocateRegion(size_t num_bytes) {
    CheckActive();
    TORCH_CHECK(num_bytes > 0, "Cannot allocate an empty YCCL buffer");
    c10::cuda::CUDAGuard guard(device_);
    auto allocation = std::make_unique<RegisteredAllocation>(
        device_,
        AllocateGpuIbBuffer(ib_ctx_->pd_, num_bytes),
        num_bytes
    );
    const uintptr_t ptr = reinterpret_cast<uintptr_t>(allocation->Buffer().GetBuffer().Data());
    auto [it, inserted] = allocations_.emplace(ptr, std::move(allocation));
    TORCH_CHECK(inserted, "The allocation at ", reinterpret_cast<void*>(ptr), " is already registered");
    return MemoryRegion{*it->second, 0, num_bytes};
}

torch::Tensor Allocator::MakeTensor(
    const MemoryRegion& region,
    size_t numel,
    torch::ScalarType dtype
) const {
    TORCH_CHECK(
        numel <= region.size / c10::elementSize(dtype),
        "Requested tensor does not fit into the YCCL allocation"
    );
    return torch::from_blob(
        region.Data(),
        {static_cast<int64_t>(numel)},
        [owner = shared_from_this()](void*) {},
        torch::TensorOptions().device(torch::Device(torch::kCUDA, device_)).dtype(dtype)
    );
}

torch::Tensor Allocator::Allocate(size_t num_bytes) {
    auto region = AllocateRegion(num_bytes);
    return MakeTensor(region, num_bytes, torch::kUInt8);
}

MemoryRegion Allocator::Resolve(const torch::Tensor& tensor) const {
    CheckActive();
    TORCH_CHECK(tensor.defined(), "YCCL buffer must be a defined tensor");
    TORCH_CHECK(tensor.is_cuda(), "YCCL buffer must reside on a CUDA device");
    TORCH_CHECK(tensor.get_device() == device_, "YCCL buffer is on CUDA device ", tensor.get_device(),
                ", but allocator is bound to device ", device_);
    TORCH_CHECK(tensor.is_contiguous(), "YCCL buffer must be contiguous");
    TORCH_CHECK(tensor.nbytes() > 0, "YCCL buffer must not be empty");

    const uintptr_t ptr = reinterpret_cast<uintptr_t>(tensor.data_ptr());
    auto it = allocations_.upper_bound(ptr);
    TORCH_CHECK(it != allocations_.begin(), "The tensor does not belong to this YCCL allocator");
    --it;

    const uintptr_t allocation_ptr = it->first;
    const auto& allocation = it->second;
    const size_t offset = ptr - allocation_ptr;
    TORCH_CHECK(
        offset <= allocation->LogicalSize() &&
            tensor.nbytes() <= allocation->LogicalSize() - offset,
        "The tensor does not belong to this YCCL allocator"
    );
    return MemoryRegion{*allocation, offset, static_cast<size_t>(tensor.nbytes())};
}

void Allocator::CheckActive() const {
    TORCH_CHECK(!suspended_, "YCCL allocator is suspended");
}

void Allocator::RegisterLightHandle(LightHandle* handle) {
    CheckActive();
    light_handles_.push_back(handle);
}

void Allocator::UnregisterLightHandle(LightHandle* handle) {
    std::erase(light_handles_, handle);
}

void Allocator::Suspend() {
    CheckActive();
    c10::cuda::CUDAGuard guard(device_);
    CUDA_OR_DIE(cudaDeviceSynchronize());
    for (auto* handle : light_handles_) {
        handle->PrepareSuspend();
    }
    suspended_ = true;
    for (auto& [_, allocation] : allocations_) {
        allocation->Buffer().Suspend();
    }
}

void Allocator::Resume() {
    TORCH_CHECK(suspended_, "YCCL allocator is not suspended");
    c10::cuda::CUDAGuard guard(device_);
    for (auto& [_, allocation] : allocations_) {
        allocation->Buffer().Resume();
    }
    for (auto* handle : light_handles_) {
        handle->FinishResume();
    }
    suspended_ = false;
}

int Allocator::Device() const {
    return device_;
}

const IbContext& Allocator::IbCtx() const {
    return *ib_ctx_;
}

}  // namespace yccl
