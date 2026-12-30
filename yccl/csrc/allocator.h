#pragma once

#include "ib_buffer.h"
#include "ib_context.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <vector>
#include <torch/torch.h>

namespace yccl {

class LightHandle;

class RegisteredAllocation {
public:
    RegisteredAllocation(
        int gpu_id,
        std::unique_ptr<GpuIbBuffer> buffer,
        size_t logical_size
    );
    ~RegisteredAllocation();

    GpuIbBuffer& Buffer();
    const GpuIbBuffer& Buffer() const;
    size_t LogicalSize() const;

private:
    int gpu_id_;
    std::unique_ptr<GpuIbBuffer> buffer_;
    size_t logical_size_;
};

struct MemoryRegion {
    const RegisteredAllocation& allocation;
    size_t offset{};
    size_t size{};

    void* Data() const;
    const ibv_mr& Mr() const;
};

class Allocator : public std::enable_shared_from_this<Allocator> {
public:
    explicit Allocator(std::optional<int> device = std::nullopt);
    ~Allocator();
    Allocator(const Allocator&) = delete;
    Allocator& operator=(const Allocator&) = delete;
    Allocator(Allocator&&) = delete;
    Allocator& operator=(Allocator&&) = delete;

    torch::Tensor Allocate(size_t num_bytes);
    MemoryRegion Resolve(const torch::Tensor& tensor) const;

    void Suspend();
    void Resume();

    int Device() const;
    const IbContext& IbCtx() const;

private:
    friend class LightHandle;

    torch::Tensor MakeTensor(
        const MemoryRegion& region,
        size_t numel,
        torch::ScalarType dtype
    ) const;
    MemoryRegion AllocateRegion(size_t num_bytes);
    void CheckActive() const;
    void RegisterLightHandle(LightHandle* handle);
    void UnregisterLightHandle(LightHandle* handle);

    int device_;
    // Allocations must be destroyed before their protection domain.
    std::unique_ptr<IbContext> ib_ctx_;
    std::map<uintptr_t, std::unique_ptr<RegisteredAllocation>> allocations_;
    // Non-owning, in collective construction order.
    std::vector<LightHandle*> light_handles_;
    bool suspended_ = false;
};

}  // namespace yccl
