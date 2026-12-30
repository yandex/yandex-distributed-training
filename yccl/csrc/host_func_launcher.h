#pragma once

#include <cuda_runtime.h>

#include <memory>

namespace yccl {

class IHostFuncLauncher {
public:
    virtual ~IHostFuncLauncher() = default;

    virtual void launch(cudaStream_t stream, cudaHostFn_t fn, void* data) = 0;
};

std::unique_ptr<IHostFuncLauncher> MakeVanillaHostFuncLauncher();

std::unique_ptr<IHostFuncLauncher> MakeThreadBasedHostFuncLauncher(bool flush_gpudirect_writes);

}  // namespace yccl
